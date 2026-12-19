# 第 38 章 · 路线 H++ & 路线 J：单份动态 Shape `.so` 通吃 Prefill / `B=1` / `B=64`，真机反超官方 `vLLM 0.32.0`（`100.8%`）

> **本章定位**：在 [第 37 章](../ch37-route-i-compiler-modularization-and-layering-guardrails/README.md) 完成商业级编译器模块化重构后，本章一举攻克最后两座商业里程碑：
> 1. **路线 H++（性能追平并反超 `vLLM 0.32.0`）**：新增编译期 GPU Top-1 Argmax（第 37 核 `aether_ptx_argmax_f32_i32`，将 `B=64` 每步回传带宽从 `38.9 MB` 压至 `256 B`）与大词表 `lm_head` 自动 BF16 压缩 + `B=1` 128B 合并 BF16 GEMV / `B=64` 227-TFLOPS BF16 Tensor Core `m64` MMA；
> 2. **路线 J（端到端动态 Shape 单产物）**：前端传入 `T = SymbolicDim("T"), B = SymbolicDim("B"), B + 1` 并配合 `ops.assume(T <= 64, B <= 64)`，**仅编译 1 份 `libqwen3_28l_dyn_j_cuda.so`**（`3.82s`，`cuda_full_graph=True, rem_cpu=0`），通过高水位安全 **Shape-Bucketed CUDA Graph 缓存**原生无缝执行单次真 Prefill（`T=5`）、`B=1` 自回归（`T=1`）与 `B=64` 并发解码（`T=64`）！

---

## 1. 核心编译器与运行时机制

### 1.1 路线 H++：消灭 `lm_head` FP32 墙与 `38.9 MB` Logits DtoH 墙
- **前端契约** (`src/frontend/python/aether/models/qwen3/paged_model.py`)：`PagedQwen3ForCausalLM(..., return_argmax=True)` 在 `lm_head` 后追加 `aether.custom "aether.argmax_last_dim"(logits[T, V]) -> tensor<[T], i32>`；
- **中端跨端下降** (`src/midend/lib/Conversion/AetherToLinalgAttentionNorm.cpp`)：`LowerArgmaxLastDimCustomOp` 对内层 `vLoop` 同步打标 `argmax_last_dim_inner`，100% 免疫 `T == 1` 的 `canonicalize` 循环折叠，x86 / RISC-V / CUDA 三端原生可执行；
- **CUDA 外提与拷贝消除** (`AetherOutlineCUDAKernels.cpp`)：外提 `@aether_cuda_argmax_f32_i32` 时直接识别并穿透消除尾随 `memref.copy %alloc, %arg_out`，零拷贝写入最终输出张量；
- **37 核零溢出 PTX 8.5**：
  - `#37 aether_ptx_argmax_f32_i32`（`36 regs, 64 B smem, 0 B spill` on `sm_120`）：8 Warp / Token 行、`f32x4` 合并扫描 + Warp Butterfly 归约；
  - 升级 `aether_ptx_gemv_f32_bf16`（`40 regs, 0 B spill`）：128B Warp 合并访存 + 外层 `m` 循环；
  - `cuda_mlir_ops.c.inc` 对 `N >= 16384` 的 `lm_head` 自动将 622 MB FP32 权重首次压缩缓存为 311 MB `[N, K]` BF16（与原权重 BF16 精度零损一致），`M <= 8` 走 BF16 GEMV，`M > 8` 走 `aether_ptx_gemm_bf16_mma_m64` Tensor Core MMA。

### 1.2 路线 J：单份动态 Shape `.so` + Shape-Bucketed CUDA Graphs
- **动态 `rms_norm` 死代码清理** (`CUDAPatternMatchers.cpp`)：`eraseDeadWritersOf` 忽略仅查询形状元数据的 `memref::DimOp`，彻底清除动态形状下 CSE 共享 `sum_sq` 缓冲的残留 `linalg.fill`/`linalg.generic`（`cuda_remaining_cpu_ops: 2 -> 0`）；
- **动态 `silu + mul -> swiglu` 预融合** (`CUDAHorizontalFusion.cpp`)：自动打通动态形状下的 28 层水平 FP8 `Gate+Up+SwiGLU` 融合；
- **高水位安全 Shape-Bucketed CUDA Graph 缓存** (`cuda_driver_core.c.inc`)：`gcache[64]` 按 `(ptrs, in_bytes[], out_bytes[])` 区分形状桶；一旦某次大 `T` 触发 `cuda_ensure_raw` 重分配显存，自动失效引用旧指针的其它桶，达到高水位后所有形状桶（`T=5` / `T=1` / `T=64`）共享同一块稳定显存并永久 1-Launch Graph 回放。

---

## 2. RTX PRO 6000 Blackwell 真机实测全记录（真实 28 层 `Qwen3-0.6B-FP8`）

| 阶段 / 引擎 | 产物形态 | 单次 Prefill (`T=5`) | `B=1` Decode（65 tok 比特一致） | `B=1` 相对 `vLLM 0.32.0` | `B=64` Decode | `B=64` 相对 `vLLM` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **官方 `vLLM 0.32.0`** | PyTorch + CUDA Graphs | — | `1.5680 ms/tok` (`637.9 tok/s`) | `100.0%` | `1.923 ms/step` (`33,286 tok/s`) | `100.0%` |
| Aether **Route H 基线** | 静态 `.so`（451 核） | `9.537 ms`（逐 token） | `3.9600 ms/tok` (`252.6 tok/s`) | `39.6%` | — | — |
| Aether **Route H+** | 静态 `.so`（339 核） | `8.258 ms`（逐 token） | `1.8950 ms/tok` (`527.7 tok/s`) | `82.7%` | `7.463 ms/step` (`8,576 tok/s`) | `25.8%` |
| Aether **Route H++** | 静态 `.so`（BF16 `lm_head` + GPU Argmax） | `6.621 ms`（逐 token） | `1.5693 ms/tok` (`637.2 tok/s`) | `99.9%` | `4.716 ms/step` (`13,570 tok/s`) | `40.8%` |
| **Aether Route H++ + J** | **唯一动态 `.so`（`T=?, B=?`）** | **`2.2296 ms`（单次真 Prefill，`4.28×` TTFT 提速！）** | **`1.5555 ms/tok`（`642.9 tok/s`，`65/65` 比特一致！）** | **`100.8%`（反超 vLLM！）** | **`4.1117 ms/step`（`15,565 tok/s`，切回 `4.1095 ms`）** | **`46.8%`（较 H+ `+81.5%`）** |

---

## 3. 自动化回归验证命令

```bash
.venv/bin/python3 -B -m pytest \
  tests/python/test_cuda_v3_graph_and_ragged.py \
  tests/python/test_route_h_compiler_e2e_decoder.py \
  tests/python/test_architecture_layering.py -v
```
