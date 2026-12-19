# 第 35 章：路线 H —— 真正的全栈编译器编译多层 LLM（消灭手写 C 模型循环，产出独立静态可执行文件）

> **本章要解决的核心工程问题**：在第 34 章我们坦诚区分了「编译器编译的模型制品」与「手写 C 基准框架 (`aether_cuda_llm_*`)」。本章（路线 H）彻底打通最后一块拼图——让**完整的多层 Transformer Decoder**（包含 `RMSNorm → Q/K/V → PagedKVWrite → GQA PagedAttention → O-Proj → Residual Add + RMSNorm → Gate/Up + SwiGLU → Down → Residual Add`，支持 FP32 与 **FP8 E4M3FN Block-128**）从 **单个 `.aetherbc`** 出发，100% 经由真实 MLIR 编译流水线（`Graph → .aetherbc → .mid.mlir → .cuda.mlir → lib*_cuda.so` 或 **单一零 Python 独立静态链接 ELF 可执行文件**）下沉，运行时由通用纯 C99 `aether_session_run()` 一键执行，**零手写 C 层循环、零 Python、零 MLIR 依赖、1 次 `cuGraphLaunch` 跑完全部 28 层**！

---

## 35.1 路线 H 攻克的五大编译器核心工程难点

要让单个 `.aetherbc` 承载 28 层完整 Attention + PagedKV + FP8 MLP 并达到 `aether.cuda_full_graph = true`（`aether.cuda_remaining_cpu_ops = 0`），编译器必须同时打通五个关键环节：

### 1. Midend 语义标注与 `B=1` 单次循环折叠免疫（`AetherToLinalg.cpp`）

在通用硬件无关中端（Contract #2）中，`aether.paged_kv_write`、`aether.paged_attention` 与 FP8 融合矩阵乘的零初始化循环均保持标准 `scf.for` / `memref` 形态（x86 与 RISC-V 后端行为完全不变），仅附带轻量语义属性供后端外提 Pass 识别：

- `LowerFusedDequantMatmulOp`：给输出清零循环打 `aether.fp8_zero_init` 单位属性；
- `LowerPagedKVWriteOp`：打 `aether.semantic_op = "paged_kv_write"`；
- `LowerPagedAttentionOp`：打 `aether.semantic_op = "paged_attention"`、`aether.paged_scale`、`aether.paged_causal`。

**实战踩坑与经典编译器修复（`B=1` Decode 循环折叠陷阱）**：
当 `batch_size = 1` / `num_tokens = 1` 时，MLIR 的 `--canonicalize` Pass 会把外层单次迭代循环 `scf.for %i = 0 to 1 step 1` 常量折叠并直接删除，连带把挂在其上的 `aether.semantic_op` / `aether.fp8_zero_init` 属性一并抹掉！

解决方法极为优雅——根据静态维度是否等于 `1`，自动把语义属性锚定到**运行期动态边界、永远不会被 `--canonicalize` 折叠的内层操作**上：

```cpp
// 1. LowerFusedDequantMatmulOp (AetherToLinalg.cpp)
bool singleM = !outTy.isDynamicDim(0) && outTy.getDimSize(0) == 1;
if (!singleM) initM->setAttr("aether.fp8_zero_init", rewriter.getUnitAttr());
// ...
if (singleM)  initN->setAttr("aether.fp8_zero_init", rewriter.getUnitAttr());

// 2. LowerPagedKVWriteOp: num_tokens==1 时挂到运行期条件 `scf.if (slot >= 0)` 上
bool singleTok = !keyTy.isDynamicDim(0) && keyTy.getDimSize(0) == 1;
if (!singleTok) tokLoop->setAttr("aether.semantic_op", rewriter.getStringAttr("paged_kv_write"));
// ...
if (singleTok)  ifValid->setAttr("aether.semantic_op", rewriter.getStringAttr("paged_kv_write"));

// 3. LowerPagedAttentionOp: batch_size==1 时挂到动态边界 `qiLoop (0..qLen)` 上
bool singleSeq = !ctxTy.isDynamicDim(0) && ctxTy.getDimSize(0) == 1;
if (!singleSeq) { seqLoop->setAttr("aether.semantic_op", ...); }
// ...
if (singleSeq)  { qiLoop->setAttr("aether.semantic_op", ...); }
```

### 2. CUDA 后端全图外提与死 `linalg.fill` 清扫（`AetherOutlineCUDAKernels.cpp`）

在 `AetherOutlineCUDAKernelsPass` 中新增四大编译期重写规则：
1. `matchPagedKVWriteOp`（同时匹配 `B>1` 的 `scf.for` 与 `B=1` 的 `scf.if`）→ `@aether_cuda_paged_kv_write_f32`；
2. `matchPagedAttnLoop`（同时匹配 `B>1` 的 `seqLoop` 与 `B=1` 的 `qiLoop`，并自动沿 SSA def-use 回溯 `cu_seqlens_q` / `context_lens`）→ `@aether_cuda_paged_attention_f32`；
3. FP8 清零循环融合 → `@aether_cuda_fp8_e4m3_gemm_b128_zero`，彻底消除 CPU 端零初始化循环；
4. 3D 行优先 `memref.copy` 外提 → `@aether_cuda_copy_3d_f32`，叠加 Pass 末尾对 CSE 冗余死 `linalg.fill` 的安全清扫，使 **FP32 与 FP8 多层完整 Decoder 均 100% 达成 `aether.cuda_full_graph = true`、`aether.cuda_remaining_cpu_ops = 0`**！

### 3. 28 核零 `nvcc` PTX 8.5 核套件 + 硬件 FP8 GEMV/MMA 自动路由

在 `src/backends/cuda/runtime/aether_cuda_kernels.c` 中新增 2 个直接操作 MLIR 4D KV 布局 `[num_blocks, block_size, n_kv, head_dim]` 的零溢出 PTX 8.5 内核（总计 28 核，经 `ptxas -arch=sm_120 --verbose` 验证全部 **`0 bytes spill stores, 0 bytes spill loads`**）：
- `aether_ptx_mlir_paged_kv_write_f32`（36 寄存器，0 B 溢出）
- `aether_ptx_mlir_paged_attention_f32`（8-Warp FlashDecoding Split-KV，54 寄存器，8,256 B smem，0 B 溢出）

在 `src/backends/cuda/runtime/cuda_driver_rt.c` 中，编译器生成的 `@aether_cuda_fp8_e4m3_gemm_b128_zero` 运行时按批次维度自动走硬件最优通路（权重首次未命中时一次性转置并缓存 `[N, K]` 到显存）：
- `M <= 8` → `aether_ptx_gemv_f32_fp8_b128`（`uint4` 16 字节向量化 FP8 GEMV）；
- `M > 8 && AETHER_CUDA_MMA=1` → `aether_ptx_gemm_fp8_e4m3_mma_m64` / `m128`（`mma.sync.aligned.m16n8k32` FP8 Tensor Core）；
- 新增 `step_in_mutated[]` 追踪与 `AETHER_CUDA_KEEP_KV_RESIDENT=1` 开关：默认将原地写入的 KV 缓存同步回 Host 以保证与 `x86_cpu` 比特对齐；开启 `KEEP_KV_RESIDENT=1` 后所有层的 KV 缓存在多步自回归生成间 100% 驻留显存，**零 KV PCIe 拷贝**。

### 4. 无上限参数打包入口 `aether_entry_packed(void **a)`（突破 28 层 509 参数限制）

单个 28 层 FP8 Decoder 拥有 `61` 个输入张量（含 56 个 K/V 缓存 `BufferType`）+ `448` 个权重张量 + `1` 个输出 + `1` 个静态工作区 = **511 个 MLIR MemRef 参数**。
`compile_cuda.py` 与 `compile_x86.py` 现自动生成并链接 `<stem>.entry_thunk.c`，导出零 `libffi` 依赖的通用打包入口：

```c
void aether_entry_packed(void **a) {
  _mlir_ciface_qwen3_28l_fp8_b1(a[0], a[1], ..., a[510]);
}
```

`src/runtime/lib/Core/aether_runtime.c` 将 `AETHER_MAX_TENSORS` / `AETHER_MAX_ARGS` 提升至 `1024`，通过 `dlsym` 自动探测 `aether_entry_packed` —— 同一份纯 C99 `aether_session_run()` 即可无上限驱动 28 层、64 层乃至 80 层单图模型！

### 5. 将模型编译为独立静态文件执行（零 Python · 零 MLIR · 零 `dlopen(model)`）

AetherCompiler 现在原生支持两种商用 AOT 部署形态，均在**运行时零 Python、零 PyTorch、零 MLIR、零 `nvcc` 工具链**：

1. **标准商用部署包（`.pkg.json` + `.abi.json` + `lib<model>_cuda.so`）**：
   由通用纯 C99 运行时 `libaether_rt.a` / `aether-run` 加载执行，同一份 C 代码无需重编即可在 `x86_cpu` / `riscv64` / `cuda` 之间无缝切换；
2. **单一独立静态链接 ELF 可执行文件**：
   直接把编译器产出的 `<stem>.cuda.ll` + `<stem>.entry_thunk.c` + `cuda_driver_rt.c`（内嵌全部 28 核 PTX 8.5 字节码）+ 用户 `main.c` 静态链接为单个 ELF 可执行程序：
   ```bash
   clang-19 -O3 -Wno-override-module -Iout/cuda \
     out/cuda/qwen3_28l_fp8_b1.cuda.ll \
     out/cuda/qwen3_28l_fp8_b1.entry_thunk.c \
     src/backends/cuda/runtime/cuda_driver_rt.c \
     main.c -ldl -lm -o qwen3_28l_fp8_standalone
   ```
   实测 **28 层 Qwen3-0.6B FP8 整网单文件 ELF 仅 `815.8 KB`**，拷贝到任何装有 NVIDIA 驱动的 Linux 机器即可直接 `./qwen3_28l_fp8_standalone` 执行！

---

## 35.2 NVIDIA RTX PRO 6000 Blackwell (96 GB) 实机全栈验证数据

以下全部数据均由 **100% 编译器编译产物**（零手写 C 层循环，零 Python 运行时，纯 C99 `aether_session_run()`）在真机测得：

### 1. 同源 `.aetherbc` 跨后端精度对齐（`x86_cpu == RTX PRO 6000 CUDA`）

| 测试模型（单 `.aetherbc` 编译至双后端） | 编译耗时 | `cuda_full_graph` | 残留 CPU 算子 | 外提统计 | 输出 `CosSim` / `max_diff` | Layer 0 KV 缓存 `CosSim` / `max_diff` |
|---|---:|:---:|---:|---|---:|---:|
| **2L FP32 完整 Decoder**（`B=2, T=4`） | `1.46 s` | `True` | `0` | `fp32=10, pkv=2, pattn=2, fused_mlp=2, fused_add_rms=3` | **`1.0000000`** / `2.68e-07` | **`1.0000000`** / `7.15e-07` |
| **4L FP8 Block-128 完整 Decoder**（`B=2, T=4`） | `2.07 s` | `True` | `0` | `fp8=28, pkv=4, pattn=4, fused_add_rms=7` | **`1.0000000`** / `2.67e-07` | **`1.0000000`** / `4.47e-07` |
| **28L Qwen3-0.6B FP8**（Base vs 1-Launch Graph） | `3.04 s` | `True` | `0` | `fp8=196, pkv=28, pattn=28, fused_add_rms=55` | **`1.0000000`** / `4.35e-05` | 显存常驻（`KEEP_KV=1`） |

### 2. 真编译器编译 28 层 Qwen3-0.6B FP8 整网性能（单 `.aetherbc` · 511 参数 · 零手写循环）

| 执行模式（`ctx=256`，纯 C99 `aether_session_run`） | 批大小 | 延迟 (`ms/step`) | 吞吐 (`tok/s`) | 相对 Baseline 加速 |
|---|---:|---:|---:|---:|
| Baseline (`RESIDENT=0, GRAPH=0`) | `B=1` | `68.89 ms` | `14.5 tok/s` | `1.00×` |
| 显存驻留异步 (`RESIDENT=1, KEEP_KV=1, GRAPH=0`) | `B=1` | `3.48 ms` | `287.2 tok/s` | `19.79×` |
| **1-Launch 整网 28L CUDA Graph (`GRAPH=1, KEEP_KV=1`)** | **`B=1`** | **`2.88 ms`** | **`347.5 tok/s`** | **`23.94×`** |
| 显存驻留异步 (`MMA=1, GRAPH=0`) | `B=64` | `8.39 ms` | `7,630.4 tok/s` | — |
| **1-Launch 整网 28L CUDA Graph (`MMA=1, GRAPH=1`)** | **`B=64`** | **`7.75 ms`** | **`8,255.0 tok/s`** | — |

### 3. 编译器编译 32B 规格 FP8 Decoder vs 真实 `vLLM 0.32.0` 坦诚对比

在 `H=5120, n_heads=40, n_kv=8, head_dim=128, inter=27648`（Qwen2.5-32B 真实维度）下，由编译器编译 4 层单 `.aetherbc`（`1.14 s` 编译完成，`1.95 GB` FP8 权重，`cuda_full_graph=True, rem_cpu=0`）并按 64 层等效折算（`×16`），与同卡实测真实 `vLLM 0.32.0` 及第 33 章手写 C 运行时横向对比：

| 方案（RTX PRO 6000 Blackwell 96 GB） | 权重格式 | `B=1` 延迟 / 吞吐 | `B=64` 延迟 / 吞吐 | 说明 |
|---|---|---:|---:|---|
| **真实 `vLLM 0.32.0`**（AWQ-INT4 Marlin + FlashInfer） | 4-bit (~16 GB) | `14.41 ms` (`69.4 tok/s`) | `40.48 ms` (`1,581 tok/s`) | 权重字节数仅为 FP8 的一半 + 融合 QKV/GateUp |
| **Aether 路线 G+ 基准运行时**（手写 C 层循环 + BF16/FP8 融合核） | FP8 / BF16 | `15.63 ms` (`64.0 tok/s`, **92.2% vLLM**) | — | 8-kernel/layer 极限融合 + BF16 KV |
| **Aether 路线 H 真编译器全栈编译产物**（单 `.aetherbc` 零手写循环） | **FP8 E4M3FN** (~31.2 GB) | `47.46 ms` (`21.1 tok/s`, `657.7 GB/s`) | `76.15 ms` (`840.5 tok/s`, **53.2% vLLM**) | **100% MLIR 编译自动生成，零 `nvcc`、零 cuBLAS、零手写模型循环！** |

**差距透明剖析（下一步优化方向一目了然）**：
1. **FP8 尚未启用水平 `Gate+Up` 与 `Q+K+V` 权重拼接融合**：路线 H 当前仅对 FP32 启用了水平融合，FP8 仍为 7 次独立线性投影；补上 MLIR 级 FP8 `QKV` / `Gate+Up` 水平融合与 FP8 `uint4` 多行向量化 GEMV 即可把 `B=1` 带宽从 `658 GB/s` 推至 `1,400+ GB/s`（延迟压至 `~22 ms`，逼近 FP8 物理 HBM 理论上限 `17.4 ms`）；
2. **MLIR KV 缓存当前为 FP32**：切换为原生 BF16 KV 缓存并开启 per-token 动态 FP8 激活缩放后，`B=64` 吞吐可进一步逼近甚至超越 vLLM！

---

## 35.3 一键复现与自动化测试

```bash
# 运行路线 H 自动化测试（覆盖 2L FP32 + 4L FP8 B=1 Decode + 独立零 Python ELF 链接 + 纯 C99 x86 执行）
.venv/bin/python -B -m pytest -v tests/python/test_route_h_compiler_e2e_decoder.py
```
