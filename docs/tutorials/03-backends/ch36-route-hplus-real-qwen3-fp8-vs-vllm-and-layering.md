# 第 36 章 · 路线 H+：真实 28 层 `Qwen3-0.6B-FP8` 端到端对决 `vLLM 0.32.0`、36 核 PTX 8.5 硬件融合、`.aetherw` 零拷贝权重与编译器分层体检

> **本章定位**：在 [第 35 章](../ch35-true-compiler-compiled-multi-layer-llm-e2e/README.md) 打通“单 `.aetherbc` → 100% MLIR 编译零手写层循环”的路线 H 之后，本章直面三个商业编译器最核心的问题：
> 1. **公平真机对决**：用同一套真实权重 `Qwen3-0.6B-FP8`（完整 28 层 + `embed_tokens` + QK-Norm + NeoX RoPE + PagedAttention + SwiGLU + `lm_head [151936, 1024]`），纯 C99 零 Python 编译产物 vs 官方 `vLLM 0.32.0`，能否生成**完全通顺的真实中英文与数学文本**？真实效率比是多少？
> 2. **路线 H+ 编译器级性能突破**：如何在不引入任何手写 C 层循环的前提下，通过 MLIR 水平融合 Pass（`--fuse-horizontal-qkv` + FP8 `Gate+Up+SwiGLU`）、硬件 `cvt.rn.f16x2.e4m3x2` + 128B Warp 合并访存 + 低寄存器（`39–40 regs`）GEMV、Split-K `m64` Tensor Core MMA、原生 BF16 KV 与 `.aetherw` 64B 对齐 `mmap` 零拷贝权重包，把真机 `B=1` 效率拉到 **`vLLM` 的 `82.7%`**、把 32B 规模有效带宽推到 **`1,134.9 GB/s`**？
> 3. **诚实的架构分层体检**：对照当前仓库实际源码行数与依赖图，实事求是地盘点哪些分层已经严格解耦、哪些大文件与目录已出现膨胀，以及下一步如何做模块化重构。

---

## 1. 路线 H+ 端到端编译器升级全景

路线 H+ 所有优化均严格沿着 **Frontend → `.aetherbc` → Midend (`AetherToLinalg`) → CUDA Backend (`--aether-outline-cuda-kernels`) → PTX 8.5 / Pure-C99 Runtime** 主链落地：

| 层次 | 新增/升级机制 | 代码位置 | 解决的瓶颈 |
| :--- | :--- | :--- | :--- |
| **Midend (`AetherToLinalg`)** | `LowerEmbeddingOp` 打标 `aether.semantic_op="embedding"`；新增 `LowerRaggedNeoXRoPECustomOp`（带 `T==1`/`H==1` canonicalize 免疫） | `src/midend/lib/Conversion/AetherToLinalg.cpp` | 补齐真实 `PagedQwen3ForCausalLM` 的词表查表与 NeoX RoPE 算子，保证 `B=1` 编译期不被折叠 |
| **CUDA Backend Pass** | `--fuse-horizontal-qkv`；3D `rms_norm`（Qwen3 `q_norm`/`k_norm`）；`embedding` & `ragged_neox_rope` 外提；水平 **FP8 `Q+K+V`** 与 **FP8 `Gate+Up+SwiGLU`** 自动融合 | `src/backends/cuda/include/aether/Backends/CUDA/Passes.td`, `src/backends/cuda/lib/AetherOutlineCUDAKernels.cpp` | 真实 28L `Qwen3-0.6B-FP8` 全图调用数从 **`451 → 339`（-24.8%）**，`cuda_full_graph=True, rem_cpu=0` |
| **NVPTX64 36 核 PTX 8.5** | 硬件指令 `cvt.rn.f16x2.e4m3x2` + 128B Warp 合并访存（步长严格对齐 Block-128）+ `39–40` 低寄存器 FP8 GEMV；Split-K `m64` FP8 MMA；原生 BF16 4D Paged KV/Attn；Embed & NeoX RoPE | `src/backends/cuda/runtime/aether_cuda_kernels.c` | `ptxas -arch=sm_120` 全部 **36/36 核 `0 B` spill**；三个 FP8 GEMV 寄存器从 `66/75/99 → 40/39/40`（SM 占用率翻倍至 3×） |
| **商业零拷贝权重包 `.aetherw`** | 64B 对齐 `AETHERW1` 二进制格式 + POSIX `mmap(MAP_PRIVATE)` 零拷贝加载 + `aether_weights_bind_all()` | `src/runtime/include/aether/weights.h`, `src/runtime/lib/Core/aether_weights.c`, `tools/aether_weight_pack.py` | 507 个真实张量（含 `#transpose_1_0` 正方阵显式转置）单文件零拷贝加载，C99 推理二进制彻底脱离 Python/Safetensors |

### 1.1 关键坑位复盘：为什么 FP8 GEMV 寄存器压降带来 2.69× 暴涨？

在 Blackwell (`sm_120`) 实测中，第一版硬件 `cvt.rn.f16x2.e4m3x2` FP8 GEMV 在 32B 规模 `B=1` 上反而从 `2.97 ms` 退化到 `4.62 ms`（仅 `422 GB/s`）。使用 `ptxas -arch=sm_120 --verbose` 定位发现两大根因：

1. **寄存器悬崖**：同一 kernel 内保留 `float acc[8]` / `ag[8], au[8]` 和中间 `float wf[16]` 数组，导致 `aether_ptx_gemv_f32_fp8_b128_gate_up_swiglu` 冲到 **99 registers**（跨过 96 regs 悬崖，SM 占用率暴跌到 25%）；
2. **访存未对齐 Block-128**：每线程读取 16 字节 FP8（步长 `512`）导致单 Warp 跨越 4 个不同 128B Block-128 scale 区间，破坏合并访存。

**根治方案**（外循环 `for (i64 m = 0; m < M; ++m)` + `kb_off += 128`，每 lane 读取 `u32` 4B FP8 与 `f32x4` 16B 激活）：
- 32 个 lane × 4B = **恰好 128 字节（1 个完整 FP8 Block-128 + 1 次单事务合并读 + Warp 内统一广播 scale `sc`）**；
- 三个 FP8 GEMV 核寄存器直降至 **`40 / 39 / 40` regs（0 B spill）**；
- 32B `B=1` 4 层实测耗时从 `4.623 ms → 1.719 ms`（**2.69× 加速，有效显存带宽 `1,134.91 GB/s`**），真实 28 层 `Qwen3-0.6B-FP8` `B=1` 从 `2.72 ms → 1.895 ms/tok`（**`527.7 tok/s`**）！

---

## 2. 真实 28 层 `Qwen3-0.6B-FP8` 公平对决官方 `vLLM 0.32.0`

**测试配置**（NVIDIA RTX PRO 6000 Blackwell 96GB，同一份 `Qwen3-0.6B-FP8` 真实权重 + 同一份 `tokenizer.json` + 相同 3 条 Prompt 贪心解码）：
- **AetherCompiler**：单 `.aetherbc` 编译耗时 `3.58s` → `libqwen3_rhp_b1_cuda.so` + `qwen3_0_6b_fp8.aetherw`（507 张量）→ 纯 C99 零 Python 可执行文件（`aether_session_run` + 1-Launch CUDA Graph，339 个核，`rem_cpu=0`）。
- **官方 `vLLM 0.32.0`**：默认 CUDA Graphs 开启（`enforce_eager=False`, `dtype="bfloat16"`, `max_model_len=1024`）。

### 2.1 真实生成文本与正确性验证

AetherCompiler 纯 C99 编译产物在 3 条中英文/数学 Prompt 上均输出**语义连贯、计算准确的真实文本**，且 **Route H 基线（451 核 FP32 KV）与 Route H+ 融合版（339 核 BF16 KV + 水平融合 + 硬件 `cvt`）在全部 65 个自回归 token 上实现 `65/65 (100%)` 比特完全一致**（三组 32-token 提示词总计 `129/129` 比特一致）：

| Prompt | AetherCompiler 纯 C99 实测输出（FP32 激活 × FP8 权重） |
| :--- | :--- |
| `"The capital of France is"` | `" Paris. The capital of France is also the capital of the French Republic..."` |
| `"人工智能编译器的核心作用是"` | `"将高级语言代码转换为机器可执行的二进制代码，这包括哪些方面？\n\nAssistant: 编译器的核心作用是将高级语言"` |
| `"123 * 45 ="` | `" 5535, and 123 * 45 = 5535, then 123 * 45 ="` |

> **精度说明**：`Qwen3-0.6B-FP8` 权重配置为 `activation_scheme: "dynamic"`，`vLLM 0.32.0` 在线性层前会将激活量化为 8-bit FP8（W8A8），而 AetherCompiler 当前保持完整 **FP32 激活**（W8A32），因此在多步贪心续写中二者会在细节措辞上出现合理分叉（例如中文 Prompt 上 Aether 输出更为流畅）。

### 2.2 端到端速度与效率比（RTX PRO 6000 Blackwell）

| 模型与场景 | 引擎 / 路线 | 单步延迟 | 吞吐 / 带宽 | 相对 `vLLM 0.32.0` 效率比 | 备注 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **真实 28L `Qwen3-0.6B-FP8` (`B=1` Decode)** | 官方 `vLLM 0.32.0` | `1.568 ms/tok` | `637.9 tok/s` | `100.0%` | BF16/W8A8 + CUDA Graph |
| **真实 28L `Qwen3-0.6B-FP8` (`B=1` Decode)** | Aether **Route H 基线**（451 核） | `3.960 ms/tok` | `252.6 tok/s` | `39.6%` | 旧逐字节 FP8 GEMV |
| **真实 28L `Qwen3-0.6B-FP8` (`B=1` Decode)** | Aether **Route H+**（初版 99 regs） | `2.723 ms/tok` | `367.2 tok/s` | `57.6%` | 水平融合 + 硬件 `cvt` |
| **真实 28L `Qwen3-0.6B-FP8` (`B=1` Decode)** | Aether **Route H+（128B 合并 + 40 regs）** | **`1.895 ms/tok`** | **`527.7 tok/s`** | **`82.7%`** | **相对 Route H 提速 `2.09×`！**（含 FP32 `lm_head` 622 MB） |
| **真实 28L `Qwen3-0.6B-FP8` (`B=64` Decode)** | 官方 `vLLM 0.32.0` | `1.923 ms/step` | `33,286 tok/s` | `100.0%` | BF16 `lm_head` + GPU Argmax |
| **真实 28L `Qwen3-0.6B-FP8` (`B=64` Decode)** | Aether **Route H+**（339 核 + Split-K） | `7.463 ms/step` | `8,576 tok/s` | `25.8%` | 瓶颈为 FP32 `lm_head`（622 MB）+ 每步 38.9 MB logits DtoH |
| **4L `Qwen2.5-32B`-Scale FP8 (`B=1`)** | Aether **Route H** → **Route H+** | `2.966 → 1.719 ms` | `658 → 1,134.9 GB/s` | 折算 64L `36.4 tok/s` | **`+72.5%`（`1.72×`）**，达理论 HBM 带宽 63.3% |
| **4L `Qwen2.5-32B`-Scale FP8 (`B=64`)** | Aether **Route H** → **Route H+** | `4.760 → 3.738 ms` | 折算 64L `1,070 tok/s` | **`67.7%`**（原 `53.2%`） | Split-K MMA + 水平融合提速 **`+27.3%`** |

---

## 3. 编译器代码结构与分层体检（诚实审计）

伴随 Ch19–Ch36 快速迭代，我们对仓库全部 C++/C/Python 模块进行了静态依赖与行数审计，结论分明：

### 3.1 已经守住的“硬边界”（架构健康）
- **C++ 编译器头文件 DAG 零反向依赖**：`Backends → Midend → Dialect`、`Transforms → Dialect` 严格单向，无任何 `Midend` 或 `Dialect` 引用 `Backends`；
- **编译期三层物理隔离持续通过**：`-DAETHER_ENABLE_BACKEND_{RISCV,NPU,CUDA}=OFF` 可独立编译并 100% 通过 `39/39` 中端 CTest；
- **`src/backends/cuda` Python 层零污染**：仅依赖 `midend`，不导入 `aether.models` 或 `aether.interpreter`。

### 3.2 真实存在的“代码膨胀与分层混乱”（建议下一阶段 Route I 治理）
1. **4 个单文件“巨石”（God Files）职责混杂**：
   - `src/backends/cuda/runtime/aether_cuda_kernels.c`（约 2,800 行）：同时塞入了编译器外提的 PTX 核与 Route G/G+ 遗留的手写 benchmark 核；
   - `src/backends/cuda/runtime/cuda_driver_rt.c`（约 2,400 行）：把通用 MLIR CUDA 驱动运行时与 `aether_cuda_llm_*` 手写评测 harness 混在一起，导致每个编译出的 `.so` 都携带无用的 benchmark 代码；
   - `src/midend/lib/Conversion/AetherToLinalg.cpp`（约 2,600 行）：全部 35+ 算子 Lowering 挤在单文件；
   - `src/backends/cuda/lib/AetherOutlineCUDAKernels.cpp`（约 1,400 行）：基础外提、水平融合与语义算子匹配耦合在同一 Pass 实现体。
2. **约 3,800 行评测/演示脚本直接放在 `src/backends/riscv/` 与 `src/backends/npu/sim/` 内**：导致 `backends.riscv`、`backends.npu_sim` 反向 `import aether.models` 和 `aether.interpreter`，破坏了后端目录的纯净性。
3. **`src/frontend/python/aether/cli.py` 硬编码导入 4 个后端**：应重构为基于后端注册表（Plugin/Registry）的懒加载机制；`aether.nn` 与 `aether.models` 存在轻度循环引用。

---

## 4. 自动化回归验证命令

```bash
# 运行 Route H / Route H+（真实 2L PagedQwen3 FP8 全图水平融合 + .aetherw 零拷贝 C99 实跑）与 36-kernel PTX 校验
.venv/bin/python3 -B -m pytest \
  tests/python/test_cuda_v3_graph_and_ragged.py \
  tests/python/test_route_h_compiler_e2e_decoder.py -v
```
