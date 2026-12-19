# Changelog

本文件记录 **AetherCompiler** 的重要版本变更（遵循 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/) 规范）。

---

## [Unreleased]（`dev/frontend` 持续演进中）

### Added
- **商业在线服务一等原语（Ch18）**：新增 `aether.paged_kv_write` 与 `aether.paged_attention`（显式 `!aether.chain` 偏序 + C++ GQA/Shape 强校验器 + 双解释器参考实现 + `aether-analyze` 注意力 FLOPs/KV 带宽建模）。
- **连续批处理、投机回滚与多租户 LoRA 模块（`python/aether/nn/serving.py`）**：新增 `PagedKVCacheBlockManager`（支持混合 Prefill+Decode 与投机解码 `rollback`）、`PagedGQAAttention` 与零自定义算子的 `MultiTenantLoRALinear`（基于 `aether.grouped_matmul`）。
- **黑盒导入器扩容**：`torch.export` 扩展至 **50 算子**（新增 `rms_norm` / `rsqrt` / `pow` / `expand` / `split` / `chunk` / `clone` 及标量字面量与 `operator.getitem` 修复，支持标准 HuggingFace `RMSNorm+SwiGLU` 零 Fallback 导入）；`ONNX` 扩展至 **42 算子**（新增 `RMSNormalization` / `SimplifiedLayerNormalization` / `QuickGelu` / `Reciprocal` / `Expand` / `CastLike`）。
- **真实 28 层 `PagedQwen3ForCausalLM` 连续批与投机回滚闭环**：为 `PagedKVCacheBlockManager` 与 `PagedGQAAttention` 补齐 `positions[num_tokens]` Ragged NeoX RoPE 与可选 QK-Norm；在真实 28 层 `Qwen3-0.6B` 上验证混合 Prefill + Continuous-Batch Decode + Speculative Rollback 与独立稠密 Golden 逐位对齐（`CosSim = 1.000000`，`MaxDiff <= 3.05e-05`，生成文本 100% 一致，`.aetherbc = 32.2 KB`）。
- **质量门禁升级**：`CTest 28/28` + `Clang-19 ASan/UBSan 28/28` 全绿。

---

## [Unreleased]

### Added (Backend Alignment & Zero-Warning Sweep)
- **Zero Warnings & Zero Stale Paths Across All 4 Backends**: Verified `0` `-Wall -Wextra` warnings across all 6 C++ backend passes, all 49 NVPTX64 kernels (`aether_cuda_kernels.c`), `cuda_driver_rt.c`, and `x86_memref_rt.c`; cleaned 6 stale historical path comments under `src/backends/`.
- **Custom Op & Auto-Codegen Telemetry Alignment**: Added `aether.cuda_custom_calls` tracking in `AetherOutlineCUDAKernels.cpp` and surfaced `outlined_cuda_custom_calls`, `auto_codegen_gpu_reductions`, and `custom_symbols` in `src/backends/cuda/compile_cuda.py`. Updated `src/backends/npu/isa/compile_npu_isa.py` to tolerate minimal manifests without `abi` and surface `custom_symbols` + `semantic_ops`.
- **Multi-Model Zero-Spill PTX 8.5 Proof**: Verified **115 auto-generated + 245 template** PTX 8.5 kernels across `qwen4_dyn`, `deepseek_v4`, `kimi_k3`, `vit`, and `qwen2_awq` compile with **`0` `.local` spills** and **`0` `.extern`** calls.
- **Tests**: Added `tests/python/test_backend_alignment.py` verifying zero stale paths in `src/backends/`, CUDA/NPU custom-symbol alignment, zero PTX spills, and all 4 backend MLIR passes on the newly lowered midend ops.

### Added (Midend Clean Sweep — 48/48 Ops, 11/11 Model Families)
- **Midend 48/48 Op Coverage & 11/11 Model Families**: Closed every remaining gap in `src/midend/lib/Conversion/` with **0** warnings under `-Wall -Wextra` across all 12 midend C++ files:
  - `LowerRebindOp` (`aether.rebind` → zero-copy identity / `tensor.cast`).
  - `LowerCallOp` (`aether.call @callee` → `func.call @callee`).
  - `LowerGenericCustomOp` (benefit=0 fallback): lowers any unspecialized `aether.custom` op to a destination-passing-style (DPS) external `func.call` returning `()` (`memref` inputs/outputs, `aether.custom_symbol` & `aether.custom_params` preserved, `!aether.chain` token support, recursive `#aether_sh.expr` dynamic dim resolution) — 100% legal in MLIR-19 `one-shot-bufferize`.
  - `LowerMatmulFoldBroadcastRhsOp` (benefit=5) + `findDynamicDimFromUsers` in `LowerBroadcastToOp`: folds `broadcast_to(w:[K,N]|[1,K,N] -> [B,K,N])` directly into batched `linalg.generic` matmul with zero weight copy and full dynamic batch support.
  - `LowerQuantDequantizeOp` & `LowerAWQAndAffineDequantOp`: added OCP `mxfp4` (packed `u8` + `fp4_e2m1fn` + UE8M0 scale), `symmetric_int8`, AutoAWQ `awq_int4` (`[0, 16, 4, 20, 8, 24, 12, 28]` + `qzeros`), and `affine_int4`.
  - Verified via `tests/mlir/Conversion/aether_midend_complete_ops.mlir` (FileCheck) and `tests/python/test_midend_clean_all_models.py` (native `x86_64` `.so` numeric parity for `mxfp4`/`awq_int4`/folded broadcast matmul/`rebind+call+custom` + 11/11 model families compiling through `compile_aetherbc_to_midend`).

### Added (P0 Complete)
- **Midend Lowerings (`src/midend/lib/Conversion/AetherToLinalgConvReduce.cpp`)**: Implemented full lowering patterns for `aether.conv1d` (NCL, groups/stride/padding/dilation/bias), `aether.conv2d` (NCHW, groups/stride/padding/dilation/bias), `aether.reduce_sum`, `aether.reduce_mean`, and `aether.transfer`, verified via FileCheck (`tests/mlir/Conversion/aether_conv_reduce_transfer.mlir`) and native `x86_64` `.so` numerical parity vs NumPy (`tests/python/test_p0_conv_reduce_codegen.py`).
- **GPU Auto-Codegen (`src/backends/cuda/lib/AetherGPUAutoCodegen.cpp`)**: Added 1-axis warp-shuffle (`gpu.shuffle xor`, zero-SMEM, zero-barrier) reduction kernels (`addf`/`mulf`/`maximumf`/`maxnumf`/`minimumf`/`minnumf`/`addi` + fused pre-ops such as RMSNorm sum-of-squares) and `f16`/`bf16`/`i64` element type support with automatic `f32` promotion for inline PTX SFU instructions. Verified PTX 8.5 (`sm_89`) output contains `shfl.sync.bfly.b32`, zero `.extern`, and zero `.local` spills (`tests/mlir/Conversion/aether_gpu_auto_codegen_reduce.mlir`).
- **CUDA FP8 MoE Tensor Core MMA Kernel #49 (`aether_ptx_grouped_fp8_e4m3_mma_b128`)**: Added sparse 3D MoE `m16n8k32` Block-128 FP8 E4M3 Tensor Core kernel with `O(1)` empty-expert skip and 1,728 B SMEM per CTA (`src/backends/cuda/runtime/kernels/moe_grouped.c.inc`), wired via `AETHER_CUDA_MOE_FP8=1` in `cuda_driver_core.c.inc`, `cuda_mlir_fused_fp8_ops.c.inc`, and `cuda_mlir_ops.c.inc`. Verified all **49** NVPTX64 PTX 8.5 kernels compile with **0 `.local` spills**.
- **Qwen4-MoE End-to-End Compilation Check**: Verified native `qwen4_native_layer` (depthwise `conv1d(groups=64)` + `silu` + 3x `GroupedExpertSwiGLU` `grouped_matmul`) compiles through `.aetherbc` → `.mid.mlir` → CUDA `.so` + PTX 8.5 (`0` dynamic allocs, `0` spills); recorded remaining `aether.custom` / dynamic-leading-batch `broadcast_to` items for full `Qwen4MoeForCausalLM` lowering under P1.

### Changed
- **Documentation Sync**: Updated 60 markdown files under `docs/` and `README.md` (~460 path replacements) so all file, tutorial, script, profile, and runtime references match the 6-directory Layout B + `src/midend/profiles/` + `aether.analysis/` structure (**0** remaining stale path mentions).

---

## [v0.3.0]（极简 6 顶层 Layout B + 通用 GPU 自动代码生成 + Blackwell 双超 vLLM + 35B MoE + 全仓零 CC>80） - 2026-12-19

> **版本范围说明**：`v0.3.0` 完成了编译器工程体系的全面收口：采用**极简 6 顶层纵向内聚架构（Layout B）**、新增**摆脱手写 Kernel 依赖的通用 MLIR `linalg.generic -> gpu -> NVVM -> PTX 8.5` 自动代码生成通路**、在 RTX PRO 6000 Blackwell 单一动态 `.so` 上实现 **`B=1` (`118.3%`) 与 `B=64` (`100.6%`) 双双超越官方 `vLLM 0.32.0`**、打通真实 **`Qwen4-35B-A3B` 256 专家稀疏 MoE `grouped_matmul` 三层编译链路**，并将全仓 1,159 个函数的圈复杂度收敛至 **0 个 `CC > 80`**。`main` 分支与 `v0.1.0` / `v0.2.0` 历史 Tag 继续保持冻结。

### 新增功能（Added）

#### 1. 通用 MLIR GPU 自动代码生成（摆脱“手写 Kernel 依赖”）
- **新增 `--aether-gpu-auto-codegen` Pass（`src/backends/cuda/lib/AetherGPUAutoCodegen.cpp`）**：
  - 自动捕获 `--aether-outline-cuda-kernels` 之后剩余的任意并行 `linalg.generic`（支持 1D–4D、动态维度、广播、转置及任意 `arith.*` / `math.*` 融合计算链，如 `GELU`、`Tanh`、`Sigmoid`、`Softplus`、`Erf`、`Sub`、`Div`、`Pow` 等），生成 `gpu.module @aether_auto_gpu_kernels`（Bare-Ptr NVVM ABI）。
  - 内置**零 `libdevice` / 零 CUDA Toolkit 自包含 PTX SFU 降级**（`ex2.approx.f32` / `lg2.approx.f32` / `sqrt.approx.f32` / `rsqrt.approx.f32` / `sin/cos.approx.f32` / 无溢出 `tanh` / A&S 7.1.26 `erf`），自动克隆被捕获的外部 `arith.constant`，产出**零 `.extern`、零 `.local` Spill** 的原生 PTX 8.5。
  - 在 `src/backends/cuda/compile_cuda.py` 中经 `mlir-opt (convert-gpu-to-nvvm) -> mlir-translate -> llc -march=nvptx64` 自动编译并合入同一份嵌入式 PTX 模块，由模块化分发器 `src/backends/cuda/runtime/cuda_auto_codegen_rt.c.inc`（`@aether_cuda_launch_auto_kernel`）透明接入 GPU 常驻显存与 CUDA Graph。
  - 新增 MLIR FileCheck 回归（`tests/mlir/Conversion/aether_gpu_auto_codegen.mlir`）与端到端 Pytest（`test_mlir_gpu_auto_codegen_arbitrary_untemplated_ops_to_ptx85`）。

#### 2. Blackwell 单一动态 `.so` 双超官方 `vLLM 0.32.0`（48 个零 Spill PTX 8.5 内核）
- **三项跨阶段编译器融合 Pass（`src/backends/cuda/lib/CUDAHorizontalFusion.cpp`）**：
  - 基于块序覆写活性分析（`bufferDeadAfter`，安全穿透中端跨层 Scratch Buffer 复用），实现：
    1. `fuseQKNormRoPEAndKVWrite`（每层 5→1，28 层消减 112 次启动）
    2. `fuseFP8MatmulAddRMSNorm`（`O_proj`/`Down_proj` Split-K 规约直接融进 Residual Add + RMSNorm + FP8 输出，消减 56 次 `reduce_splitk` 启动）
    3. `fuseMatmulArgmax`（3-Stage `cp.async` BF16 MMA LM-Head + 块内 Warp-Shuffle Argmax，将 `B=64` 下的 `77.8 MB` Logits HBM 往返压缩至 `607 KB`）
- **RTX PRO 6000 Blackwell 真实 28 层 `Qwen3-0.6B-FP8` 实测（单一动态 `.so`, `T=?, B=?`）**：
  - **`B=64` Decode**：**`1.9105 ms/step` (`33,499.6 tok/s` = `100.6%` of official `vLLM 0.32.0`)**，较基线 `4.1117 ms` 提速 **`2.15×`**。
  - **`B=1` Decode**：**`1.3249 ms/tok` (`754.8 tok/s` = `118.3%` of official `vLLM 0.32.0`)**，**`65/65` Token 比特级一致**。
  - 全部 **48 个** 内嵌 PTX 8.5 内核经 CI 严格锁定 **`0 B` `.local` Spill**。

#### 3. 35B 稀疏 MoE 3D `aether.grouped_matmul` 三层编译链路与真机验证
- 中端语义标注（`aether.semantic_op = "grouped_matmul"`）→ CUDA Outlining（`matchGroupedMatmulLoop` 解析 `scf.for iter_args`，清扫死 `fill`/`copy`，`cuda_full_graph=True, rem_cpu=0`）→ 模块化零 Spill 内核 `src/backends/cuda/runtime/kernels/moe_grouped.c.inc`（#47 FP32 + #48 16B 合并 BF16，`O(1)` 空专家跳过 + 4-Token 寄存器权重复用）。
- 真实 **`Qwen4-35B-A3B` Layer-0（256 专家, `H=2048, I=512, top-8`）** Blackwell 实测：`B=1` (8/256 激活, `96.9%` 稀疏) **`0.0820 ms/layer`**；`B=64` (216/256 激活) **`1.3399 ms/layer` (`1,014.2 GB/s` 持续有效带宽)**，**`CosSim = 1.0000000`**（`max_err <= 2.8e-9`）。

#### 4. NPU 64-bit ISA/ISS 与 C99 连续批 OpenAI 服务
- 新增 `src/backends/npu/isa/`（64-bit 定长二进制 ISA 编码器与纯 C99 `aether-npu-iss` 指令集仿真器）与 `tools/aether_openai_server.py`（纯 C99 连续批引擎 + OpenAI `/v1/chat/completions` SSE 服务）。
- 新增分函数源码精讲教程 `Ch40`（中端 Pass）与 `Ch41`（CUDA 融合与通用自动代码生成）。

### 重构与工程治理（Changed / Refactored）
- **极简 6 顶层 Layout B 目录重构**：将原 15 个碎片化顶层目录收敛为 **`src/`、`models/`、`tests/`、`benchmarks/`、`docs/`、`tools/`**；每个后端（`src/backends/{cuda,riscv,npu,x86}/`）纵向自包含 C++ Pass、Python 编排与设备运行时；40 个碎教程目录整理为 `docs/tutorials/{01-frontend,02-midend,03-backends,04-runtime-serving}/`；统一输出至 `build/bin/*` 与 `build/lib/*`。
- **全仓圈复杂度彻底治理**：完成 8 大热点重构（含 `AetherOutlineCUDAKernels.cpp`、`CUDAHorizontalFusion.cpp`、`AetherStaticMemoryPlan.cpp`、`AetherEmitNPUCmdStream.cpp`、`onnx_importer.py`、`torch_export.py`、`engine.py`、`torch_backend.py`），全仓 **0 个函数 `CC > 80`**（Max CC 从 `173 → 75`，Avg CC `6.91`），并由 `tests/python/test_architecture_layering.py` 永久锁死在 CI 中。

### 质量门禁验证（Verified）
- **Gate 1（Release 构建 + CTest）**：**`46/46`** 通过
- **Gate 2（Midend-Only 独立构建，三后端全关）**：**`39/39`** 通过
- **Gate 3（全量 `.venv` Pytest + 架构/复杂度门禁）**：**`104 passed, 0 failed`**
- **Gate 4（Clang-19 ASan + UBSan 构建 + CTest）**：**`46/46`** 通过

---

## [v0.2.0]（三层解耦中端 + 四大可插拔后端 + 纯 C99 运行时 / Midend & Pluggable Backends） - 2026-12-17

> **版本范围说明**：`v0.2.0` 在保持 `v0.1.0` 前端冻结契约（`.aetherbc` ABI v1.0）完全兼容的基础上，建成 **严格物理三层隔离架构（Frontend → 契约 #1 `.aetherbc` → Midend 契约 #2 `.mid.mlir` → 四大可插拔后端）**、**零依赖纯 C99 推理运行时 `libaether_rt.a`**、**双 Blackwell 实机验证的零 `nvcc` NVIDIA CUDA NVPTX64 后端**、**手写 RVV 1.0 微核 + 裸机 `clone()` 多核线程池** 与 **软硬件协同 DSE 架构师自动报告器**。`main` 分支与 `v0.1.0` 历史 Tag 保持冻结。

### 新增功能（Added）

#### 1. 严格物理三层架构与中端契约 #2（`aether.midend.v1`）
- **C++ 物理拆库与独立编译开关**：
  - `compiler/lib/Midend/`（`libAetherMidend.a`）：零后端依赖，通过 `-DAETHER_ENABLE_BACKEND_RISCV=OFF -DAETHER_ENABLE_BACKEND_NPU=OFF -DAETHER_ENABLE_BACKEND_CUDA=OFF` 可独立编译并 100% 通过 `38/38` Midend CTest。
  - 三大后端独立库：`libAetherBackendRISCV.a`、`libAetherBackendNPU.a`、`libAetherBackendCUDA.a` 分别受 `AETHER_ENABLE_BACKEND_*` CMake 开关控制。
- **契约 #2（`.mid.mlir` + `.midend_manifest.json`）**：`midend/run_midend.py` 自动验证零前端 `aether.*` 算子残留且零后端符号（`aether_ukernel_` / `aether_cuda_` / `aether.npu_cmdstream` / `llvm.*`）泄漏；**1 份中端产物直接喂给所有可插拔后端**。
- **中端硬件无关核心 Pass 管线**：
  - 全量 LLM / MoE / FP8 / 控制流（`aether.cond`/`while` → `scf`）/ `paged_attention` Lowering（`--aether-to-linalg`）。
  - **在线 Softmax 分块 FlashAttention（`--aether-to-linalg=flash-attention=true flash-br=32 flash-bc=32`）**：消除 `O(S²)` 注意力分数矩阵物化，`H=8, S=512, D=64` 下静态工作区降低 **`88.9%–93.8%`**（`CosSim = 1.000000`, `MaxDiff = 5.96e-08`）。
  - 零物化 FP8 E4M3FN Block-128 反量化矩阵乘融合（`fuse-dequant-matmul=true`）、Linalg 逐元素融合（`--aether-linalg-fuse`）、Sethi-Ullman 最小峰值内存调度、双层 SRAM/DDR 静态零 `malloc` 内存规划（`--aether-static-memory-plan`）与 DMA Ping-Pong 暂存分析。

#### 2. 四大可插拔后端（统一消费契约 #2）
- **后端 1 · 原生 x86_64 CPU（`backends/x86_cpu/`）**：LLVM-19 编译为**零外部 MLIR `.so` 依赖**的自包含 `lib<stem>.so`（内置 `x86_memref_rt.c`），作为全栈数值黄金对拍基准。
- **后端 2 · RISC-V 64-bit 裸机/Linux 静态 ELF（`backends/riscv/` + `libAetherBackendRISCV.a`）**：
  - 零 sysroot 静态 ELF（`rv64gc` & `rv64gcv` VLA RVV 1.0），通过 `--aether-outline-rvv-microkernel` 自动外提 FP32 与 FP8 E4M3FN Block-128 矩阵乘。
  - 手写 `Mr=4 × Nr=2*VL` RVV 1.0 寄存器分块微核 + 无分支位级 FP8 向量解码 + 裸机 `clone()` 常驻多核线程池（`AETHER_RV_THREADS=1|2|4`，零 glibc / 零 libpthread / 零模型 `malloc`）。
  - 在 QEMU 8.2.2 RVV 1.0 实机跑通 **28 层完整真实 `Qwen3-0.6B-FP8`**（`36.8 KB` ELF, `0 malloc`, `CosSim=1.000000`, `'The capital of France is Paris'`）及 64 核服务器真实 `Qwen4-35B-A3B` / `DeepSeek-V4-Flash` / `Kimi-K3.1-Pro`（`3.03×–3.69×` 4 核加速）。
- **后端 3 · 零 `nvcc` NVIDIA GPU NVPTX64 后端（`backends/cuda/` + `libAetherBackendCUDA.a`）**：
  - 无需本机安装 CUDA Toolkit：使用 LLVM-19 `clang-19 --target=nvptx64-nvidia-cuda -march=sm_89` 离线生成 482 行标准 **PTX 8.5**（32×33 防 Bank Conflict 共享内存 FP32 GEMM + 零物化 FP8 Block-128 GEMM），运行时 `dlopen("libcuda.so.1")` 在驱动内实时 JIT 为原生 Blackwell `sm_120` SASS。
  - **双 Blackwell GPU 实机验证**：
    - **RTX 5060 Ti（16 GB, `sm_120`）**：`ptxas -arch=sm_120` 确认 **36–38 寄存器、0 bytes spill**；FP32 GEMM `1024³` **`1092.08×`**（`754.9 GFLOPS`）、SwiGLU **`662.30×`**、FP8 B128 **`22.21×`（`828.1 GFLOPS`）**，`CosSim=1.0000000`。
    - **RTX PRO 6000 Blackwell（96 GB, `sm_120`）真实 2026 前沿模型 Layer-0 权重**：`Qwen4-35B-A3B` **`656.39×`**（`1.670 ms`）、`DeepSeek-V4-Flash-0731` 真实 `F8_E4M3`+`F8_E8M0` **`50.14×`（`0.615 ms`, `1745.7 GFLOPS`）**、`Kimi-K3.1-Pro` 7168 维 KDA **`115.21×`**（`4.603 ms`），全数 **`CosSim=1.0000000`**。
- **后端 4 · 未知 NPU 多核周期精确仿真器与 Co-Design DSE 架构师报告器（`backends/npu_sim/` + `libAetherBackendNPU.a`）**：
  - `--aether-emit-npu-cmdstream` 下发异步 DMA / Cube / VPU / NoC（Ring & Tree）命令流与 Ping-Pong 双缓冲调度。
  - **`codesign_dse_report.py`**：5.36 秒自动扫描 6 大模型原型 × 4 大芯片维度（SRAM `128K–2M` × DDR `64–256 GB/s` × Cube `16×16/32×32` × Cluster `1C–8C Ring/Tree`），自动锁定 **`512 KB SRAM / 128 GB/s DDR / 2× 16×16 Cube / 4C Tree`** Pareto 流片甜点并输出 Markdown 报告、JSON 数据集与 Perfetto 泳道追踪。

#### 3. 统一商业 CLI 与零依赖纯 C99 推理运行时
- **`aether-compile --bytecode ... --backend {x86_cpu,riscv_gc,riscv_gcv,cuda,npu_sim}`**：一键输出标准化部署包 `aether_package.json`（`aether.package.v1`）。
- **纯 C99 运行时库 `runtime/libaether_rt.a` + `aether-run`**：零 Python / 零 LLVM / 零第三方依赖，通过统一 `aether_session_*` C API 透明驱动 `x86_cpu` / `riscv_gc` / `riscv_gcv` / `cuda` 产物包。
- **全套实战教程**：新增 `Ch18`–`Ch29`（共 30 章完整教程 + 附录）。

### 修复（Fixed）
- 修复 `aether.slice` Verifier（`AetherDialect.cpp`）中 `I64Attr` 无符号比较导致负数切片区间绕过校验与 `-Wtype-limits` 告警的问题（同步回填至 `release/v0.1.0-frontend` 与 `dev/frontend`）。
- 修复 `AetherOutlineCUDAKernels` 在 `N <= 128` 经 `--canonicalize` 折叠单次 `n0` 循环后的 FP8 融合循环匹配边界。
- 消除 `backends/x86_cpu` 与 `backends/cuda` 动态库对宿主机 `libmlir_c_runner_utils.so` 的外部依赖，实现跨机器零依赖可移植部署。

### 质量门禁（Verification Gates）
- **Gate 1 (Release CTest, RISCV+NPU+CUDA 全开)**：`43 / 43 PASSED`
- **Gate 2 (Midend-Only CMake, 三大后端全关)**：`38 / 38 PASSED`
- **Gate 3 (Full `.venv` Pytest)**：`78 passed, 24 skipped`（0 failures）
- **Gate 4 (Clang-19 ASan + UBSan CTest)**：`43 / 43 PASSED`（0 sanitizer findings）

---

## [v0.1.0]（仅前端部分 / Frontend-Only） - 2026-12-14

> **版本范围说明**：`v0.1.0` 仅包含 **AetherCompiler 编译器前端（Frontend）全栈能力** 以及严格隔离的 **中后端交接契约样板（`Conversion/AetherToLinalg` & `midend-demo/`）**，**不包含**特定自研 NPU 的中后端 Tiling、片上 SRAM 调度、DMA 异步双缓冲或硬件指令集 Codegen。前后端唯一交接边界为冻结的 **`.aetherbc`（ABI v1.0）** 与 **`weights_plan.json`**。

### 支持功能清单（Supported Features）

#### 1. 三层解耦 MLIR-19 方言与强类型契约（C++17 / `libmlir-19-dev`）
- **Layer 0 (`aether_sh`)**：符号维度与复合代数表达式（`const` / `sym` / `add` / `sub` / `mul` / `floordiv` / `ceildiv` / `mod` / `min` / `max`）；L0 符号约束 `aether.assume` 与 `--aether-simplify-constraints`（编译期 `ceildiv` 整除化简与矛盾拦截）。
- **Layer 1 (`aether`)**：硬件无关严格图 IR（`!aether.tensor` / `!aether.buffer` / `!aether.chain` / `!aether.opaque`），覆盖全量商业 AI 算子与精度：
  - 数值类型：`f32` / `f16` / `bf16` / `f8E4M3FN` / `f8E5M2` / **`!aether.fp8_e8m0fnu`**（OCP UE8M0 纯指数缩放）/ **`!aether.fp4_e2m1fn`**（OCP MXFP4/NVFP4）/ `i64` / `i32` / `i8` / `u8` / `i4` / `bool`。
  - 核心算子：`matmul`、**`grouped_matmul`**（3D 融合专家 CSR Grouped GEMM）、`rms_norm`、`layer_norm`、`conv1d`、`conv2d`、`softmax`、`embedding`、`silu` / `gelu` / `relu` / `sigmoid` / `tanh` / `exp` / `sqrt` / `neg` / `reduce_mean` / `reduce_sum` / `scale` / `cast` / `reshape` / `transpose` / `broadcast_to` / `concat` / `slice`、`buffer_slice_store`。
  - 低比特量化契约：`aether.quant.dequantize`（支持 `fp8_block`、`fp8_ue8m0`、`mxfp4`、`awq_int4`、`symmetric_int8`、`affine_int4`）。
  - 进阶控制流与模块化：`aether.cond` / `aether.while` / `aether.yield` 多 Region 结构化控制流；`aether.call` 子图模块化与 `--aether-inline-calls`；`aether.custom` 带参数字典的硬件扩展逃生舱。
  - 多卡分布式原语：`aether.transfer`、`aether.collective.all_reduce` / `all_gather` / `all_to_all`。
- **Layer 2 (`aether_r`)**：面向 Python SDK 与外部导入器的宽松构图层，经 `--aether-frontend-pipeline` 彻底合法化至 Layer 1（零 `aether_r.*` 残留）。
- **ABI v1.0 二进制契约（`.aetherbc`）**：`BytecodeDialectInterface`（Major=1, Minor=0）版本校验、C++ 无损往返校验及 100% `AetherOps.td` ↔ `aether_core.cpp` 绑定完备性门禁。

#### 2. 真单源构图、L3 图优化管线与离线权重打包
- **真单源直连构图**：`Graph(..., native_direct=True)` 构图期直连 C++ MLIR-19 `OpBuilder`（配合零 I/O `sys._getframe(2)` 源码定位），28 层 7B 模型编译导出 `.aetherbc` 耗时约 `20–40 ms`。
- **L3 硬件无关优化（`--aether-opt-pipeline`）**：
  - `EliminateIdentityOps`：恒等消除、连续 Reshape 合并、`bf16/f16 -> f32 -> bf16/f16` 无损冗余 Cast 链消除、连续 Transpose 合成。
  - `FoldExternalWeightTranspose`：折叠 2D/3D 外部权重转置（含 MoE `#transpose_0_2_1`），并支持**穿透 `aether.quant.dequantize`** 同步折叠 FP8 权重与 `UE8M0` scale（自动交换 `group_shape`）。
  - `FuseHorizontalMatmul`：共享激活的 QKV / Gate+Up 水平 GEMM 自动融合为单次大 GEMM + Slice。
  - `--aether-auto-mixed-precision="dtype=bf16|f16"` 与 `--aether-specialize-shapes`。
- **离线权重打包器（`python/aether/weights/packer.py`）**：自动读取 `.aetherbc` 内嵌的 `aether.weight_plan` / `weights_plan.json`，离线执行 `transpose` / `concat`（兼容 PyTorch Tensor、`float8_e4m3fn`、`float8_e8m0fnu` 与 NumPy ndarray）。

#### 3. 工业黑盒导入、自动子图切分与模型库
- **双黑盒导入生态**：`torch.export`（含递归 SymPy 复合 `SymInt` → `aether_sh.expr`）与 `ONNX Opset 14–21`（36 算子）。
- **黑盒自动子图切分器**：`from_torch_export_hybrid` / `from_onnx_hybrid` 遇到不支持算子自动切分为多段 Aether `.aetherbc` 子图 + CPU Fallback 混合执行。
- **11 套标准化模型包（`python/aether/models/`）**：`qwen3`、`qwen2_awq`、`granite_moe`、`whisper`、`vit`、`mamba`、`smolvlm`、`deepseek_moe`，以及 2026 前沿参考模型 **`qwen4_moe`**、**`deepseek_v4`**、**`kimi_k3`**。
- **13 套真实开源模型权重端到端验证**：
  - 本地 8 套（WSL CPU Golden 对拍）：`Qwen3-0.6B`、`Qwen3-0.6B-FP8`、`Qwen2.5-0.5B-AWQ`、`Granite-3.1-1B-MoE (32E)`、`Whisper-tiny`、`ViT-tiny`、`Mamba-130M`、`SmolVLM-256M`（全部 `CosSim = 1.000000`）。
  - 远端真机 5 套（RTX PRO 6000 Blackwell 96 GB）：`Qwen2.5-VL-7B (16 GB BF16, 0.00e+00)`、`DeepSeek-V4-Flash (43L FP8 UE8M0 128×128)`、`DeepSeek-V4.1-Flash (40L FP8 UE8M0 32×32)`、`Qwen4-35B-A3B (40L Hybrid Gated DeltaNet + 256E 3D Grouped MoE)`、`Kimi-K3.1-Pro (93L 896E MXFP4)`。

#### 4. 商业工具链、软硬协同分析器与诊断基础设施
- **商业打包**：`scikit-build-core` 一键 `pip install -e .`（零 `PYTHONPATH` 导入 `aether._core`）。
- **双 CLI 工具**：
  - `aether-compile`：支持 13 种模型（含 `qwen4-moe` / `deepseek-v4` / `deepseek-v41` / `kimi-k3` 免下载权重架构预设）、SHA-256 `.aetherbc` 磁盘缓存（含 ABI 失效与 LRU 淘汰）、以及 `--analyze` 一条命令产出 `.aetherbc` + `.mlir` + `weights_plan.json` + `codesign_report.json` + `manifest.json`。
  - `aether-analyze`：无需 Python 模型源码或 PyTorch，直读 `.aetherbc` 输出全算子 FLOPs（含 MoE 活跃算力）、亚字节权重显存（`0.5 B` FP4/INT4）、SSA Liveness 峰值激活 SRAM、状态 Buffer 与多卡通信瓶颈判定。
- **源码高亮诊断与双解释器**：`ScopedDiagCapture` + `AetherCompileError` 精确回指 Python 建模行号；零依赖纯 Python `AetherInterpreter` 与 GPU 加速 `AetherTorchInterpreter` 双参考后端。

#### 5. 严格隔离的中后端交接参考样板与全栈文档教程
- **中后端零依赖交接样板（仅作参考模板）**：`compiler/lib/Conversion/AetherToLinalg/` + `midend-demo/` 演示仅消费 `.aetherbc` + `weights_plan.json` 编译为原生 LLVM x86_64 `.so` 并通过纯 `ctypes + numpy` 执行（含 `RMSNorm` + 3D `GroupedExpertSwiGLU` 与量化转置折叠 `UE8M0` Linear，`CosSim = 1.000000`）。
- **质量门禁**：`CTest 26/26` + `Clang-19 ASan/UBSan 26/26` + 轻量 CI `Pytest 47 passed` + 全量端到端 `Pytest 60/60` + 200 轮随机 Fuzz + GitHub Actions CI。
- **全套文档与教程**：架构设计规范 `docs/frontend/00~05`、发布说明 `docs/frontend/RELEASE_NOTES_v0.1.0-frontend.md` 以及四卷本逐行实战教程 `Ch00`–`Ch17` + 附录 A。

### 不包含范围（Out of Scope in `v0.1.0`）
- 特定自研 NPU 芯片的中后端优化（硬件 Tiling、片上 SRAM 内存规划、DMA 搬运调度、自定义 ISA 指令选择与二进制汇编）。
- 面向物理 NPU 设备的 C++ Runtime 驱动、内存池与多卡硬件集合通信库（NCCL/HCCL 级实现）。
