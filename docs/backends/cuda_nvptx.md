# NVIDIA GPU 后端技术手册（CUDA / NVPTX64 PTX 8.5）

CUDA 后端位于 **`src/backends/cuda/lib/`**（C++ Outlining & Fusion Pass）与 **`src/backends/cuda/`**（编译驱动 + 模块化纯 C99 CUDA Runtime 与 PTX 8.5 内核库），目标覆盖 NVIDIA Ampere (`sm_80`) / Ada (`sm_89`) / Hopper (`sm_90`) / **Blackwell (`sm_120`)** 全系列 GPU。

---

## 1. 核心架构：全链路 MLIR 编译到单一动态 `.so`

AetherCompiler **不依赖 PyTorch / cuBLAS / cuDNN / TensorRT**，完整执行链为：
1. **Contract #2 (`.mid.mlir`)** → `aether-opt --aether-outline-cuda-kernels`：将 Bufferize 后的 `linalg` / `scf` 计算图模式匹配并 Outline 为目标 GPU ABI 调用；
2. **MLIR LLVM Lowering** → `mlir-opt` + `mlir-translate` + `clang-19 -O3`：将宿主侧控制流、动态维度推导、地址偏移与内核调度编译为原生 x86_64 宿主胶水代码；
3. **模块化 CUDA Driver + 48 个内嵌零 Spill PTX 8.5 内核**（`src/backends/cuda/runtime/`）：链接为**单一动态共享库 `lib<model>.so`**，在运行期通过原生 `libcuda.so` Driver API (`cuModuleLoadDataEx`) JIT 编译 PTX 8.5 为目标架构 SASS（例如 Blackwell `sm_120` 原生指令）。

---

## 2. C++ MLIR Pass 技术细节 (`src/backends/cuda/lib/`)

| 源文件 | 核心技术 |
| :--- | :--- |
| `CUDAPatternMatchers.cpp` | 精确识别 `linalg.generic` / `linalg.matmul` 语义模式：FP8 块量化融合反量化 GEMM/GEMV、BF16/FP32 Matmul、RMSNorm、Q/K Head RMSNorm、Ragged NeoX RoPE、SwiGLU (`SiLU(gate)*up`)、Residual Add、Tiled FlashAttention、Paged KV Append/Decode、以及 **GPU Top-1 Argmax**（消除 Decode 步 600 KB logits D2H 拷贝） |
| `CUDAHorizontalFusion.cpp` | **水平算子融合 Pass**：自动识别共享同一输入激活的并行投影（`Q/K/V` 三路合并为单次 `qkv_fused` 发射；MLP `Gate + Up` 两路合并为单次 `gate_up_swiglu` 融合发射），显著削减 Kernel Launch 开销与重复加载隐藏状态 |
| `AetherOutlineCUDAKernels.cpp` | 将匹配到的计算子图改写为标准 `_aether_cuda_*` 外部调用，自动推导动态形状 `(T, B, seq_len)` 与步长，并保持所有中间缓冲区 100% 静态复用（热路径零 `cudaMalloc`） |

---

## 3. 48 个内嵌零 Spill PTX 8.5 高性能内核 (`src/backends/cuda/runtime/kernels/`)

所有内核均以纯内联 PTX 8.5 汇编/模块形式按域拆分在 5 个 `.c.inc` 文件中（含 `gemm_fp8_mma_v2.c.inc`），经 `ptxas -v` 实测全部满足 **`0 bytes stack frame / 0 bytes spill stores / 0 bytes spill loads`**：

| 文件 | 包含内核与底层微架构优化 |
| :--- | :--- |
| **`gemv_fp8.c.inc`** | **128B Warp-Coalesced FP8 E4M3 128×128 块量化 GEMV**（`39–40` 寄存器/线程，零溢出）：利用 Warp 级向量化 `ld.global.nc.v4.u32` 合并加载 128B 连续缓存行，在寄存器内用位运算直接解包 E4M3 尾数/指数并乘以块缩放因子，单 Warp 归约写回；配套 **128B 合并 BF16 GEMV**（专用于 `lm_head` 词表投影） |
| **`gemm_mma.c.inc`** | **Blackwell / Ampere Tensor Core MMA GEMM**（`mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`）：支持 Prefill 与高并发 Decode (`B=64`)，在 `m64` 分块下于 RTX PRO 6000 实测达到 **227 TFLOPS** BF16 峰值吞吐，同步支持 FP8 在线转 BF16 喂入 Tensor Core |
| **`attention_kv.c.inc`** | **Tiled Online-Softmax FlashAttention**（Prefill 单次多 Token 并行）+ **GQA PagedAttention Decode**（支持 `block_table` 分页 KV 查找、动态序列长度掩码与 Warp Shuffle 在线 Softmax）+ **Ragged KV Cache Append** |
| **`elementwise_norm.c.inc`** | **Warp-Shuffle RMSNorm**、**Fused Residual Add + RMSNorm**、**Ragged NeoX RoPE**、**Fused SwiGLU**、**Embedding Lookup**，以及 **#37 号内核 `aether_ptx_argmax_f32_i32`**（两阶段 Block-Reduce Top-1 归约，`36` regs, `0 B` spill，将 D2H 通信从 `151,936 × 4 B = 607 KB` 压降至 `4 B` 单整数！） |

---

## 4. 运行时关键优化 (`src/backends/cuda/runtime/`)

1. **模块化纯 C99 Driver（零 benchmark 污染）**：
   - `cuda_driver_core.c.inc`：原生 `libcuda.so` 动态加载、上下文/Stream/显存高水位工作区管理、`.aetherw` 零拷贝 mmap 加载；
   - `cuda_mlir_ops.c.inc` & `cuda_mlir_fused_fp8_ops.c.inc`：面向 MLIR Outlined 符号的运行时分发桥接。
2. **BF16 `lm_head` 离线/加载期自动压缩**：
   - 将 FP32 `lm_head` 权重（`151,936 × 1024 × 4 B = 622 MB`）在加载期自动压缩为 BF16（`311 MB`，带宽直接减半），Decode `B=64` 吞吐提升 **+81.5%** 且 65 Token 贪心解码比特级不变。
3. **单一动态 `.so` (`T=?, B=?`) + High-Watermark Safe Shape-Bucketed CUDA Graph**：
   - 一份编译产物同时覆盖 **Prefill（任意 `T`）**、**Decode (`B=1`)** 与 **并发批处理 (`B=2..64`)**；
   - 针对典型批大小桶（如 `B ∈ {1, 2, 4, 8, 16, 32, 64}`）自动执行首次 `cuStreamBeginCapture` 捕获 CUDA Graph，并严格保证所有临时显存地址位于高水位静态池内，后续推理通过单次 `cuGraphLaunch` 零 CPU 开销重放整张 28 层 Transformer 计算图。

---

## 5. 实测性能（RTX PRO 6000 Blackwell · 真实 28L `Qwen3-0.6B-FP8`）

| 指标 | AetherCompiler (单动态 `.so`) | 官方 `vLLM 0.32.0` | 对比结论 |
| :--- | :---: | :---: | :--- |
| **Prefill (`T=5`)** | **`2.0829 ms`** | — | 单次并行 Prefill 较逐 Token 提速 **`4.58×`** |
| **Decode (`B=1`)** | **`1.3249 ms/tok` (`754.8 tok/s`)** | `1.5677 ms/tok` (`637.9 tok/s`) | **`118.3%` of vLLM（领先 +18.3%）**，65/65 Token 比特级一致 |
| **Decode (`B=64`)** | **`1.9105 ms/step` (`33,499.6 tok/s`)** | `1.924 ms/step` (`33,286 tok/s`) | **`100.6%` of vLLM**（融合 QK-Norm/RoPE/KV + 融合 Split-K/Add-RMSNorm + 融合 BF16 LM-Head/Argmax，提速 `2.15×`） |
| **35B MoE (`Qwen4-35B-A3B`)** | **`0.0820 ms/L` (`B=1`) / `1.3399 ms/L` (`B=64`, `1,014.2 GB/s`)** | — | 真实 256-Expert Layer-0 权重，`O(1)` 空专家跳过，**`CosSim = 1.0000000`** |


---

## 5. 通用 MLIR→NVVM→PTX 8.5 自动代码生成（`--aether-gpu-auto-codegen`）

为彻底摆脱“新算子必须手写 CUDA Kernel”的限制，`src/backends/cuda/lib/AetherGPUAutoCodegen.cpp` 提供了通用回退编译管线：
- 在 `--aether-outline-cuda-kernels` 之后运行，自动捕获所有剩余并行 `linalg.generic`（1D–4D、动态维度、广播、转置、任意 `arith`/`math` 融合链，如 `GELU`/`Tanh`/`Sigmoid`/`Softplus`/`Erf`/`Sub`/`Div`）。
- 自动发射自包含 `gpu.module @aether_auto_gpu_kernels`（内联 PTX SFU 指令，**零 `libdevice` `.extern`、零 `.local` Spill**），经 `mlir-opt (convert-gpu-to-nvvm) -> mlir-translate -> llc -march=nvptx64` 编译为 PTX 8.5 并合入同一份 `CUmodule`，通过 `src/backends/cuda/runtime/cuda_auto_codegen_rt.c.inc` 共享 GPU 常驻显存与 CUDA Graph。
