# Ch41 — CUDA 后端源码精讲：模式 Outlining、跨阶段融合与通用 MLIR→NVVM→PTX 自动代码生成

> 本章对应目录：`src/backends/cuda/`（自包含 C++ Pass `lib/` + Python 编排 `compile_cuda.py` + 零 `nvcc` PTX 8.5 运行时 `runtime/`）。

---

## 1. 双轨 GPU 编译架构：热路径模板 + 任意算子自动代码生成

AetherCompiler 的 CUDA 后端采用**双轨互补**设计，同时兼顾极限性能与任意算子泛化：

```text
.mid.mlir (Contract #2)
  ├─ Pass 1: --aether-outline-cuda-kernels
  │    ├─ CUDAPatternMatchers.cpp   : 匹配 FP8/BF16 GEMM、Flash/PagedAttention、RMSNorm、RoPE、MoE grouped_matmul
  │    └─ CUDAHorizontalFusion.cpp  : 水平/尾声融合（QKV、Gate+Up+SwiGLU、QK-Norm+RoPE+KV、Split-K+Add+RMSNorm、LM-Head+Argmax）
  │    → 命中 48 个零 Spill PTX 8.5 极限内核（RTX PRO 6000 Blackwell B=1 118.3%、B=64 100.6% vLLM）
  │
  └─ Pass 2: --aether-gpu-auto-codegen (AetherGPUAutoCodegen.cpp)
       └─ 兜底所有剩余并行 linalg.generic（GELU/Tanh/Sigmoid/Softplus/Sub/Div/Broadcast/自定义融合链）
          → 生成 gpu.module @aether_auto_gpu_kernels
          → mlir-opt (convert-gpu-to-nvvm) -> mlir-translate -> llc -march=nvptx64 -> 零 .extern PTX 8.5
          → 合并入同一份 CUmodule，共享 GPU 常驻显存与 CUDA Graph！
```

---

## 2. 深度融合核心难点：`CUDAHorizontalFusion.cpp` 分函数导读

核心文件：`src/backends/cuda/lib/CUDAHorizontalFusion.cpp`

### 2.1 `bufferDeadAfter(Value buf, Operation *anchor, ArrayRef<Operation *> chain)`
- **要解决的问题**：经过中端 `AetherStaticMemoryPlan` 后，第 `L` 层的 `Q_norm`、`C_o`、`logits` 等 scratch buffer 会在第 `L+1` 层被再次复用。
- **核心算法**：遍历 `buf` 及其所有 `memref.cast` 别名，找到基本块顺序上在 `anchor` 之后的**第一个非链内使用者 `first`**；若不存在 `first`，或 `first` 是一个将其作为纯覆写输出参数的已知 CUDA 调用（如 `aether_cuda_rmsnorm_3d_f32` 参数 #2、`aether_cuda_matmul_fp8_e4m3_b128_zero` 参数 #3、`aether_cuda_grouped_matmul_*` 参数 #3），则证明 `buf` 在 `anchor` 处严格死亡，可安全消除中间写回。

### 2.2 三大突破 vLLM B=64 瓶颈的跨阶段融合
1. **`fuseQKNormRoPEAndKVWrite`**：将每层 5 次独立调用（`Q_norm`, `K_norm`, `Q_rope`, `K_rope`, `paged_kv_write`）合并为 1 次 `@aether_cuda_fused_qk_norm_rope_kv_write_{i32,i64}`（28 层消减 112 次启动）。
2. **`fuseFP8MatmulAddRMSNorm`**：将 `O_proj`/`Down_proj` 的 Split-K 规约直接融进后续 `add_rmsnorm_out_f32_fp8`，28 层消减 56 次 `reduce_splitk` 启动与中间 `D` 宽缓冲区往返。
3. **`fuseMatmulArgmax`**：在确认 `logits` 于 `argmax` 后死亡的前提下，将 `lm_head` BF16 MMA 与块内 Warp-Shuffle 归约融为一体，将 `B=64` 下的 `77.8 MB` Logits 显存往返压缩至 `607 KB`。

---

## 3. 摆脱“手写 Kernel 依赖”：`AetherGPUAutoCodegen.cpp` 分函数导读

核心文件：`src/backends/cuda/lib/AetherGPUAutoCodegen.cpp`

### 3.1 `isAutoCodegenEligible(linalg::GenericOp gen)`
- 校验：`1 <= rank <= 4`、全 `parallel` 迭代器、`f32`/`i32` MemRef、仅含 `AffineDimExpr`/`AffineConstantExpr`（支持恒等、广播、转置、投影）、以及所有捕获的外部自由变量均为 `arith.constant`（确保能安全克隆进 `IsolatedFromAbove` 的 `gpu.func`）。

### 3.2 `lowerMathOpForPtx(...)`（零 `libdevice` 自包含 PTX SFU 降级）
- 标准 `convert-gpu-to-nvvm` 会把 `math.tanh` / `math.exp` 等降级为外部符号 `@__nv_tanhf`，强依赖 CUDA Toolkit 的 `libdevice.10.bc`。
- `lowerMathOpForPtx` 在克隆计算体时直接用 `LLVM::InlineAsmOp` 发射硬件 SFU 指令（`ex2.approx.f32`、`lg2.approx.f32`、`sqrt.approx.f32`、`rsqrt.approx.f32`、`sin/cos.approx.f32`、`abs.f32`），并用无溢出分支选择公式实现 `tanh`、Abramowitz & Stegun 7.1.26 多项式实现 `erf`，保证生成的 PTX 8.5 **零 `.extern`、零 `.local` Spill**。

### 3.3 `buildAutoGpuKernelFunc` + `emitHostAutoKernelLaunch`
- **设备侧**：以 `memref<1073741824xT>`（Bare-Ptr NVVM ABI）承接任意数量输入/输出指针，外加 `dims[0..R-1]` 与各张量 `strides`，线程 `gid = block_id.x * block_dim.x + thread_id.x` 反解多维坐标 `(c_0, ..., c_{R-1})` 并按各自 `AffineMap` 偏移访存。
- **主机侧**：通过 `memref.extract_strided_metadata` 与 `memref.extract_aligned_pointer_as_index` 打包基址指针与步长元数据到栈上 `alloca`，调用统一分发器 `@aether_cuda_launch_auto_kernel`（`src/backends/cuda/runtime/cuda_auto_codegen_rt.c.inc`），自动接入 `resident_resolve_input/output` 与 CUDA Graph。

---

## 4. 一键验证自动代码生成与零 Spill PTX

```bash
ctest --test-dir build -R mlir_conv_aether_gpu_auto_codegen --output-on-failure
.venv/bin/python3 -B -m pytest tests/python/test_cuda_v3_graph_and_ragged.py -v
```
