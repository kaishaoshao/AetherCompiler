#ifndef AETHER_BACKENDS_CUDA_PASSES_TD
#define AETHER_BACKENDS_CUDA_PASSES_TD

include "mlir/Pass/PassBase.td"

def AetherOutlineCUDAKernels : Pass<"aether-outline-cuda-kernels", "mlir::ModuleOp"> {
  let summary = "Outline bufferized FP32 matmuls & fused FP8 E4M3FN block-128 GEMMs into NVIDIA GPU CUDA/NVPTX kernel launches";
  let description = [{
    NVIDIA GPU Backend outlining pass consuming Contract #2 `.mid.mlir`:
      1. Outlines row-major rank-2 FP32 `linalg.matmul` and 2D contraction `linalg.generic`
         ops into `func.call @aether_cuda_gemm_f32` (`llvm.emit_c_interface`).
      2. Outlines fused FP8 E4M3FN block-128x128 dequant-matmul loops into
         `func.call @aether_cuda_fp8_e4m3_gemm_b128` (`llvm.emit_c_interface`).
    Both runtime symbols are backed by `src/backends/cuda/runtime/cuda_driver_rt.c` +
    LLVM-19 NVPTX64 PTX 8.5 kernels (`src/backends/cuda/runtime/aether_cuda_kernels.c`)
    loaded via `dlopen("libcuda.so.1")` with zero compile-time CUDA Toolkit dependency!
  }];
  let options = [
    Option<"fp32Symbol", "fp32-symbol", "std::string", /*default=*/"\"aether_cuda_gemm_f32\"",
           "External CUDA FP32 GEMM C-interface symbol name">,
    Option<"fp8Symbol", "fp8-symbol", "std::string", /*default=*/"\"aether_cuda_fp8_e4m3_gemm_b128\"",
           "External CUDA FP8 E4M3FN block-128 GEMM C-interface symbol name">,
    Option<"minElems", "min-elems", "int64_t", /*default=*/"0",
           "Minimum M*N*K static volume to offload to GPU (0 = offload all eligible GEMMs)">,
    Option<"fuseHorizontalMlp", "fuse-horizontal-mlp", "bool", /*default=*/"false",
           "Fuse sibling Gate+Up GEMMs + SwiGLU into a single @aether_cuda_fused_gate_up_swiglu_f32 call">,
    Option<"fuseAddRmsNorm", "fuse-add-rmsnorm", "bool", /*default=*/"false",
           "Fuse Residual Add + RMSNorm into a single @aether_cuda_add_rmsnorm_f32 call">,
    Option<"fuseHorizontalQkv", "fuse-horizontal-qkv", "bool", /*default=*/"false",
           "Fuse sibling FP8 Q+K+V projections sharing the same input into a single @aether_cuda_fused_fp8_qkv call">
  ];
  let dependentDialects = [
    "::mlir::func::FuncDialect",
    "::mlir::linalg::LinalgDialect",
    "::mlir::memref::MemRefDialect",
    "::mlir::scf::SCFDialect"
  ];
}

def AetherGPUAutoCodegen : Pass<"aether-gpu-auto-codegen", "mlir::ModuleOp"> {
  let summary = "Automatically lower remaining parallel linalg.generic ops to GPU/NVVM PTX kernels (zero handwritten templates)";
  let description = [{
    Generic MLIR GPU codegen fallback pass running after `--aether-outline-cuda-kernels`:
      - Converts any remaining parallel `linalg.generic` (rank 1..4, arbitrary elementwise,
        broadcast, transpose, or fused arith/math chain) into a self-contained
        `gpu.module @aether_auto_gpu_kernels` kernel (`gpu.func @aether_auto_kernel_<id>`)
        using PTX-native SFU inline asm for transcendentals (zero `libdevice` / `nvcc`).
      - Replaces the host op with a generic runtime dispatch call
        `@aether_cuda_launch_auto_kernel` that shares GPU-resident buffers & CUDA Graphs.
  }];
  let dependentDialects = [
    "::mlir::arith::ArithDialect",
    "::mlir::func::FuncDialect",
    "::mlir::gpu::GPUDialect",
    "::mlir::linalg::LinalgDialect",
    "::mlir::LLVM::LLVMDialect",
    "::mlir::math::MathDialect",
    "::mlir::memref::MemRefDialect",
    "::mlir::scf::SCFDialect"
  ];
}

#endif // AETHER_BACKENDS_CUDA_PASSES_TD
