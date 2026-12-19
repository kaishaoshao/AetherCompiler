#ifndef AETHER_BACKENDS_RISCV_PASSES_TD
#define AETHER_BACKENDS_RISCV_PASSES_TD

include "mlir/Pass/PassBase.td"

def AetherOutlineMicrokernel : Pass<"aether-outline-rvv-microkernel", "mlir::ModuleOp"> {
  let summary = "Outline bufferized FP32 matmuls and fused FP8 E4M3FN block-128 GEMMs into handwritten RVV 1.0 UKernels";
  let description = [{
    Commercial UKernel outlining pass (analogous to IREE UKernel / TVM TensorIR microkernel):
      1. Matches bufferized rank-2 row-major FP32 `linalg.matmul` and 2D contraction
         `linalg.generic` ops (both untiled identity memrefs and L1-tiled strided subviews),
         lowering them into `func.call @aether_ukernel_gemm_f32`.
      2. Matches fused FP8 E4M3FN block-128x128 dequant-matmul `scf.for` loops emitted by
         `--aether-to-linalg=fuse-dequant-matmul=true`, lowering them into
         `func.call @aether_ukernel_fp8_e4m3_gemm_b128`.
    Both external symbols carry `llvm.emit_c_interface` and link directly against
    `src/backends/riscv/runtime/rvv_microkernel.c` (handwritten RVV 1.0 VLA + persistent
    multi-core `clone()` thread pool).
  }];
  let options = [
    Option<"symbolName", "symbol", "std::string", /*default=*/"\"aether_ukernel_gemm_f32\"",
           "External FP32 UKernel C-interface function symbol name">,
    Option<"fp8SymbolName", "fp8-symbol", "std::string", /*default=*/"\"aether_ukernel_fp8_e4m3_gemm_b128\"",
           "External FP8 E4M3FN block-128 UKernel C-interface function symbol name">,
    Option<"outlineFp8", "outline-fp8", "bool", /*default=*/"true",
           "Outline fused FP8 E4M3FN block-128x128 dequant-matmul loops into RVV 1.0 FP8 UKernel">,
    Option<"minElems", "min-elems", "int64_t", /*default=*/"0",
           "Optional minimum M*N*K static volume to outline FP32 matmuls (0 = outline all)">
  ];
  let dependentDialects = [
    "::mlir::func::FuncDialect",
    "::mlir::linalg::LinalgDialect",
    "::mlir::memref::MemRefDialect",
    "::mlir::scf::SCFDialect"
  ];
}

#endif // AETHER_BACKENDS_RISCV_PASSES_TD
