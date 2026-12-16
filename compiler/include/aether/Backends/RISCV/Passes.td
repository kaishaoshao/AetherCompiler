#ifndef AETHER_BACKENDS_RISCV_PASSES_TD
#define AETHER_BACKENDS_RISCV_PASSES_TD

include "mlir/Pass/PassBase.td"

def AetherOutlineMicrokernel : Pass<"aether-outline-rvv-microkernel", "mlir::ModuleOp"> {
  let summary = "Outline bufferized FP32 linalg.matmul / contraction ops into external handwritten RVV 1.0 UKernel calls";
  let description = [{
    Commercial UKernel outlining pass (analogous to IREE UKernel / TVM TensorIR microkernel):
    matches bufferized rank-2 row-major FP32 `linalg.matmul` and 2D contraction
    `linalg.generic` ops (both untiled identity memrefs and L1-tiled strided subviews),
    casts operands to canonical strided rank-2 memrefs, and lowers them into
    `func.call @aether_ukernel_gemm_f32` backed by handwritten RVV 1.0 intrinsics
    (`backends/riscv/runtime/rvv_microkernel.c`) via MLIR's `llvm.emit_c_interface` ABI.
  }];
  let options = [
    Option<"symbolName", "symbol", "std::string", /*default=*/"\"aether_ukernel_gemm_f32\"",
           "External UKernel C-interface function symbol name">,
    Option<"minElems", "min-elems", "int64_t", /*default=*/"0",
           "Optional minimum M*N*K static volume to outline (0 = outline all eligible rank-2 FP32 matmuls)">
  ];
  let dependentDialects = [
    "::mlir::func::FuncDialect",
    "::mlir::linalg::LinalgDialect",
    "::mlir::memref::MemRefDialect"
  ];
}

#endif // AETHER_BACKENDS_RISCV_PASSES_TD
