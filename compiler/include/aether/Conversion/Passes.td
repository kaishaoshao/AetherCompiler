#ifndef AETHER_CONVERSION_PASSES_TD
#define AETHER_CONVERSION_PASSES_TD

include "mlir/Pass/PassBase.td"

def ConvertAetherToLinalg : Pass<"aether-to-linalg", "mlir::ModuleOp"> {
  let summary = "Reference midend lowering: Layer 1 `aether` contract -> MLIR standard `func + tensor + linalg + scf`";
  let description = [{
    Strictly isolated reference lowering template demonstrating how a future
    NPU midend/backend consumes the Layer 1 `aether` dialect / `.aetherbc`
    contract and lowers it into standard MLIR `func`, `tensor`, `linalg`,
    `scf`, `arith`, and `math` dialects with zero `aether` ops remaining.
  }];
  let dependentDialects = [
    "::mlir::arith::ArithDialect",
    "::mlir::func::FuncDialect",
    "::mlir::linalg::LinalgDialect",
    "::mlir::math::MathDialect",
    "::mlir::scf::SCFDialect",
    "::mlir::tensor::TensorDialect"
  ];
}

#endif // AETHER_CONVERSION_PASSES_TD
