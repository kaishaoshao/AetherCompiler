#ifndef AETHER_TRANSFORMS_PASSES_TD
#define AETHER_TRANSFORMS_PASSES_TD

include "mlir/Pass/PassBase.td"

def LegalizeRelaxedOps : Pass<"aether-legalize-relaxed", "mlir::ModuleOp"> {
  let summary = "Lower all aether_r relaxed ops into strict aether dialect ops";
  let dependentDialects = [
    "::aether::AetherDialect",
    "::aether::sh::AetherSHDialect"
  ];
}

def EliminateIdentityOps : Pass<"aether-elim-identity", "mlir::ModuleOp"> {
  let summary = "Eliminate redundant identity broadcast/reshape/transpose/scale/cast ops and fuse consecutive transposes";
  let dependentDialects = [
    "::aether::AetherDialect",
    "::aether::sh::AetherSHDialect"
  ];
}

def FoldExternalWeightTranspose : Pass<"aether-fold-weight-transpose", "mlir::ModuleOp"> {
  let summary = "Fold static aether.transpose(aether.constant.external) into compile-time transposed weight layout";
  let dependentDialects = [
    "::aether::AetherDialect",
    "::aether::sh::AetherSHDialect"
  ];
}

def FuseHorizontalMatmul : Pass<"aether-fuse-horizontal-matmul", "mlir::ModuleOp"> {
  let summary = "Fuse sibling aether.matmul ops sharing the same activation (e.g. QKV or Gate+Up) into one GEMM + slices";
  let dependentDialects = [
    "::aether::AetherDialect",
    "::aether::sh::AetherSHDialect"
  ];
}

def SpecializeShapes : Pass<"aether-specialize-shapes", "mlir::ModuleOp"> {
  let summary = "Specialize symbolic #aether_sh.sym dimensions to concrete static integers";
  let options = [
    Option<"bindings", "bindings", "std::string", "\"\"",
           "Comma-separated sym=val bindings, e.g. batch=1,seq_len=1">
  ];
  let dependentDialects = [
    "::aether::AetherDialect",
    "::aether::sh::AetherSHDialect"
  ];
}

def InlineCalls : Pass<"aether-inline-calls", "mlir::ModuleOp"> {
  let summary = "Inline aether.call subgraph invocations into their caller aether.graph";
  let dependentDialects = [
    "::aether::AetherDialect",
    "::aether::sh::AetherSHDialect"
  ];
}

def SimplifyWithConstraints : Pass<"aether-simplify-constraints", "mlir::ModuleOp"> {
  let summary = "Verify L0 aether.assume symbolic constraints and simplify divisible/bounded dim expressions";
  let dependentDialects = [
    "::aether::AetherDialect",
    "::aether::sh::AetherSHDialect"
  ];
}

def AutoMixedPrecision : Pass<"aether-auto-mixed-precision", "mlir::ModuleOp"> {
  let summary = "Convert f32 matmul/conv compute ops to target low-precision (bf16/f16) while preserving f32 norms/softmax";
  let options = [
    Option<"dtype", "dtype", "std::string", "\"bf16\"",
           "Target reduced compute dtype: bf16 or f16">
  ];
  let dependentDialects = [
    "::aether::AetherDialect",
    "::aether::sh::AetherSHDialect"
  ];
}

def ValidateDevices : Pass<"aether-validate-devices", "mlir::ModuleOp"> {
  let summary = "Verify device placement consistency across all aether ops";
}

#endif // AETHER_TRANSFORMS_PASSES_TD
