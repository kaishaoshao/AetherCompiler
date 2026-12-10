#ifndef AETHER_TRANSFORMS_PASSES_TD
#define AETHER_TRANSFORMS_PASSES_TD

include "mlir/Pass/PassBase.td"

def LegalizeRelaxedOps : Pass<"aether-legalize-relaxed", "mlir::ModuleOp"> {
  let summary = "Lower all aether_r relaxed ops into strict aether dialect ops";
  let description = [{
    Resolves implicit broadcasting, negative axes, -1 reshape dimensions,
    and rank-polymorphic matmul in `aether_r` into strictly typed `aether` ops.
    After this pass succeeds, zero `aether_r` operations remain in the module.
  }];
  let dependentDialects = [
    "::aether::AetherDialect",
    "::aether::sh::AetherSHDialect"
  ];
}

def EliminateIdentityOps : Pass<"aether-elim-identity", "mlir::ModuleOp"> {
  let summary = "Eliminate redundant identity broadcast/reshape/transpose/scale/cast ops and fuse consecutive transposes";
  let description = [{
    Hardware-agnostic graph cleanup pass that removes no-op broadcast_to,
    identity reshape/transpose/cast, scale(1.0), and composes back-to-back
    aether.transpose(aether.transpose(x, p1), p2) into a single transpose (or x).
  }];
  let dependentDialects = [
    "::aether::AetherDialect",
    "::aether::sh::AetherSHDialect"
  ];
}

def SpecializeShapes : Pass<"aether-specialize-shapes", "mlir::ModuleOp"> {
  let summary = "Specialize symbolic #aether_sh.sym dimensions to concrete static integers";
  let description = [{
    Substitutes named symbolic dimensions (e.g. `bindings="batch=1,seq_len=1"`)
    across all TensorType/BufferType/GraphOp signatures, folds #aether_sh.expr
    via ExprDimAttr::getCanonical, and removes bound symbols from sym_params.
  }];
  let options = [
    Option<"bindings", "bindings", "std::string", "\"\"",
           "Comma-separated sym=val bindings, e.g. batch=1,seq_len=1">
  ];
  let dependentDialects = [
    "::aether::AetherDialect",
    "::aether::sh::AetherSHDialect"
  ];
}

def ValidateDevices : Pass<"aether-validate-devices", "mlir::ModuleOp"> {
  let summary = "Verify device placement consistency across all aether ops";
  let description = [{
    Ensures that every non-transfer operation consumes and produces tensors
    on the same logical `DeviceRefAttr`. Cross-device edges must use explicit
    `aether.transfer`.
  }];
}

#endif // AETHER_TRANSFORMS_PASSES_TD
