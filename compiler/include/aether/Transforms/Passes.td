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

def ValidateDevices : Pass<"aether-validate-devices", "mlir::ModuleOp"> {
  let summary = "Verify device placement consistency across all aether ops";
  let description = [{
    Ensures that every non-transfer operation consumes and produces tensors
    on the same logical `DeviceRefAttr`. Cross-device edges must use explicit
    `aether.transfer`.
  }];
}

#endif // AETHER_TRANSFORMS_PASSES_TD
