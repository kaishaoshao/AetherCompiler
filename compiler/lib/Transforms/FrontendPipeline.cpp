#include "aether/Transforms/Passes.h"
#include "aether/Dialect/Aether/AetherDialect.h"

#include "mlir/Pass/PassRegistry.h"
#include "mlir/Transforms/Passes.h"

namespace aether {

#define GEN_PASS_REGISTRATION
#include "aether/Transforms/Passes.h.inc"

void buildFrontendPipeline(mlir::OpPassManager &pm) {
  pm.addPass(createLegalizeRelaxedOps());
  pm.addPass(createEliminateIdentityOps());
  pm.addNestedPass<GraphOp>(mlir::createCanonicalizerPass());
  pm.addNestedPass<GraphOp>(mlir::createCSEPass());
  pm.addPass(createValidateDevices());
}

void buildOptPipeline(mlir::OpPassManager &pm) {
  pm.addPass(createLegalizeRelaxedOps());
  pm.addPass(createFoldExternalWeightTranspose());
  pm.addPass(createFuseHorizontalMatmul());
  pm.addPass(createEliminateIdentityOps());
  pm.addNestedPass<GraphOp>(mlir::createCanonicalizerPass());
  pm.addNestedPass<GraphOp>(mlir::createCSEPass());
  pm.addPass(createValidateDevices());
}

void registerFrontendPasses() {
  registerAetherTransformsPasses();
  mlir::PassPipelineRegistration<>(
      "aether-frontend-pipeline",
      "Run the standard hardware-agnostic Aether frontend compilation pipeline",
      buildFrontendPipeline);
  mlir::PassPipelineRegistration<>(
      "aether-opt-pipeline",
      "Run the aggressive hardware-agnostic Aether graph optimization pipeline (weight fold + horizontal GEMM fusion)",
      buildOptPipeline);
}

} // namespace aether
