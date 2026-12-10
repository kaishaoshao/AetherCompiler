#include "aether/Transforms/Passes.h"
#include "aether/Dialect/Aether/AetherDialect.h"

#include "mlir/Pass/PassRegistry.h"
#include "mlir/Transforms/Passes.h"

namespace aether {

#define GEN_PASS_REGISTRATION
#include "aether/Transforms/Passes.h.inc"

void buildFrontendPipeline(mlir::OpPassManager &pm) {
  // Step 1: 消除全部宽松层 aether_r 算子 -> 严格 aether
  pm.addPass(createLegalizeRelaxedOps());
  // Step 2: 硬件无关恒等消除与连续转置融合
  pm.addPass(createEliminateIdentityOps());
  // Step 3: 在每个 aether.graph 内部执行规范化与纯算子 CSE
  pm.addNestedPass<GraphOp>(mlir::createCanonicalizerPass());
  pm.addNestedPass<GraphOp>(mlir::createCSEPass());
  // Step 4: 跨设备合法性门禁
  pm.addPass(createValidateDevices());
}

void registerFrontendPasses() {
  registerAetherTransformsPasses();
  mlir::PassPipelineRegistration<>(
      "aether-frontend-pipeline",
      "Run the full hardware-agnostic Aether frontend compilation pipeline",
      buildFrontendPipeline);
}

} // namespace aether
