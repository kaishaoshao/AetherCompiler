#ifndef AETHER_TRANSFORMS_PASSES_H
#define AETHER_TRANSFORMS_PASSES_H

#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"

namespace aether {

#define GEN_PASS_DECL
#include "aether/Transforms/Passes.h.inc"

/// 构建硬件无关的标准前端优化流水线（Legalize -> Canonicalize -> CSE -> ValidateDevices）。
void buildFrontendPipeline(mlir::OpPassManager &pm);

/// 注册全部 Aether 前端 Pass 与 `--aether-frontend-pipeline`。
void registerFrontendPasses();

} // namespace aether

#endif // AETHER_TRANSFORMS_PASSES_H
