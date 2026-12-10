#ifndef AETHER_TRANSFORMS_PASSES_H
#define AETHER_TRANSFORMS_PASSES_H

#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"

namespace aether {

#define GEN_PASS_DECL
#include "aether/Transforms/Passes.h.inc"

/// 标准硬件无关前端流水线（保留外部权重名：Legalize -> ElimIdentity -> Canonicalize -> CSE -> ValidateDevices）。
void buildFrontendPipeline(mlir::OpPassManager &pm);

/// 商业图优化流水线（附加权重转置折叠与 QKV/Gate+Up 水平 GEMM 融合）。
void buildOptPipeline(mlir::OpPassManager &pm);

/// 注册全部 Aether 前端 Pass、--aether-frontend-pipeline 与 --aether-opt-pipeline。
void registerFrontendPasses();

} // namespace aether

#endif // AETHER_TRANSFORMS_PASSES_H
