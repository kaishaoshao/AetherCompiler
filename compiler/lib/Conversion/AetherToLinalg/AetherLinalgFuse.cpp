//===----------------------------------------------------------------------===//
// AetherLinalgFuse: Single-Use Elementwise Producer-Consumer Kernel Fusion
//
// 融合连续的 `linalg.generic` 逐元素算子链（例如 `silu(x) * up + residual`），
// 消除中间 `tensor.empty` 临时缓冲分配与访存往返，直接降低运行期 Arena 峰值内存！
//===----------------------------------------------------------------------===//

#include "aether/Conversion/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

namespace aether {
namespace conversion {
#define GEN_PASS_DEF_AETHERLINALGFUSE
#include "aether/Conversion/Passes.h.inc"
} // namespace conversion
} // namespace aether

using namespace mlir;

namespace {

struct AetherLinalgFusePass
    : public aether::conversion::impl::AetherLinalgFuseBase<AetherLinalgFusePass> {
  void runOnOperation() override {
    func::FuncOp funcOp = getOperation();
    MLIRContext *ctx = &getContext();
    RewritePatternSet patterns(ctx);

    // 仅融合单消费者 producer，避免把含 math.exp 等高开销节点重复复制到多个分支
    linalg::ControlFusionFn singleUseControl = [](OpOperand *fusedOperand) {
      Operation *producer = fusedOperand->get().getDefiningOp();
      return producer && producer->hasOneUse();
    };
    linalg::populateElementwiseOpsFusionPatterns(patterns, singleUseControl);
    linalg::populateEraseUnusedOperandsAndResultsPatterns(patterns);
    linalg::populateEraseUnnecessaryInputsPatterns(patterns);

    if (failed(applyPatternsAndFoldGreedily(funcOp, std::move(patterns))))
      signalPassFailure();
  }
};

} // namespace
