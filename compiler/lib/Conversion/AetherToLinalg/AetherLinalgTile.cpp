//===----------------------------------------------------------------------===//
// AetherLinalgTile: Target-Driven L1 Cache / NPU SRAM Tiling Pass
//
// 支持两种驱动模式：
//   1. 目标画像驱动：`--aether-linalg-tile="target=generic-npu-sram256k"`
//      通过 `TargetProfile::deriveMatmulTileSizes()` 解析式推导分块粒度；
//   2. 显式参数覆盖：`--aether-linalg-tile="tile-sizes=16,16,16"`。
//===----------------------------------------------------------------------===//

#include "aether/Conversion/Passes.h"
#include "aether/Conversion/TargetSpec.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Transforms/TileUsingInterface.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/TilingInterface.h"

namespace aether {
namespace conversion {
#define GEN_PASS_DEF_AETHERLINALGTILE
#include "aether/Conversion/Passes.h.inc"
} // namespace conversion
} // namespace aether

using namespace mlir;

namespace {

struct AetherLinalgTilePass
    : public aether::conversion::impl::AetherLinalgTileBase<AetherLinalgTilePass> {
  using Base::Base;

  void runOnOperation() override {
    func::FuncOp funcOp = getOperation();
    MLIRContext *ctx = &getContext();
    IRRewriter rewriter(ctx);

    int64_t tm = 16, tn = 16, tk = 16;
    std::string resolvedTarget = target;

    if (!target.empty()) {
      auto prof = aether::conversion::TargetProfile::fromName(target);
      if (!prof) {
        funcOp.emitError() << "Unknown TargetProfile '" << target
                           << "' in --aether-linalg-tile (supported: rv64gc, rv64gcv-v256, "
                              "generic-npu-sram256k, generic-npu-sram2m)";
        signalPassFailure();
        return;
      }
      auto derived = prof->deriveMatmulTileSizes(/*elemBytes=*/4);
      tm = derived[0];
      tn = derived[1];
      tk = derived[2];
      resolvedTarget = prof->targetId;
    }
    if (tileSizes.size() >= 1) tm = tileSizes[0];
    if (tileSizes.size() >= 2) tn = tileSizes[1];
    if (tileSizes.size() >= 3) tk = tileSizes[2];

    SmallVector<TilingInterface> targets;
    funcOp.walk([&](Operation *op) {
      if (isa<linalg::MatmulOp, linalg::BatchMatmulOp>(op))
        targets.push_back(cast<TilingInterface>(op));
    });

    for (TilingInterface tileOp : targets) {
      SmallVector<OpFoldResult> sizes;
      if (isa<linalg::MatmulOp>(tileOp.getOperation())) {
        sizes = {rewriter.getIndexAttr(tm), rewriter.getIndexAttr(tn),
                 rewriter.getIndexAttr(tk)};
      } else {
        sizes = {rewriter.getIndexAttr(1), rewriter.getIndexAttr(tm),
                 rewriter.getIndexAttr(tn), rewriter.getIndexAttr(tk)};
      }

      scf::SCFTilingOptions opts;
      opts.setTileSizes(sizes);

      rewriter.setInsertionPoint(tileOp);
      FailureOr<scf::SCFTilingResult> tiled =
          scf::tileUsingSCF(rewriter, tileOp, opts);
      if (failed(tiled)) {
        tileOp.emitError("AetherLinalgTile failed to tile linalg matmul op");
        signalPassFailure();
        return;
      }
      rewriter.replaceOp(tileOp, tiled->replacements);
    }

    // 记录调度元数据，供后端 Runtime 或 Co-Design 报告读取
    funcOp->setAttr("aether.tile_sizes", rewriter.getDenseI64ArrayAttr({tm, tn, tk}));
    if (!resolvedTarget.empty())
      funcOp->setAttr("aether.target_profile", rewriter.getStringAttr(resolvedTarget));
  }
};

} // namespace
