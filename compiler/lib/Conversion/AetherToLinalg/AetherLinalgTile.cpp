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

/// 将 L1 分块后的 `linalg.matmul` (默认 (M, N, K) 循环导致 B[k, j] 跨步访存)
/// 重写为 (M, K, N) 广播 FMA `linalg.generic`：
///   for m: for k: a = A[m, k]; for n: C[m, n] += a * B[k, n]
/// 零额外 subview 开销，内层 n 维对 B 与 C 均保持步长 1 连续访存，直接触发 LLVM-19 RVV `vfmacc.vf`！
static void rewriteMatmulToMKNBroadcastFMA(IRRewriter &rewriter, linalg::MatmulOp mm) {
  Location loc = mm.getLoc();
  Value a = mm.getInputs()[0];
  Value b = mm.getInputs()[1];
  Value c = mm.getOutputs()[0];
  auto outTy = cast<RankedTensorType>(c.getType());

  MLIRContext *ctx = rewriter.getContext();
  AffineExpr dm = rewriter.getAffineDimExpr(0);
  AffineExpr dk = rewriter.getAffineDimExpr(1);
  AffineExpr dn = rewriter.getAffineDimExpr(2);
  auto mapA = AffineMap::get(3, 0, {dm, dk}, ctx);
  auto mapB = AffineMap::get(3, 0, {dk, dn}, ctx);
  auto mapC = AffineMap::get(3, 0, {dm, dn}, ctx);
  SmallVector<utils::IteratorType> iters = {
      utils::IteratorType::parallel,
      utils::IteratorType::reduction,
      utils::IteratorType::parallel,
  };

  rewriter.setInsertionPoint(mm);
  auto gen = rewriter.create<linalg::GenericOp>(
      loc, outTy, ValueRange{a, b}, ValueRange{c},
      ArrayRef<AffineMap>{mapA, mapB, mapC}, iters,
      [&](OpBuilder &nb, Location nloc, ValueRange args) {
        Value prod = nb.create<arith::MulFOp>(nloc, args[0], args[1]);
        Value sum = nb.create<arith::AddFOp>(nloc, args[2], prod);
        nb.create<linalg::YieldOp>(nloc, sum);
      });
  rewriter.replaceOp(mm, gen.getResults());
}

struct AetherLinalgTilePass
    : public aether::conversion::impl::AetherLinalgTileBase<AetherLinalgTilePass> {
  using Base::Base;

  void runOnOperation() override {
    func::FuncOp funcOp = getOperation();
    MLIRContext *ctx = &getContext();
    IRRewriter rewriter(ctx);

    int64_t tm = 16, tn = 16, tk = 16;
    std::string resolvedTarget = target;

    if (!target.empty() || !targetJson.empty()) {
      std::string err;
      auto prof = aether::conversion::TargetProfile::resolve(target, targetJson, &err);
      if (!prof) {
        funcOp.emitError() << err;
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
      bool isBatch = isa<linalg::BatchMatmulOp>(tileOp.getOperation());
      SmallVector<OpFoldResult> sizes;
      if (!isBatch) {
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

      if (enableMicrokernel && !isBatch && !tiled->tiledOps.empty()) {
        if (auto innerMM = dyn_cast<linalg::MatmulOp>(tiled->tiledOps.front()))
          rewriteMatmulToMKNBroadcastFMA(rewriter, innerMM);
      }
    }

    funcOp->setAttr("aether.tile_sizes", rewriter.getDenseI64ArrayAttr({tm, tn, tk}));
    if (enableMicrokernel)
      funcOp->setAttr("aether.microkernel_order", rewriter.getStringAttr("mkn_broadcast_fma"));
    if (!resolvedTarget.empty())
      funcOp->setAttr("aether.target_profile", rewriter.getStringAttr(resolvedTarget));
  }
};

} // namespace
