//===----------------------------------------------------------------------===//
// AetherLinalgTile: L1 Cache / NPU SRAM Tiling Pass on Standard Linalg IR
//
// 使用 MLIR-19 原生 `scf::tileUsingSCF` + `TilingInterface` 将 `linalg.matmul`
// 与 `linalg.batch_matmul` 切分为 `(M_tile, N_tile, K_tile)` 三层 `scf.for` 循环，
// 自动生成边界安全 `affine.min` + `tensor.extract_slice` / `tensor.insert_slice`。
//===----------------------------------------------------------------------===//

#include "aether/Conversion/Passes.h"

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
        // linalg.batch_matmul has 4 loops: (B, M, N, K) -> tile (1, tm, tn, tk)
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
  }
};

} // namespace
