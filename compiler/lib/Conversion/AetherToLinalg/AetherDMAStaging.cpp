//===----------------------------------------------------------------------===//
// AetherDMAStaging: Hardware-Agnostic On-Chip Tile DMA Staging & Ping-Pong
// Double-Buffer Roofline / Hiding Analysis Pass
//
// 核心价值：
//   - 在 `--aether-linalg-tile` + Bufferization 后，识别位于 `scf.for` 内部的
//     tiled `linalg.matmul` / `linalg.batch_matmul`；
//   - 当 `materialize-copies=true` 时，为片外 strided `memref.subview` 自动插入
//     连续局部片上暂存缓冲（`memref.alloc` + `memref.copy` -> 局部计算 -> `memref.dealloc`），
//     在 CPU 上起到显式 L1 打包效果，在未来 NPU 上直接 1:1 映射为 `dma_load_2d` / `dma_wait`；
//   - 基于 `TargetProfile` 自动计算总 DMA 搬运字节数、总计算 FLOPs、算术强度、
//     Ping-Pong 双缓冲 DMA 掩盖率（%）与瓶颈判定（`compute_bound` vs `dma_bound`）。
//===----------------------------------------------------------------------===//

#include "aether/Conversion/Passes.h"
#include "aether/Conversion/TargetSpec.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/PatternMatch.h"

#include <algorithm>
#include <cmath>

namespace aether {
namespace conversion {
#define GEN_PASS_DEF_AETHERDMASTAGING
#include "aether/Conversion/Passes.h.inc"
} // namespace conversion
} // namespace aether

using namespace mlir;

namespace {

static int64_t estimateEnclosingTripCount(Operation *op) {
  int64_t trips = 1;
  Operation *cur = op->getParentOp();
  while (cur && !isa<func::FuncOp>(cur)) {
    if (auto forOp = dyn_cast<scf::ForOp>(cur)) {
      auto lb = forOp.getLowerBound().getDefiningOp<arith::ConstantIndexOp>();
      auto ub = forOp.getUpperBound().getDefiningOp<arith::ConstantIndexOp>();
      auto st = forOp.getStep().getDefiningOp<arith::ConstantIndexOp>();
      if (lb && ub && st && st.value() > 0 && ub.value() > lb.value()) {
        int64_t cnt = (ub.value() - lb.value() + st.value() - 1) / st.value();
        trips *= std::max<int64_t>(1, cnt);
      }
    }
    cur = cur->getParentOp();
  }
  return trips;
}

struct AetherDMAStagingPass
    : public aether::conversion::impl::AetherDMAStagingBase<AetherDMAStagingPass> {
  using Base::Base;

  void runOnOperation() override {
    func::FuncOp funcOp = getOperation();
    if (funcOp.isExternal() || funcOp.getBody().empty())
      return;

    aether::conversion::TargetProfile prof =
        *aether::conversion::TargetProfile::fromName("generic-npu-sram256k");
    if (!target.empty() || !targetJson.empty()) {
      std::string err;
      auto resolved = aether::conversion::TargetProfile::resolve(target, targetJson, &err);
      if (!resolved) {
        funcOp.emitError() << err;
        signalPassFailure();
        return;
      }
      prof = *resolved;
    }

    IRRewriter rewriter(funcOp.getContext());
    SmallVector<linalg::LinalgOp> matmuls;
    funcOp.walk([&](linalg::LinalgOp op) {
      if (isa<linalg::MatmulOp>(op.getOperation())) {
        if (isa<MemRefType>(op.getDpsInputs()[0].getType()))
          matmuls.push_back(op);
        return;
      }
      if (auto gen = dyn_cast<linalg::GenericOp>(op.getOperation())) {
        if (gen.getNumDpsInputs() == 2 && gen.getNumDpsInits() == 1 &&
            gen.getNumLoops() == 3 && gen.getNumReductionLoops() == 1 &&
            gen.getNumParallelLoops() == 2 &&
            isa<MemRefType>(gen.getDpsInputs()[0].getType())) {
          auto aT = dyn_cast<MemRefType>(gen.getDpsInputs()[0].getType());
          auto bT = dyn_cast<MemRefType>(gen.getDpsInputs()[1].getType());
          auto cT = dyn_cast<MemRefType>(gen.getDpsInits()[0].getType());
          if (aT && bT && cT && aT.getRank() == 2 && bT.getRank() == 2 && cT.getRank() == 2)
            matmuls.push_back(op);
        }
      }
    });

    int64_t stagedCount = 0;
    int64_t totalDmaBytes = 0;
    int64_t totalFlops = 0;

    for (linalg::LinalgOp mm : matmuls) {
      Value aVal = mm.getDpsInputs()[0];
      Value bVal = mm.getDpsInputs()[1];
      Value cVal = mm.getDpsInits()[0];
      auto aTy = dyn_cast<MemRefType>(aVal.getType());
      auto bTy = dyn_cast<MemRefType>(bVal.getType());
      auto cTy = dyn_cast<MemRefType>(cVal.getType());
      if (!aTy || !bTy || !cTy) continue;

      int64_t m = aTy.isDynamicDim(0) ? prof.compute.macM : aTy.getDimSize(0);
      int64_t k = aTy.isDynamicDim(1) ? prof.compute.macK : aTy.getDimSize(1);
      int64_t n = bTy.isDynamicDim(1) ? prof.compute.macN : bTy.getDimSize(1);
      int64_t eb = std::max<int64_t>(1, (aTy.getElementType().getIntOrFloatBitWidth() + 7) / 8);
      int64_t trips = estimateEnclosingTripCount(mm);

      int64_t tileDmaBytes = (m * k + k * n) * eb;
      int64_t tileFlops = 2 * m * n * k;
      totalDmaBytes += tileDmaBytes * trips;
      totalFlops += tileFlops * trips;
      stagedCount++;

      // 当 materializeCopies 开启且输入是 strided 静态 tile subview 时，显式物化连续片上暂存拷贝
      if (materializeCopies && aTy.hasStaticShape() && bTy.hasStaticShape() &&
          (!aTy.getLayout().isIdentity() || !bTy.getLayout().isIdentity())) {
        Location loc = mm.getLoc();
        rewriter.setInsertionPoint(mm);
        auto localATy = MemRefType::get(aTy.getShape(), aTy.getElementType());
        auto localBTy = MemRefType::get(bTy.getShape(), bTy.getElementType());
        Value localA = rewriter.create<memref::AllocOp>(loc, localATy);
        Value localB = rewriter.create<memref::AllocOp>(loc, localBTy);
        rewriter.create<memref::CopyOp>(loc, aVal, localA);
        rewriter.create<memref::CopyOp>(loc, bVal, localB);
        mm.getDpsInputOperand(0)->set(localA);
        mm.getDpsInputOperand(1)->set(localB);
        rewriter.setInsertionPointAfter(mm);
        rewriter.create<memref::DeallocOp>(loc, localB);
        rewriter.create<memref::DeallocOp>(loc, localA);
      }
    }

    // 基于 TargetProfile 计算 Ping-Pong 双缓冲 DMA 掩盖率与计算/访存瓶颈判定
    // 假设 1.0 GHz 基准周期：bytes_per_cycle = readBandwidthGBs，flops_per_cycle = 2 * macM * macN * macK * count
    double bwBytesPerCycle = std::max(8.0, prof.mainMem.readBandwidthGBs);
    double peakFlopsPerCycle =
        std::max(16.0, 2.0 * static_cast<double>(prof.compute.macM * prof.compute.macN *
                                                 std::max<int64_t>(1, prof.compute.count)));
    double dmaCycles = static_cast<double>(totalDmaBytes) / bwBytesPerCycle;
    double computeCycles = static_cast<double>(totalFlops) / peakFlopsPerCycle;
    int64_t hidingPct = 0;
    if (dmaCycles > 0.0) {
      double ratio = prof.compute.supportsAsyncDMA
                         ? std::min(1.0, computeCycles / dmaCycles)
                         : 0.0;
      hidingPct = static_cast<int64_t>(std::llround(ratio * 100.0));
    }
    StringRef bottleneck = (computeCycles >= dmaCycles) ? "compute_bound" : "dma_bound";

    funcOp->setAttr("aether.dma_staged_ops", rewriter.getI64IntegerAttr(stagedCount));
    funcOp->setAttr("aether.dma_total_bytes", rewriter.getI64IntegerAttr(totalDmaBytes));
    funcOp->setAttr("aether.dma_compute_flops", rewriter.getI64IntegerAttr(totalFlops));
    funcOp->setAttr("aether.dma_pingpong_hiding_pct", rewriter.getI64IntegerAttr(hidingPct));
    funcOp->setAttr("aether.dma_bottleneck", rewriter.getStringAttr(bottleneck));
    funcOp->setAttr("aether.target_profile", rewriter.getStringAttr(prof.targetId));
  }
};

} // namespace
