//===----------------------------------------------------------------------===//
// AetherStaticMemoryPlan: Hardware-Agnostic Static Memory Planner
//   - Single-tier flat workspace (`%workspace: memref<W x i8>`)
//   - Dual-tier SRAM/DDR automatic spill (`enable-tier-spill=true`)
//   - Modularized into 4 clean phases:
//       1. Symbolic Upper-Bound Resolution
//       2. Buffer Discovery & Live-Interval Analysis
//       3. Single/Dual-Tier Interval Graph Coloring
//       4. Workspace View Rewriting & Metadata Annotation
//===----------------------------------------------------------------------===//

#include "aether/Midend/Passes.h"
#include "aether/Midend/TargetSpec.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/PatternMatch.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"

#include <algorithm>
#include <numeric>

namespace aether {
namespace midend {
#define GEN_PASS_DEF_AETHERSTATICMEMORYPLAN
#include "aether/Midend/Passes.h.inc"
} // namespace midend
} // namespace aether

using namespace mlir;

namespace {

struct PlannedBuffer {
  memref::AllocOp allocOp;
  SmallVector<memref::DeallocOp> deallocOps;
  int64_t birth = 0;
  int64_t death = 0;
  int64_t rawBytes = 0;
  int64_t alignedBytes = 0;
  int64_t offset = 0;
  bool spilledToDDR = false;
  bool isSymbolicBounded = false;
};

struct SymBoundContext {
  llvm::StringMap<int64_t> symBounds;
  llvm::DenseMap<std::pair<unsigned, unsigned>, std::string> argSymMap;

  static SymBoundContext parse(func::FuncOp funcOp, StringRef cliBounds) {
    SymBoundContext ctx;
    if (auto dict = funcOp->getAttrOfType<DictionaryAttr>("aether.sym_upper_bounds")) {
      for (auto na : dict)
        if (auto ia = dyn_cast<IntegerAttr>(na.getValue()))
          ctx.symBounds[na.getName().strref()] = ia.getInt();
    }
    if (!cliBounds.empty()) {
      llvm::SmallVector<llvm::StringRef> parts;
      cliBounds.split(parts, ',', -1, false);
      for (llvm::StringRef kv : parts) {
        auto [k, v] = kv.trim().split('=');
        int64_t parsed = 0;
        if (!k.empty() && !v.getAsInteger(10, parsed) && parsed > 0)
          ctx.symBounds[k.trim()] = parsed;
      }
    }
    if (auto arr = funcOp->getAttrOfType<ArrayAttr>("aether.arg_sym_dims")) {
      for (Attribute a : arr) {
        if (auto sa = dyn_cast<StringAttr>(a)) {
          auto [lhs, sym] = sa.getValue().split('=');
          auto [aStr, axStr] = lhs.split(':');
          unsigned aIdx = 0, axIdx = 0;
          if (!aStr.getAsInteger(10, aIdx) && !axStr.getAsInteger(10, axIdx))
            ctx.argSymMap[{aIdx, axIdx}] = sym.str();
        }
      }
    }
    return ctx;
  }

  std::optional<int64_t> resolveMemrefDimBound(Value src, unsigned ax, int depth) const {
    if (auto mt = dyn_cast<MemRefType>(src.getType())) {
      if (ax < mt.getRank() && !mt.isDynamicDim(ax))
        return mt.getDimSize(ax);
    }
    if (auto ba = dyn_cast<BlockArgument>(src)) {
      auto it = argSymMap.find({ba.getArgNumber(), ax});
      if (it != argSymMap.end()) {
        auto bit = symBounds.find(it->second);
        if (bit != symBounds.end()) return bit->second;
      }
    }
    if (auto alloc = src.getDefiningOp<memref::AllocOp>()) {
      auto mt = alloc.getType();
      unsigned dynPos = 0;
      for (unsigned d = 0; d < ax; ++d)
        if (mt.isDynamicDim(d)) dynPos++;
      if (dynPos < alloc.getDynamicSizes().size())
        return resolveUpperBound(alloc.getDynamicSizes()[dynPos], depth + 1);
    }
    if (auto view = src.getDefiningOp<memref::ViewOp>()) {
      auto mt = view.getType();
      unsigned dynPos = 0;
      for (unsigned d = 0; d < ax; ++d)
        if (mt.isDynamicDim(d)) dynPos++;
      if (dynPos < view.getSizes().size())
        return resolveUpperBound(view.getSizes()[dynPos], depth + 1);
    }
    if (auto subOp = src.getDefiningOp<memref::SubViewOp>()) {
      auto mixed = subOp.getMixedSizes();
      if (ax < mixed.size()) {
        if (auto attr = dyn_cast<Attribute>(mixed[ax]))
          return cast<IntegerAttr>(attr).getInt();
        if (auto sv = dyn_cast<Value>(mixed[ax]))
          return resolveUpperBound(sv, depth + 1);
      }
    }
    if (auto forOp = src.getDefiningOp<scf::ForOp>()) {
      unsigned resIdx = cast<OpResult>(src).getResultNumber();
      if (resIdx < forOp.getInitArgs().size())
        return resolveMemrefDimBound(forOp.getInitArgs()[resIdx], ax, depth + 1);
    }
    return std::nullopt;
  }

  std::optional<int64_t> resolveUpperBound(Value v, int depth) const {
    if (depth > 8) return std::nullopt;
    if (auto cst = v.getDefiningOp<arith::ConstantIndexOp>())
      return cst.value();
    if (auto dimOp = v.getDefiningOp<memref::DimOp>()) {
      auto idxOpt = dimOp.getConstantIndex();
      if (!idxOpt) return std::nullopt;
      return resolveMemrefDimBound(dimOp.getSource(), static_cast<unsigned>(*idxOpt), depth);
    }
    if (auto addOp = v.getDefiningOp<arith::AddIOp>()) {
      auto a = resolveUpperBound(addOp.getLhs(), depth + 1);
      auto b = resolveUpperBound(addOp.getRhs(), depth + 1);
      if (a && b) return *a + *b;
    }
    if (auto mulOp = v.getDefiningOp<arith::MulIOp>()) {
      auto a = resolveUpperBound(mulOp.getLhs(), depth + 1);
      auto b = resolveUpperBound(mulOp.getRhs(), depth + 1);
      if (a && b) return *a * *b;
    }
    return std::nullopt;
  }
};

static int64_t alignUp(int64_t val, int64_t align) {
  if (align <= 1) return val;
  return ((val + align - 1) / align) * align;
}

static int64_t computeStaticByteSize(MemRefType ty) {
  int64_t numel = 1;
  for (int64_t d : ty.getShape()) numel *= d;
  int64_t elemBytes = (ty.getElementType().getIntOrFloatBitWidth() + 7) / 8;
  return std::max<int64_t>(1, numel * std::max<int64_t>(1, elemBytes));
}

static std::optional<int64_t> computeAllocRawBytes(memref::AllocOp allocOp,
                                                   const SymBoundContext &symCtx,
                                                   bool &isSymBounded) {
  MemRefType ty = allocOp.getType();
  if (ty.hasStaticShape()) {
    isSymBounded = false;
    return computeStaticByteSize(ty);
  }
  int64_t maxNumel = 1;
  unsigned dynIdx = 0;
  for (int64_t d : ty.getShape()) {
    if (ShapedType::isDynamic(d)) {
      if (dynIdx >= allocOp.getDynamicSizes().size()) return std::nullopt;
      auto ub = symCtx.resolveUpperBound(allocOp.getDynamicSizes()[dynIdx++], 0);
      if (!ub || *ub <= 0) return std::nullopt;
      maxNumel *= *ub;
    } else {
      maxNumel *= d;
    }
  }
  int64_t eb = (ty.getElementType().getIntOrFloatBitWidth() + 7) / 8;
  isSymBounded = true;
  return std::max<int64_t>(1, maxNumel * std::max<int64_t>(1, eb));
}

static bool analyzeBufferLiveness(
    memref::AllocOp allocOp, Block &entry,
    const std::function<int64_t(Operation *)> &getTopLevelIdx,
    int64_t &birth, int64_t &death,
    SmallVector<memref::DeallocOp> &topDeallocs) {
  bool isNested = (allocOp->getBlock() != &entry);
  Block *allocBlk = allocOp->getBlock();
  birth = getTopLevelIdx(allocOp);
  death = birth;
  SmallVector<Value> worklist{allocOp.getResult()};
  llvm::SmallPtrSet<Value, 16> visited{allocOp.getResult()};

  while (!worklist.empty()) {
    Value v = worklist.pop_back_val();
    for (Operation *user : v.getUsers()) {
      if (isa<func::ReturnOp>(user)) return false;
      if (isNested && (isa<scf::YieldOp, scf::ConditionOp>(user) ||
                       !allocBlk->getParent()->isAncestor(user->getParentRegion())))
        return false;
      death = std::max(death, getTopLevelIdx(user));
      if (auto dealloc = dyn_cast<memref::DeallocOp>(user)) {
        if (dealloc.getMemref() == allocOp.getResult() && dealloc->getBlock() == allocBlk)
          topDeallocs.push_back(dealloc);
        else if (dealloc.getMemref() == allocOp.getResult())
          return false;
        continue;
      }
      if (isa<memref::SubViewOp, memref::CastOp, memref::ReinterpretCastOp,
              memref::CollapseShapeOp, memref::ExpandShapeOp,
              memref::ReshapeOp, memref::ViewOp,
              scf::ForOp, scf::IfOp, scf::WhileOp>(user)) {
        for (Value res : user->getResults())
          if (isa<MemRefType>(res.getType()) && visited.insert(res).second)
            worklist.push_back(res);
      }
    }
  }
  return true;
}

static int64_t findGreedyOffset(const SmallVector<PlannedBuffer> &buffers,
                                const SmallVector<size_t> &placed,
                                const PlannedBuffer &cur, int64_t align) {
  SmallVector<std::pair<int64_t, int64_t>> busy;
  for (size_t j : placed) {
    const auto &other = buffers[j];
    if (!(other.death < cur.birth || cur.death < other.birth))
      busy.push_back({other.offset, other.offset + other.alignedBytes});
  }
  std::sort(busy.begin(), busy.end());
  int64_t candidate = 0;
  for (auto [s, e] : busy) {
    if (candidate + cur.alignedBytes <= s) break;
    candidate = std::max(candidate, alignUp(e, align));
  }
  return candidate;
}

struct TierPlanTotals {
  int64_t sramBytes = 0;
  int64_t ddrBytes = 0;
  int64_t spilledCount = 0;
};

static TierPlanTotals assignBufferOffsets(SmallVector<PlannedBuffer> &buffers,
                                          StringRef strategy, int64_t align,
                                          int64_t sramCap, bool enableTierSpill) {
  TierPlanTotals tot;
  if (strategy == "bump") {
    for (auto &b : buffers) {
      b.offset = tot.sramBytes;
      tot.sramBytes += b.alignedBytes;
    }
    return tot;
  }
  SmallVector<size_t> order(buffers.size());
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
    if (buffers[a].alignedBytes != buffers[b].alignedBytes)
      return buffers[a].alignedBytes > buffers[b].alignedBytes;
    return buffers[a].birth < buffers[b].birth;
  });
  SmallVector<size_t> placed;
  for (size_t i : order) {
    buffers[i].offset = findGreedyOffset(buffers, placed, buffers[i], align);
    tot.sramBytes = std::max(tot.sramBytes, buffers[i].offset + buffers[i].alignedBytes);
    placed.push_back(i);
  }
  if (!enableTierSpill || sramCap <= 0 || tot.sramBytes <= sramCap)
    return tot;

  // Dual-tier SRAM/DDR spill: short-lived hot buffers stay in SRAM, overflow spills to DDR.
  tot = {};
  SmallVector<size_t> hotOrder(buffers.size());
  std::iota(hotOrder.begin(), hotOrder.end(), 0);
  std::stable_sort(hotOrder.begin(), hotOrder.end(), [&](size_t a, size_t b) {
    int64_t la = buffers[a].death - buffers[a].birth;
    int64_t lb = buffers[b].death - buffers[b].birth;
    if (la != lb) return la < lb;
    return buffers[a].alignedBytes < buffers[b].alignedBytes;
  });
  SmallVector<size_t> placedSram, placedDdr;
  for (size_t i : hotOrder) {
    auto &cur = buffers[i];
    int64_t candSram = findGreedyOffset(buffers, placedSram, cur, align);
    if (candSram + cur.alignedBytes <= sramCap) {
      cur.spilledToDDR = false;
      cur.offset = candSram;
      tot.sramBytes = std::max(tot.sramBytes, candSram + cur.alignedBytes);
      placedSram.push_back(i);
    } else {
      cur.spilledToDDR = true;
      cur.offset = findGreedyOffset(buffers, placedDdr, cur, align);
      tot.ddrBytes = std::max(tot.ddrBytes, cur.offset + cur.alignedBytes);
      placedDdr.push_back(i);
      tot.spilledCount++;
    }
  }
  return tot;
}

static void rewriteAllocsAndAnnotate(func::FuncOp funcOp, Block &entry,
                                     IRRewriter &rewriter,
                                     SmallVector<PlannedBuffer> &buffers,
                                     const TierPlanTotals &tot,
                                     int64_t totalUnplannedBytes, int64_t align,
                                     int64_t sramCap, int64_t symBoundedCount,
                                     StringRef resolvedTarget) {
  auto origFnTy = funcOp.getFunctionType();
  SmallVector<Type> newInputs(origFnTy.getInputs().begin(), origFnTy.getInputs().end());
  BlockArgument sramWsArg = nullptr, ddrWsArg = nullptr;
  int64_t sramArgIdx = -1, ddrArgIdx = -1;

  if (tot.sramBytes > 0) {
    auto wsTy = MemRefType::get({tot.sramBytes}, rewriter.getI8Type());
    sramArgIdx = static_cast<int64_t>(newInputs.size());
    newInputs.push_back(wsTy);
    sramWsArg = entry.addArgument(wsTy, funcOp.getLoc());
  }
  if (tot.ddrBytes > 0) {
    auto ddrTy = MemRefType::get({tot.ddrBytes}, rewriter.getI8Type());
    ddrArgIdx = static_cast<int64_t>(newInputs.size());
    newInputs.push_back(ddrTy);
    ddrWsArg = entry.addArgument(ddrTy, funcOp.getLoc());
  }
  funcOp.setType(rewriter.getFunctionType(newInputs, origFnTy.getResults()));

  SmallVector<Attribute> planAttrs;
  for (auto &pb : buffers) {
    Location loc = pb.allocOp.getLoc();
    rewriter.setInsertionPoint(pb.allocOp);
    Value shift = rewriter.create<arith::ConstantIndexOp>(loc, pb.offset);
    Value baseWs = pb.spilledToDDR ? Value(ddrWsArg) : Value(sramWsArg);
    Value view = rewriter.create<memref::ViewOp>(
        loc, pb.allocOp.getType(), baseWs, shift, pb.allocOp.getDynamicSizes());
    rewriter.replaceOp(pb.allocOp, view);
    for (auto dealloc : pb.deallocOps) rewriter.eraseOp(dealloc);

    NamedAttrList entryDict;
    entryDict.set("offset", rewriter.getI64IntegerAttr(pb.offset));
    entryDict.set("size", rewriter.getI64IntegerAttr(pb.alignedBytes));
    entryDict.set("birth", rewriter.getI64IntegerAttr(pb.birth));
    entryDict.set("death", rewriter.getI64IntegerAttr(pb.death));
    entryDict.set("tier", rewriter.getStringAttr(pb.spilledToDDR ? "ddr" : "sram"));
    planAttrs.push_back(rewriter.getDictionaryAttr(entryDict));
  }

  funcOp->setAttr("aether.workspace_bytes", rewriter.getI64IntegerAttr(tot.sramBytes + tot.ddrBytes));
  funcOp->setAttr("aether.sram_workspace_bytes", rewriter.getI64IntegerAttr(tot.sramBytes));
  funcOp->setAttr("aether.ddr_workspace_bytes", rewriter.getI64IntegerAttr(tot.ddrBytes));
  funcOp->setAttr("aether.spilled_buffer_count", rewriter.getI64IntegerAttr(tot.spilledCount));
  funcOp->setAttr("aether.workspace_unplanned_bytes", rewriter.getI64IntegerAttr(totalUnplannedBytes));
  funcOp->setAttr("aether.workspace_alignment", rewriter.getI64IntegerAttr(align));
  funcOp->setAttr("aether.workspace_num_buffers", rewriter.getI64IntegerAttr(static_cast<int64_t>(buffers.size())));
  if (symBoundedCount > 0)
    funcOp->setAttr("aether.workspace_symbolic_buffers", rewriter.getI64IntegerAttr(symBoundedCount));
  if (sramArgIdx >= 0)
    funcOp->setAttr("aether.workspace_arg_index", rewriter.getI64IntegerAttr(sramArgIdx));
  if (ddrArgIdx >= 0)
    funcOp->setAttr("aether.ddr_workspace_arg_index", rewriter.getI64IntegerAttr(ddrArgIdx));
  funcOp->setAttr("aether.workspace_plan", rewriter.getArrayAttr(planAttrs));
  if (sramCap > 0) {
    funcOp->setAttr("aether.sram_capacity_bytes", rewriter.getI64IntegerAttr(sramCap));
    funcOp->setAttr("aether.workspace_fits_sram", rewriter.getBoolAttr(tot.sramBytes <= sramCap));
  }
  if (!resolvedTarget.empty())
    funcOp->setAttr("aether.target_profile", rewriter.getStringAttr(resolvedTarget));
}

struct AetherStaticMemoryPlanPass
    : public aether::midend::impl::AetherStaticMemoryPlanBase<AetherStaticMemoryPlanPass> {
  using Base::Base;

  void runOnOperation() override {
    func::FuncOp funcOp = getOperation();
    if (funcOp.isExternal() || funcOp.getBody().empty()) return;

    IRRewriter rewriter(&getContext());
    int64_t align = 64, sramCap = 0;
    std::string resolvedTarget = target;
    if (!target.empty() || !targetJson.empty()) {
      std::string err;
      auto prof = aether::midend::TargetProfile::resolve(target, targetJson, &err);
      if (!prof) { funcOp.emitError() << err; signalPassFailure(); return; }
      align = std::max<int64_t>(1, prof->fastMem.alignmentBytes);
      sramCap = prof->fastMem.capacityBytes;
      resolvedTarget = prof->targetId;
    }
    if (alignment > 0) align = alignment;
    if (sramCapacity >= 0) sramCap = sramCapacity;

    Block &entry = funcOp.getBody().front();
    llvm::DenseMap<Operation *, int64_t> opOrder;
    int64_t idx = 0;
    for (Operation &op : entry) opOrder[&op] = idx++;
    auto getTopLevelIdx = [&](Operation *op) -> int64_t {
      Operation *cur = op;
      while (cur && cur->getBlock() != &entry) cur = cur->getParentOp();
      auto it = cur ? opOrder.find(cur) : opOrder.end();
      return it != opOrder.end() ? it->second : idx;
    };

    SymBoundContext symCtx = SymBoundContext::parse(funcOp, symUpperBounds);
    SmallVector<PlannedBuffer> buffers;
    int64_t symBoundedCount = 0;
    SmallVector<memref::AllocOp> candidateAllocs;
    funcOp.walk([&](memref::AllocOp a) { candidateAllocs.push_back(a); });

    for (memref::AllocOp allocOp : candidateAllocs) {
      MemRefType ty = allocOp.getType();
      if (!ty.getLayout().isIdentity() || ty.getMemorySpace()) continue;
      bool isSymBounded = false;
      auto rawOpt = computeAllocRawBytes(allocOp, symCtx, isSymBounded);
      if (!rawOpt) continue;
      PlannedBuffer pb;
      if (!analyzeBufferLiveness(allocOp, entry, getTopLevelIdx, pb.birth, pb.death, pb.deallocOps))
        continue;
      pb.allocOp = allocOp;
      pb.rawBytes = *rawOpt;
      pb.alignedBytes = alignUp(pb.rawBytes, align);
      pb.isSymbolicBounded = isSymBounded;
      if (isSymBounded) symBoundedCount++;
      buffers.push_back(std::move(pb));
    }

    if (buffers.empty()) {
      funcOp->setAttr("aether.workspace_bytes", rewriter.getI64IntegerAttr(0));
      funcOp->setAttr("aether.workspace_unplanned_bytes", rewriter.getI64IntegerAttr(0));
      funcOp->setAttr("aether.workspace_alignment", rewriter.getI64IntegerAttr(align));
      funcOp->setAttr("aether.workspace_num_buffers", rewriter.getI64IntegerAttr(0));
      if (sramCap > 0) {
        funcOp->setAttr("aether.sram_capacity_bytes", rewriter.getI64IntegerAttr(sramCap));
        funcOp->setAttr("aether.workspace_fits_sram", rewriter.getBoolAttr(true));
      }
      if (!resolvedTarget.empty())
        funcOp->setAttr("aether.target_profile", rewriter.getStringAttr(resolvedTarget));
      return;
    }

    int64_t totalUnplannedBytes = 0;
    for (const auto &b : buffers) totalUnplannedBytes += b.alignedBytes;
    TierPlanTotals tot = assignBufferOffsets(buffers, strategy, align, sramCap, enableTierSpill);
    rewriteAllocsAndAnnotate(funcOp, entry, rewriter, buffers, tot,
                             totalUnplannedBytes, align, sramCap, symBoundedCount, resolvedTarget);
  }
};

} // namespace
