//===----------------------------------------------------------------------===//
// AetherStaticMemoryPlan: Hardware-Agnostic Static Memory Planner
//   - Single-tier flat workspace (`%workspace: memref<W x i8>`)
//   - Dual-tier SRAM/DDR automatic spill (`enable-tier-spill=true`):
//     when buffers exceed on-chip SRAM budget, hot smaller/shorter-lived buffers
//     stay in `%sram_workspace` and overflow buffers spill cleanly into a second
//     interval-colored `%ddr_workspace` — ZERO dynamic malloc/free in both tiers!
//===----------------------------------------------------------------------===//

#include "aether/Conversion/Passes.h"
#include "aether/Conversion/TargetSpec.h"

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
namespace conversion {
#define GEN_PASS_DEF_AETHERSTATICMEMORYPLAN
#include "aether/Conversion/Passes.h.inc"
} // namespace conversion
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

static int64_t alignUp(int64_t val, int64_t align) {
  if (align <= 1) return val;
  return ((val + align - 1) / align) * align;
}

static int64_t computeStaticByteSize(MemRefType ty) {
  int64_t numel = 1;
  for (int64_t d : ty.getShape())
    numel *= d;
  Type elemTy = ty.getElementType();
  int64_t elemBytes = (elemTy.getIntOrFloatBitWidth() + 7) / 8;
  return std::max<int64_t>(1, numel * std::max<int64_t>(1, elemBytes));
}

static int64_t findGreedyOffset(const SmallVector<PlannedBuffer> &buffers,
                                const SmallVector<size_t> &placed,
                                const PlannedBuffer &cur,
                                int64_t align) {
  SmallVector<std::pair<int64_t, int64_t>> busy;
  for (size_t j : placed) {
    const auto &other = buffers[j];
    if (!(other.death < cur.birth || cur.death < other.birth))
      busy.push_back({other.offset, other.offset + other.alignedBytes});
  }
  std::sort(busy.begin(), busy.end());
  int64_t candidate = 0;
  for (auto [s, e] : busy) {
    if (candidate + cur.alignedBytes <= s)
      break;
    candidate = std::max(candidate, alignUp(e, align));
  }
  return candidate;
}

struct AetherStaticMemoryPlanPass
    : public aether::conversion::impl::AetherStaticMemoryPlanBase<AetherStaticMemoryPlanPass> {
  using Base::Base;

  void runOnOperation() override {
    func::FuncOp funcOp = getOperation();
    if (funcOp.isExternal() || funcOp.getBody().empty())
      return;

    MLIRContext *ctx = &getContext();
    IRRewriter rewriter(ctx);

    int64_t align = 64;
    int64_t sramCap = 0;
    std::string resolvedTarget = target;

    if (!target.empty() || !targetJson.empty()) {
      std::string err;
      auto prof = aether::conversion::TargetProfile::resolve(target, targetJson, &err);
      if (!prof) {
        funcOp.emitError() << err;
        signalPassFailure();
        return;
      }
      align = std::max<int64_t>(1, prof->fastMem.alignmentBytes);
      sramCap = prof->fastMem.capacityBytes;
      resolvedTarget = prof->targetId;
    }
    if (alignment > 0) align = alignment;
    if (sramCapacity >= 0) sramCap = sramCapacity;

    Block &entry = funcOp.getBody().front();

    llvm::DenseMap<Operation *, int64_t> opOrder;
    int64_t idx = 0;
    for (Operation &op : entry)
      opOrder[&op] = idx++;

    auto getTopLevelIdx = [&](Operation *op) -> int64_t {
      Operation *cur = op;
      while (cur && cur->getBlock() != &entry)
        cur = cur->getParentOp();
      if (!cur) return idx;
      auto it = opOrder.find(cur);
      return it != opOrder.end() ? it->second : idx;
    };

    // 解析 L0 `aether.sym_upper_bounds` 与 CLI `sym-upper-bounds` 及参数符号维映射
    llvm::StringMap<int64_t> symBounds;
    if (auto dict = funcOp->getAttrOfType<DictionaryAttr>("aether.sym_upper_bounds")) {
      for (auto na : dict)
        if (auto ia = dyn_cast<IntegerAttr>(na.getValue()))
          symBounds[na.getName().strref()] = ia.getInt();
    }
    if (!symUpperBounds.empty()) {
      llvm::SmallVector<llvm::StringRef> parts;
      llvm::StringRef(symUpperBounds).split(parts, ',', -1, false);
      for (llvm::StringRef kv : parts) {
        auto [k, v] = kv.trim().split('=');
        int64_t parsed = 0;
        if (!k.empty() && !v.getAsInteger(10, parsed) && parsed > 0)
          symBounds[k.trim()] = parsed;
      }
    }
    llvm::DenseMap<std::pair<unsigned, unsigned>, std::string> argSymMap;
    if (auto arr = funcOp->getAttrOfType<ArrayAttr>("aether.arg_sym_dims")) {
      for (Attribute a : arr) {
        if (auto sa = dyn_cast<StringAttr>(a)) {
          auto [lhs, sym] = sa.getValue().split('=');
          auto [aStr, axStr] = lhs.split(':');
          unsigned aIdx = 0, axIdx = 0;
          if (!aStr.getAsInteger(10, aIdx) && !axStr.getAsInteger(10, axIdx))
            argSymMap[{aIdx, axIdx}] = sym.str();
        }
      }
    }

    std::function<std::optional<int64_t>(Value, int)> resolveUpperBound =
        [&](Value v, int depth) -> std::optional<int64_t> {
      if (depth > 8) return std::nullopt;
      if (auto cst = v.getDefiningOp<arith::ConstantIndexOp>())
        return cst.value();
      if (auto dimOp = v.getDefiningOp<memref::DimOp>()) {
        auto idxOpt = dimOp.getConstantIndex();
        if (!idxOpt) return std::nullopt;
        unsigned ax = static_cast<unsigned>(*idxOpt);
        Value src = dimOp.getSource();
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
        if (auto srcAlloc = src.getDefiningOp<memref::AllocOp>()) {
          auto mt = srcAlloc.getType();
          unsigned dynPos = 0;
          for (unsigned d = 0; d < ax; ++d)
            if (mt.isDynamicDim(d)) dynPos++;
          if (dynPos < srcAlloc.getDynamicSizes().size())
            return resolveUpperBound(srcAlloc.getDynamicSizes()[dynPos], depth + 1);
        }
        if (auto srcView = src.getDefiningOp<memref::ViewOp>()) {
          auto mt = srcView.getType();
          unsigned dynPos = 0;
          for (unsigned d = 0; d < ax; ++d)
            if (mt.isDynamicDim(d)) dynPos++;
          if (dynPos < srcView.getSizes().size())
            return resolveUpperBound(srcView.getSizes()[dynPos], depth + 1);
        }
        if (auto forOp = src.getDefiningOp<scf::ForOp>()) {
          unsigned resIdx = cast<OpResult>(src).getResultNumber();
          if (resIdx < forOp.getInitArgs().size()) {
            Value initArg = forOp.getInitArgs()[resIdx];
            // Trace dim of initArg via synthetic recursive check
            if (auto ba = dyn_cast<BlockArgument>(initArg)) {
              auto it = argSymMap.find({ba.getArgNumber(), ax});
              if (it != argSymMap.end()) {
                auto bit = symBounds.find(it->second);
                if (bit != symBounds.end()) return bit->second;
              }
            }
            if (auto iaAlloc = initArg.getDefiningOp<memref::AllocOp>()) {
              auto mt = iaAlloc.getType();
              unsigned dynPos = 0;
              for (unsigned d = 0; d < ax; ++d)
                if (mt.isDynamicDim(d)) dynPos++;
              if (dynPos < iaAlloc.getDynamicSizes().size())
                return resolveUpperBound(iaAlloc.getDynamicSizes()[dynPos], depth + 1);
            }
            if (auto iaView = initArg.getDefiningOp<memref::ViewOp>()) {
              auto mt = iaView.getType();
              unsigned dynPos = 0;
              for (unsigned d = 0; d < ax; ++d)
                if (mt.isDynamicDim(d)) dynPos++;
              if (dynPos < iaView.getSizes().size())
                return resolveUpperBound(iaView.getSizes()[dynPos], depth + 1);
            }
          }
        }
        if (auto subOp = src.getDefiningOp<memref::SubViewOp>()) {
          auto mixedSizes = subOp.getMixedSizes();
          if (ax < mixedSizes.size()) {
            if (auto attr = dyn_cast<Attribute>(mixedSizes[ax]))
              return cast<IntegerAttr>(attr).getInt();
            if (auto sv = dyn_cast<Value>(mixedSizes[ax]))
              return resolveUpperBound(sv, depth + 1);
          }
        }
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
    };

    SmallVector<PlannedBuffer> buffers;
    int64_t symBoundedCount = 0;
    SmallVector<memref::AllocOp> candidateAllocs;
    funcOp.walk([&](memref::AllocOp a) { candidateAllocs.push_back(a); });
    for (memref::AllocOp allocOp : candidateAllocs) {
      bool isNested = (allocOp->getBlock() != &entry);
      MemRefType ty = allocOp.getType();
      if (!ty.getLayout().isIdentity() || ty.getMemorySpace())
        continue;

      int64_t rawByteSize = 0;
      bool isSymBounded = false;
      if (ty.hasStaticShape()) {
        rawByteSize = computeStaticByteSize(ty);
      } else {
        // 动态维度：尝试通过 L0 aether.assume 上界计算编译期最坏字节数！
        int64_t maxNumel = 1;
        unsigned dynIdx = 0;
        bool allBounded = true;
        for (int64_t d : ty.getShape()) {
          if (ShapedType::isDynamic(d)) {
            if (dynIdx >= allocOp.getDynamicSizes().size()) { allBounded = false; break; }
            auto ub = resolveUpperBound(allocOp.getDynamicSizes()[dynIdx++], 0);
            if (!ub || *ub <= 0) { allBounded = false; break; }
            maxNumel *= *ub;
          } else {
            maxNumel *= d;
          }
        }
        if (!allBounded) continue;
        int64_t eb = (ty.getElementType().getIntOrFloatBitWidth() + 7) / 8;
        rawByteSize = std::max<int64_t>(1, maxNumel * std::max<int64_t>(1, eb));
        isSymBounded = true;
      }

      SmallVector<Value> worklist{allocOp.getResult()};
      llvm::SmallPtrSet<Value, 16> visited{allocOp.getResult()};
      SmallVector<memref::DeallocOp> topDeallocs;
      int64_t birth = getTopLevelIdx(allocOp);
      int64_t death = birth;
      bool escapes = false;
      Block *allocBlk = allocOp->getBlock();

      while (!worklist.empty()) {
        Value v = worklist.pop_back_val();
        for (Operation *user : v.getUsers()) {
          if (isa<func::ReturnOp>(user)) {
            escapes = true;
            break;
          }
          if (isNested && (isa<scf::YieldOp, scf::ConditionOp>(user) ||
                           !allocBlk->getParent()->isAncestor(user->getParentRegion()))) {
            escapes = true;
            break;
          }
          int64_t uIdx = getTopLevelIdx(user);
          death = std::max(death, uIdx);

          if (auto dealloc = dyn_cast<memref::DeallocOp>(user)) {
            if (dealloc.getMemref() == allocOp.getResult() && dealloc->getBlock() == allocBlk)
              topDeallocs.push_back(dealloc);
            else if (dealloc.getMemref() == allocOp.getResult())
              escapes = true;
            continue;
          }
          if (isa<memref::SubViewOp, memref::CastOp, memref::ReinterpretCastOp,
                  memref::CollapseShapeOp, memref::ExpandShapeOp,
                  memref::ReshapeOp, memref::ViewOp,
                  scf::ForOp, scf::IfOp, scf::WhileOp>(user)) {
            for (Value res : user->getResults()) {
              if (isa<MemRefType>(res.getType()) && visited.insert(res).second)
                worklist.push_back(res);
            }
          }
        }
        if (escapes) break;
      }

      if (escapes) continue;

      PlannedBuffer pb;
      pb.allocOp = allocOp;
      pb.deallocOps = std::move(topDeallocs);
      pb.birth = birth;
      pb.death = death;
      pb.rawBytes = rawByteSize;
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
    for (const auto &b : buffers)
      totalUnplannedBytes += b.alignedBytes;

    // 3. 先尝试单工作区偏移分配
    int64_t sramBytes = 0;
    int64_t ddrBytes = 0;
    int64_t spilledCount = 0;

    if (strategy == "bump") {
      for (auto &b : buffers) {
        b.offset = sramBytes;
        sramBytes += b.alignedBytes;
      }
    } else {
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
        sramBytes = std::max(sramBytes, buffers[i].offset + buffers[i].alignedBytes);
        placed.push_back(i);
      }

      // 4. 若超出片上 SRAM 预算且开启了双层溢出分流（enable-tier-spill=true）：
      //    短生命周期热缓冲优先驻留 %sram_workspace (<= sramCap)，
      //    溢出缓冲自动分流至 %ddr_workspace（同样执行区间图着色复用！）
      if (enableTierSpill && sramCap > 0 && sramBytes > sramCap) {
        sramBytes = 0;
        ddrBytes = 0;
        spilledCount = 0;
        SmallVector<size_t> hotOrder(buffers.size());
        std::iota(hotOrder.begin(), hotOrder.end(), 0);
        // 优先保留“短生命周期且单块可进 SRAM”的热缓冲在片上，大块长寿缓冲溢出到 DDR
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
            sramBytes = std::max(sramBytes, candSram + cur.alignedBytes);
            placedSram.push_back(i);
          } else {
            cur.spilledToDDR = true;
            cur.offset = findGreedyOffset(buffers, placedDdr, cur, align);
            ddrBytes = std::max(ddrBytes, cur.offset + cur.alignedBytes);
            placedDdr.push_back(i);
            spilledCount++;
          }
        }
      }
    }

    // 5. 为 func.func 追加 1 个（单区）或 2 个（SRAM + DDR 双区）工作区参数并重写 alloc -> memref.view
    auto origFnTy = funcOp.getFunctionType();
    SmallVector<Type> newInputs(origFnTy.getInputs().begin(), origFnTy.getInputs().end());
    BlockArgument sramWsArg = nullptr;
    BlockArgument ddrWsArg = nullptr;
    int64_t sramArgIdx = -1;
    int64_t ddrArgIdx = -1;

    if (sramBytes > 0) {
      auto wsTy = MemRefType::get({sramBytes}, rewriter.getI8Type());
      sramArgIdx = static_cast<int64_t>(newInputs.size());
      newInputs.push_back(wsTy);
      sramWsArg = entry.addArgument(wsTy, funcOp.getLoc());
    }
    if (ddrBytes > 0) {
      auto ddrTy = MemRefType::get({ddrBytes}, rewriter.getI8Type());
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
      for (auto dealloc : pb.deallocOps)
        rewriter.eraseOp(dealloc);

      NamedAttrList entryDict;
      entryDict.set("offset", rewriter.getI64IntegerAttr(pb.offset));
      entryDict.set("size", rewriter.getI64IntegerAttr(pb.alignedBytes));
      entryDict.set("birth", rewriter.getI64IntegerAttr(pb.birth));
      entryDict.set("death", rewriter.getI64IntegerAttr(pb.death));
      entryDict.set("tier", rewriter.getStringAttr(pb.spilledToDDR ? "ddr" : "sram"));
      planAttrs.push_back(rewriter.getDictionaryAttr(entryDict));
    }

    int64_t totalPlannedBytes = sramBytes + ddrBytes;
    funcOp->setAttr("aether.workspace_bytes", rewriter.getI64IntegerAttr(totalPlannedBytes));
    funcOp->setAttr("aether.sram_workspace_bytes", rewriter.getI64IntegerAttr(sramBytes));
    funcOp->setAttr("aether.ddr_workspace_bytes", rewriter.getI64IntegerAttr(ddrBytes));
    funcOp->setAttr("aether.spilled_buffer_count", rewriter.getI64IntegerAttr(spilledCount));
    funcOp->setAttr("aether.workspace_unplanned_bytes", rewriter.getI64IntegerAttr(totalUnplannedBytes));
    funcOp->setAttr("aether.workspace_alignment", rewriter.getI64IntegerAttr(align));
    funcOp->setAttr("aether.workspace_num_buffers",
                    rewriter.getI64IntegerAttr(static_cast<int64_t>(buffers.size())));
    if (symBoundedCount > 0)
      funcOp->setAttr("aether.workspace_symbolic_buffers",
                      rewriter.getI64IntegerAttr(symBoundedCount));
    if (sramArgIdx >= 0)
      funcOp->setAttr("aether.workspace_arg_index", rewriter.getI64IntegerAttr(sramArgIdx));
    if (ddrArgIdx >= 0)
      funcOp->setAttr("aether.ddr_workspace_arg_index", rewriter.getI64IntegerAttr(ddrArgIdx));
    funcOp->setAttr("aether.workspace_plan", rewriter.getArrayAttr(planAttrs));
    if (sramCap > 0) {
      funcOp->setAttr("aether.sram_capacity_bytes", rewriter.getI64IntegerAttr(sramCap));
      funcOp->setAttr("aether.workspace_fits_sram",
                      rewriter.getBoolAttr(sramBytes <= sramCap));
    }
    if (!resolvedTarget.empty())
      funcOp->setAttr("aether.target_profile", rewriter.getStringAttr(resolvedTarget));
  }
};

} // namespace
