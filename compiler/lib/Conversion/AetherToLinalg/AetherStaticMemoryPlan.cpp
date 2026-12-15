//===----------------------------------------------------------------------===//
// AetherStaticMemoryPlan: Hardware-Agnostic Static Memory Planner (USMP / SRAM)
//
// 核心算法（商业级 AI 编译器中端通用内存规划）：
//   1. 精确生命周期分析：扫描入口块所有静态 `memref.alloc`，沿全部别名视图
//      (`subview`/`cast`/`reshape`/`collapse`/`expand`) 追踪最晚使用位置，得到
//      严格无冒险的活跃区间 `[birth, death]`（逃逸至 `func.return` 的缓冲保守跳过）；
//   2. 贪心区间图静态偏移着色（`greedy_size`，按对齐后字节数降序）：
//      对任意活跃区间不重叠的缓冲区安全复用相同字节偏移，最小化碎片与峰值容量；
//   3. 零开销 IR 重写：为 `func.func` 追加唯一平坦工作区参数 `%workspace: memref<W x i8>`，
//      将每个静态 `memref.alloc` 原地替换为 `memref.view %workspace[%offset][]`
//      并擦除对应的 `memref.dealloc`，实现模型执行期 **0 次 malloc / 0 次 free**！
//   4. 硬件无关 Co-Design 契约输出：在 `func.func` 写入 `aether.workspace_bytes`、
//      `aether.workspace_unplanned_bytes`、`aether.workspace_fits_sram` 与结构化
//      `aether.workspace_plan` 偏移表，供 RISC-V `.bss` 或未来 NPU 片上 SRAM 直接消费。
//===----------------------------------------------------------------------===//

#include "aether/Conversion/Passes.h"
#include "aether/Conversion/TargetSpec.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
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

    if (!target.empty()) {
      auto prof = aether::conversion::TargetProfile::fromName(target);
      if (!prof) {
        funcOp.emitError() << "Unknown TargetProfile '" << target
                           << "' in --aether-static-memory-plan";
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

    // 1. 为入口块每条顶层 Operation 分配线性程序序编号 [0..N-1]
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

    // 2. 收集全部可静态规划的 top-level `memref.alloc` 并计算别名闭包下的精确活跃区间
    SmallVector<PlannedBuffer> buffers;
    for (Operation &op : entry) {
      auto allocOp = dyn_cast<memref::AllocOp>(&op);
      if (!allocOp) continue;
      MemRefType ty = allocOp.getType();
      if (!ty.hasStaticShape() || !ty.getLayout().isIdentity() || ty.getMemorySpace())
        continue;

      // 沿视图别名操作做 BFS 追踪全部消费者
      SmallVector<Value> worklist{allocOp.getResult()};
      llvm::SmallPtrSet<Value, 16> visited{allocOp.getResult()};
      SmallVector<memref::DeallocOp> topDeallocs;
      int64_t birth = opOrder[allocOp];
      int64_t death = birth;
      bool escapes = false;

      while (!worklist.empty()) {
        Value v = worklist.pop_back_val();
        for (Operation *user : v.getUsers()) {
          if (isa<func::ReturnOp>(user)) {
            escapes = true;
            break;
          }
          int64_t uIdx = getTopLevelIdx(user);
          death = std::max(death, uIdx);

          if (auto dealloc = dyn_cast<memref::DeallocOp>(user)) {
            if (dealloc.getMemref() == allocOp.getResult() && dealloc->getBlock() == &entry)
              topDeallocs.push_back(dealloc);
            else if (dealloc.getMemref() == allocOp.getResult())
              escapes = true; // 保守：跳过嵌套分支中条件释放的 alloc
            continue;
          }
          if (isa<memref::SubViewOp, memref::CastOp, memref::ReinterpretCastOp,
                  memref::CollapseShapeOp, memref::ExpandShapeOp,
                  memref::ReshapeOp, memref::ViewOp>(user)) {
            for (Value res : user->getResults()) {
              if (visited.insert(res).second)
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
      pb.rawBytes = computeStaticByteSize(ty);
      pb.alignedBytes = alignUp(pb.rawBytes, align);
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

    // 3. 静态偏移分配（greedy_size 区间图复用 vs bump 顺序基线）
    int64_t totalUnplannedBytes = 0;
    for (const auto &b : buffers)
      totalUnplannedBytes += b.alignedBytes;

    int64_t totalWorkspaceBytes = 0;
    if (strategy == "bump") {
      for (auto &b : buffers) {
        b.offset = totalWorkspaceBytes;
        totalWorkspaceBytes += b.alignedBytes;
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
        auto &cur = buffers[i];
        SmallVector<std::pair<int64_t, int64_t>> busy;
        for (size_t j : placed) {
          const auto &other = buffers[j];
          // 闭区间相交检查：death == birth 亦保守视为冲突，避免单 op 读写别名冒险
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
        cur.offset = candidate;
        totalWorkspaceBytes = std::max(totalWorkspaceBytes, cur.offset + cur.alignedBytes);
        placed.push_back(i);
      }
    }

    // 4. 为 func.func 追加唯一平坦 `%workspace: memref<W x i8>` 参数并重写 alloc -> memref.view
    auto wsType = MemRefType::get({totalWorkspaceBytes}, rewriter.getI8Type());
    auto origFnTy = funcOp.getFunctionType();
    SmallVector<Type> newInputs(origFnTy.getInputs().begin(), origFnTy.getInputs().end());
    int64_t wsArgIdx = static_cast<int64_t>(newInputs.size());
    newInputs.push_back(wsType);
    funcOp.setType(rewriter.getFunctionType(newInputs, origFnTy.getResults()));
    BlockArgument wsArg = entry.addArgument(wsType, funcOp.getLoc());

    SmallVector<Attribute> planAttrs;
    for (auto &pb : buffers) {
      Location loc = pb.allocOp.getLoc();
      rewriter.setInsertionPoint(pb.allocOp);
      Value shift = rewriter.create<arith::ConstantIndexOp>(loc, pb.offset);
      Value view = rewriter.create<memref::ViewOp>(loc, pb.allocOp.getType(), wsArg, shift, ValueRange{});
      rewriter.replaceOp(pb.allocOp, view);
      for (auto dealloc : pb.deallocOps)
        rewriter.eraseOp(dealloc);

      NamedAttrList entryDict;
      entryDict.set("offset", rewriter.getI64IntegerAttr(pb.offset));
      entryDict.set("size", rewriter.getI64IntegerAttr(pb.alignedBytes));
      entryDict.set("birth", rewriter.getI64IntegerAttr(pb.birth));
      entryDict.set("death", rewriter.getI64IntegerAttr(pb.death));
      planAttrs.push_back(rewriter.getDictionaryAttr(entryDict));
    }

    // 5. 写入结构化 Co-Design & Runtime 静态内存规划契约属性
    funcOp->setAttr("aether.workspace_bytes", rewriter.getI64IntegerAttr(totalWorkspaceBytes));
    funcOp->setAttr("aether.workspace_unplanned_bytes", rewriter.getI64IntegerAttr(totalUnplannedBytes));
    funcOp->setAttr("aether.workspace_alignment", rewriter.getI64IntegerAttr(align));
    funcOp->setAttr("aether.workspace_num_buffers",
                    rewriter.getI64IntegerAttr(static_cast<int64_t>(buffers.size())));
    funcOp->setAttr("aether.workspace_arg_index", rewriter.getI64IntegerAttr(wsArgIdx));
    funcOp->setAttr("aether.workspace_plan", rewriter.getArrayAttr(planAttrs));
    if (sramCap > 0) {
      funcOp->setAttr("aether.sram_capacity_bytes", rewriter.getI64IntegerAttr(sramCap));
      funcOp->setAttr("aether.workspace_fits_sram",
                      rewriter.getBoolAttr(totalWorkspaceBytes <= sramCap));
    }
    if (!resolvedTarget.empty())
      funcOp->setAttr("aether.target_profile", rewriter.getStringAttr(resolvedTarget));
  }
};

} // namespace
