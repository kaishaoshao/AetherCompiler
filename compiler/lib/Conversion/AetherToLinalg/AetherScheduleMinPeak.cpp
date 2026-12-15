//===----------------------------------------------------------------------===//
// AetherScheduleMinPeak: Sethi-Ullman Minimum-Peak-Memory DAG Operator Scheduler
//
// 源自 `origin/feat/learn:compiler/midend/graph_scheduler.py` 思想的原生 MLIR-19 C++
// 实现：在 Bufferization 与静态内存规划之前，对入口块内的无副作用张量计算 DAG 做
// 峰值内存最小化拓扑重排（严格遵守 SSA Def-Use 依赖与内存副作用屏障）。
//
// 核心收益：
//   - 消除多分支并列计算（如 Q/K/V 投影、宽并行 SwiGLU/Residual 分支）导致的中间
//     张量同时驻留，直接压低后续 `--aether-static-memory-plan` 的工作区峰值！
//===----------------------------------------------------------------------===//

#include "aether/Conversion/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"

#include <algorithm>
#include <cstdint>

namespace aether {
namespace conversion {
#define GEN_PASS_DEF_AETHERSCHEDULEMINPEAK
#include "aether/Conversion/Passes.h.inc"
} // namespace conversion
} // namespace aether

using namespace mlir;

namespace {

static int64_t tensorByteSize(Type t) {
  auto rtt = dyn_cast<RankedTensorType>(t);
  if (!rtt || !rtt.hasStaticShape()) return 0;
  int64_t numel = 1;
  for (int64_t d : rtt.getShape()) numel *= d;
  int64_t eb = (rtt.getElementType().getIntOrFloatBitWidth() + 7) / 8;
  return numel * std::max<int64_t>(1, eb);
}

static int64_t opAllocBytes(Operation *op) {
  // tensor.empty 自身不产生最终算子值（其缓冲在紧随的 linalg op 中被原地覆盖），
  // 计入 opAllocBytes 会使重排过早发射 empty；我们按所有静态 tensor 结果字节数估算。
  if (isa<tensor::EmptyOp>(op)) return 0;
  int64_t total = 0;
  for (Value r : op->getResults())
    total += tensorByteSize(r.getType());
  return total;
}

static bool hasSideEffectOrNestedEffect(Operation *op) {
  if (isa<tensor::EmptyOp, arith::ConstantOp>(op)) return false;
  if (auto linalgOp = dyn_cast<linalg::LinalgOp>(op)) {
    // 纯 tensor 语义的 LinalgOp（无 memref 操作数）可安全重排
    bool allTensor = true;
    for (Value v : linalgOp->getOperands())
      if (isa<MemRefType>(v.getType())) allTensor = false;
    return !allTensor;
  }
  return !isMemoryEffectFree(op);
}

struct AetherScheduleMinPeakPass
    : public aether::conversion::impl::AetherScheduleMinPeakBase<AetherScheduleMinPeakPass> {
  void runOnOperation() override {
    func::FuncOp funcOp = getOperation();
    if (funcOp.isExternal() || funcOp.getBody().empty())
      return;

    Block &entry = funcOp.getBody().front();
    Operation *term = entry.getTerminator();
    if (!term) return;

    SmallVector<Operation *> ops;
    llvm::DenseMap<Operation *, int> opId;
    for (Operation &op : entry) {
      if (&op == term) break;
      opId[&op] = static_cast<int>(ops.size());
      ops.push_back(&op);
    }
    int n = static_cast<int>(ops.size());
    if (n <= 2) return;

    // 1. 构建精确 DAG 依赖边（SSA Def-Use + 副作用屏障顺序）
    SmallVector<SmallVector<int>> succs(n), preds(n);
    SmallVector<int64_t> bytes(n, 0);
    SmallVector<int> barrierOps;

    auto addEdge = [&](int u, int v) {
      if (u == v) return;
      if (std::find(succs[u].begin(), succs[u].end(), v) == succs[u].end()) {
        succs[u].push_back(v);
        preds[v].push_back(u);
      }
    };

    for (int i = 0; i < n; ++i) {
      bytes[i] = opAllocBytes(ops[i]);
      // 递归扫描嵌套 Region 中捕获的外层 SSA 值
      ops[i]->walk([&](Operation *nested) {
        for (Value operand : nested->getOperands()) {
          Operation *def = operand.getDefiningOp();
          if (!def) continue;
          auto it = opId.find(def);
          if (it != opId.end() && it->second < i)
            addEdge(it->second, i);
        }
      });
      if (hasSideEffectOrNestedEffect(ops[i])) {
        for (int prevB : barrierOps)
          addEdge(prevB, i);
        barrierOps.push_back(i);
      }
    }

    // 标记哪些节点的结果被 func.return 直接引用（直到函数结束都不能释放）
    SmallVector<bool> returned(n, false);
    for (Value v : term->getOperands()) {
      if (Operation *def = v.getDefiningOp()) {
        auto it = opId.find(def);
        if (it != opId.end()) returned[it->second] = true;
      }
    }

    // 统计精确峰值内存函数（对任意合法拓扑序）
    auto simulatePeak = [&](const SmallVector<int> &order) -> int64_t {
      SmallVector<int> remUses(n, 0);
      for (int u = 0; u < n; ++u)
        remUses[u] = static_cast<int>(succs[u].size()) + (returned[u] ? 1 : 0);
      int64_t live = 0, peak = 0;
      for (int u : order) {
        live += bytes[u];
        if (live > peak) peak = live;
        for (int p : preds[u]) {
          remUses[p]--;
          if (remUses[p] == 0)
            live -= bytes[p];
        }
      }
      return peak;
    };

    SmallVector<int> origOrder(n);
    for (int i = 0; i < n; ++i) origOrder[i] = i;
    int64_t peakBefore = simulatePeak(origOrder);

    // 2. 自底向上计算 Sethi-Ullman 子树内存峰值需求 su[u]
    SmallVector<int64_t> su(n, 0);
    for (int i = 0; i < n; ++i) {
      SmallVector<int> pList = preds[i];
      std::sort(pList.begin(), pList.end(), [&](int a, int b) { return su[a] > su[b]; });
      int64_t need = bytes[i];
      int64_t held = 0;
      for (int p : pList) {
        need = std::max(need, held + su[p]);
        held += bytes[p];
      }
      su[i] = need;
    }

    // 3. Sethi-Ullman + 最小净内存增量列表调度
    SmallVector<int> indeg(n, 0), remUses(n, 0);
    for (int u = 0; u < n; ++u) {
      indeg[u] = static_cast<int>(preds[u].size());
      remUses[u] = static_cast<int>(succs[u].size()) + (returned[u] ? 1 : 0);
    }

    SmallVector<int> ready;
    for (int u = 0; u < n; ++u)
      if (indeg[u] == 0) ready.push_back(u);

    SmallVector<int> newOrder;
    newOrder.reserve(n);
    SmallVector<bool> scheduled(n, false);

    auto calcNetDelta = [&](int u) -> int64_t {
      int64_t freed = 0;
      for (int p : preds[u]) {
        if (remUses[p] == 1)
          freed += bytes[p];
      }
      return bytes[u] - freed;
    };

    // 检查某个 op 的直接消费者中是否已有部分前驱就绪（优先完成已开启的子树以尽快释放内存！）
    auto unlocksLiveConsumer = [&](int u) -> int64_t {
      int64_t bestHeld = 0;
      for (int s : succs[u]) {
        int64_t heldByS = 0;
        for (int p : preds[s]) {
          if (p != u && scheduled[p] && remUses[p] > 0)
            heldByS += bytes[p];
        }
        bestHeld = std::max(bestHeld, heldByS);
      }
      return bestHeld;
    };

    auto consumesLiveBytes = [&](int u) -> int64_t {
      int64_t c = 0;
      for (int p : preds[u])
        if (remUses[p] > 0 && !isa<linalg::FillOp>(ops[p])) c += bytes[p];
      return c;
    };

    // 判断零字节准备 op (tensor.empty / arith.constant) 的直接消费者是否已有活跃输入在等待
    auto prepUnlocksActive = [&](int u) -> bool {
      if (!isa<tensor::EmptyOp, arith::ConstantOp>(ops[u])) return false;
      for (int s : succs[u]) {
        if (consumesLiveBytes(s) > 0 || unlocksLiveConsumer(s) > 0)
          return true;
      }
      return false;
    };

    while (!ready.empty()) {
      auto bestIt = std::min_element(ready.begin(), ready.end(), [&](int a, int b) {
        bool aPrep = isa<tensor::EmptyOp, arith::ConstantOp>(ops[a]);
        bool bPrep = isa<tensor::EmptyOp, arith::ConstantOp>(ops[b]);
        int64_t da = calcNetDelta(a);
        int64_t db = calcNetDelta(b);

        // 1. 最高优先级：能严格净释放内存的算子（da < 0，如归约 add/mul 吃掉两条分支）
        bool aShrink = (!aPrep && da < 0);
        bool bShrink = (!bPrep && da < 0);
        if (aShrink != bShrink) return aShrink;
        if (aShrink && bShrink && da != db) return da < db;

        // 2. 零增长延续算子（da == 0 且消费活跃中间张量，如 fill -> matmul -> silu 链条）
        //    以及为这些活跃链条服务的准备算子（tensor.empty / constant）
        int64_t ca = consumesLiveBytes(a);
        int64_t cb = consumesLiveBytes(b);
        bool aCont = (!aPrep && ca > 0 && da <= 0);
        bool bCont = (!bPrep && cb > 0 && db <= 0);
        if (aCont != bCont) return aCont;
        if (aCont && bCont) {
          if (da != db) return da < db;
          if (ca != cb) return ca > cb;
        }

        // 3. 优先释放正在阻塞已占内存消费者的准备节点或子链
        bool aPrepAct = prepUnlocksActive(a);
        bool bPrepAct = prepUnlocksActive(b);
        if (aPrepAct != bPrepAct) return aPrepAct;

        int64_t ua = unlocksLiveConsumer(a);
        int64_t ub = unlocksLiveConsumer(b);
        if ((ua > 0) != (ub > 0)) return ua > 0;
        if (ua != ub) return ua > ub;

        // 4. 在需要开启新分支时，尽量延后无关的 tensor.empty/constant，避免打散内存生命周期
        if (aPrep != bPrep) return !aPrep;

        // 5. 开启新独立分支时，按 Sethi-Ullman 原则：先算峰值需求最大的子树（高 su 优先），
        //    其次按更小净增量优先！
        if (su[a] != su[b]) return su[a] > su[b];
        if (da != db) return da < db;
        return a < b;
      });

      int pick = *bestIt;
      ready.erase(bestIt);
      scheduled[pick] = true;
      newOrder.push_back(pick);

      for (int p : preds[pick])
        remUses[p]--;
      for (int s : succs[pick]) {
        indeg[s]--;
        if (indeg[s] == 0)
          ready.push_back(s);
      }
    }

    int64_t peakAfter = simulatePeak(newOrder);
    int64_t reordered = 0;
    if (static_cast<int>(newOrder.size()) == n && peakAfter < peakBefore) {
      for (int i = 0; i < n; ++i) {
        if (newOrder[i] != i) reordered++;
        ops[newOrder[i]]->moveBefore(term);
      }
    } else {
      peakAfter = peakBefore;
    }

    OpBuilder b(funcOp.getContext());
    funcOp->setAttr("aether.schedule_peak_before_bytes", b.getI64IntegerAttr(peakBefore));
    funcOp->setAttr("aether.schedule_peak_after_bytes", b.getI64IntegerAttr(peakAfter));
    funcOp->setAttr("aether.schedule_reordered_ops", b.getI64IntegerAttr(reordered));
  }
};

} // namespace
