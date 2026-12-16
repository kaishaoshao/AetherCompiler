//===----------------------------------------------------------------------===//
// AetherEmitNPUCmdStream: Hardware-Agnostic NPU Command-Stream Codegen Pass
//
// 核心价值（面向未定型自研 NPU 的早期硬件协同设计 / Co-Design）：
//   - 在 `--aether-linalg-tile` + Bufferize + `--aether-static-memory-plan` 后，
//     直接从真实 MLIR IR 中提取每个收缩算子（Matmul / BatchMatmul / MKN Generic）
//     与向量算子（RMSNorm / LayerNorm / Softmax / SiLU / GELU / Add / Mul），
//     发射硬件无关的异步多引擎命令流（`DMA_LOAD_2D` / `GEMM_TILE` / `VPU_OP` /
//     `DMA_STORE_2D` / `DMA_COPY` / `SYNC_BARRIER`）；
//   - 显式建模 Ping-Pong 双缓冲 SRAM 槽位（`slot = 0 / 1`）与事件依赖 DAG
//     （`wait_events` / `signal_event`），供 `backends/npu_sim/npu_sim.py` 执行
//     Cycle-Accurate 多引擎仿真并导出 Chrome Tracing / Perfetto 时间线 JSON。
//===----------------------------------------------------------------------===//

#include "aether/Backends/NPU/Passes.h"
#include "aether/Midend/TargetSpec.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <string>
#include <unordered_map>

namespace aether {
namespace backends {
namespace npu {
#define GEN_PASS_DEF_AETHEREMITNPUCMDSTREAM
#include "aether/Backends/NPU/Passes.h.inc"
} // namespace npu
} // namespace backends
} // namespace aether

using namespace mlir;

namespace {

struct LoopInfo {
  scf::ForOp loopOp;
  int64_t lb = 0;
  int64_t ub = 1;
  int64_t step = 1;
  int64_t trips = 1;
};

static SmallVector<LoopInfo> collectEnclosingLoops(Operation *op) {
  SmallVector<LoopInfo> loops;
  Operation *cur = op->getParentOp();
  while (cur && !isa<func::FuncOp>(cur)) {
    if (auto forOp = dyn_cast<scf::ForOp>(cur)) {
      LoopInfo info;
      info.loopOp = forOp;
      auto lbC = forOp.getLowerBound().getDefiningOp<arith::ConstantIndexOp>();
      auto ubC = forOp.getUpperBound().getDefiningOp<arith::ConstantIndexOp>();
      auto stC = forOp.getStep().getDefiningOp<arith::ConstantIndexOp>();
      if (lbC && ubC && stC && stC.value() > 0 && ubC.value() > lbC.value()) {
        info.lb = lbC.value();
        info.ub = ubC.value();
        info.step = stC.value();
        info.trips = std::max<int64_t>(1, (info.ub - info.lb + info.step - 1) / info.step);
      }
      loops.push_back(info);
    }
    cur = cur->getParentOp();
  }
  std::reverse(loops.begin(), loops.end()); // outermost -> innermost
  return loops;
}

static bool subviewOffsetUsesValue(Value memVal, unsigned axis, Value iv) {
  auto sv = memVal.getDefiningOp<memref::SubViewOp>();
  if (!sv)
    return false;
  auto offsets = sv.getMixedOffsets();
  if (axis >= offsets.size())
    return false;
  if (auto dynVal = llvm::dyn_cast<Value>(offsets[axis])) {
    if (dynVal == iv)
      return true;
    if (Operation *def = dynVal.getDefiningOp()) {
      for (Value opnd : def->getOperands())
        if (opnd == iv)
          return true;
    }
  }
  return false;
}

static bool is2DContractionGeneric(linalg::GenericOp gen) {
  if (gen.getNumDpsInputs() != 2 || gen.getNumDpsInits() != 1)
    return false;
  if (gen.getNumLoops() != 3 || gen.getNumReductionLoops() != 1 || gen.getNumParallelLoops() != 2)
    return false;
  auto aT = dyn_cast<MemRefType>(gen.getDpsInputs()[0].getType());
  auto bT = dyn_cast<MemRefType>(gen.getDpsInputs()[1].getType());
  auto cT = dyn_cast<MemRefType>(gen.getDpsInits()[0].getType());
  return aT && bT && cT && aT.getRank() == 2 && bT.getRank() == 2 && cT.getRank() == 2;
}

static std::string classifyVpuKernel(linalg::GenericOp gen) {
  bool hasExp = false, hasRsqrt = false, hasDiv = false, hasReduce = (gen.getNumReductionLoops() > 0);
  gen.getRegion().walk([&](Operation *inner) {
    if (isa<math::ExpOp>(inner))
      hasExp = true;
    else if (isa<math::RsqrtOp, math::SqrtOp>(inner))
      hasRsqrt = true;
    else if (isa<arith::DivFOp>(inner))
      hasDiv = true;
  });
  if (hasRsqrt)
    return "vpu_norm";
  if (hasExp && hasDiv)
    return "vpu_act_nonlinear";
  if (hasExp)
    return "vpu_exp";
  if (hasReduce)
    return "vpu_reduce";
  return "vpu_elemwise";
}

static int64_t countGenericBodyOps(linalg::GenericOp gen) {
  int64_t cnt = 0;
  gen.getRegion().walk([&](Operation *inner) {
    if (!isa<linalg::YieldOp>(inner))
      cnt++;
  });
  return std::max<int64_t>(1, cnt);
}

static int64_t estimateMemRefElems(MemRefType mt, int64_t fallbackDynDim) {
  int64_t elems = 1;
  for (int64_t d : mt.getShape())
    elems *= (d == ShapedType::kDynamic ? fallbackDynDim : std::max<int64_t>(1, d));
  return elems;
}

static int64_t elemByteWidth(Type elemTy) {
  return std::max<int64_t>(1, (elemTy.getIntOrFloatBitWidth() + 7) / 8);
}

struct AetherEmitNPUCmdStreamPass
    : public aether::backends::npu::impl::AetherEmitNPUCmdStreamBase<AetherEmitNPUCmdStreamPass> {
  using Base::Base;

  void runOnOperation() override {
    func::FuncOp funcOp = getOperation();
    if (funcOp.isExternal() || funcOp.getBody().empty())
      return;

    aether::midend::TargetProfile prof =
        *aether::midend::TargetProfile::fromName("generic-npu-sram256k");
    if (!target.empty() || !targetJson.empty()) {
      std::string err;
      auto resolved = aether::midend::TargetProfile::resolve(target, targetJson, &err);
      if (!resolved) {
        funcOp.emitError() << err;
        signalPassFailure();
        return;
      }
      prof = *resolved;
    }

    // 定位 Cube / VPU 引擎参数
    const aether::midend::ComputeUnitSpec *cubeEng = &prof.compute;
    const aether::midend::ComputeUnitSpec *vpuEng = nullptr;
    for (const auto &eng : prof.engines) {
      if (eng.engineKind == aether::midend::EngineKind::SystolicCube)
        cubeEng = &eng;
      else if (eng.engineKind == aether::midend::EngineKind::Vector && !vpuEng)
        vpuEng = &eng;
    }
    int64_t vpuVecBits = (vpuEng && vpuEng->vectorBits > 0) ? vpuEng->vectorBits
                         : (prof.compute.vectorBits > 0 ? prof.compute.vectorBits : 256);
    int64_t vpuCount = (vpuEng && vpuEng->count > 0) ? vpuEng->count : 1;
    std::string vpuId = vpuEng ? vpuEng->id : "npu_vpu_default";

    // 若函数含 L0 符号上界属性，提取默认动态维回退上界
    int64_t defaultDynDim = 16;
    if (auto symDict = funcOp->getAttrOfType<DictionaryAttr>("aether.sym_upper_bounds")) {
      for (auto named : symDict) {
        if (auto ia = dyn_cast<IntegerAttr>(named.getValue()))
          defaultDynDim = std::max<int64_t>(defaultDynDim, ia.getInt());
      }
    }

    // 读取静态内存规划元信息（SRAM/DDR 分配与溢出字节）
    int64_t sramWsBytes = 0, ddrWsBytes = 0, totalWsBytes = 0, spilledBufs = 0;
    bool fitsSram = true;
    if (auto a = funcOp->getAttrOfType<IntegerAttr>("aether.sram_workspace_bytes"))
      sramWsBytes = a.getInt();
    if (auto a = funcOp->getAttrOfType<IntegerAttr>("aether.ddr_workspace_bytes"))
      ddrWsBytes = a.getInt();
    if (auto a = funcOp->getAttrOfType<IntegerAttr>("aether.workspace_bytes"))
      totalWsBytes = a.getInt();
    if (auto a = funcOp->getAttrOfType<IntegerAttr>("aether.spilled_buffer_count"))
      spilledBufs = a.getInt();
    if (auto a = funcOp->getAttrOfType<BoolAttr>("aether.workspace_fits_sram"))
      fitsSram = a.getValue();
    if (sramWsBytes == 0 && totalWsBytes > 0 && ddrWsBytes == 0)
      sramWsBytes = totalWsBytes;

    bool usePingPong = enablePingPong && prof.compute.supportsAsyncDMA;
    auto defaultTile = prof.deriveMatmulTileSizes(4);

    llvm::json::Array cmds;
    int64_t nextCmdId = 0;
    int64_t nextEventId = 1;

    int64_t dmaLoadCmds = 0, dmaStoreCmds = 0, dmaCopyCmds = 0;
    int64_t cubeGemmCmds = 0, vpuCmds = 0, barrierCmds = 0, nocCmds = 0;
    int64_t totalDmaBytes = 0, totalCubeFlops = 0, totalVpuOps = 0, totalNocBytes = 0;
    int64_t clusterCores = std::max<int64_t>(1, numCores);
    int64_t shardedGemmCount = 0;

    // 跨阶段同步：跟踪当前阶段未收敛的事件，在阶段切换时发射 SYNC_BARRIER
    SmallVector<int64_t> pendingStageEvents;
    int64_t lastBarrierEvent = 0;
    int64_t opIndex = 0;

    auto emitBarrier = [&](StringRef reason) -> int64_t {
      if (pendingStageEvents.empty())
        return lastBarrierEvent;
      llvm::json::Array waits;
      for (int64_t ev : pendingStageEvents)
        waits.push_back(ev);
      int64_t sig = nextEventId++;
      llvm::json::Object obj;
      obj["id"] = nextCmdId++;
      obj["opcode"] = "SYNC_BARRIER";
      obj["engine"] = "CTRL";
      obj["reason"] = reason.str();
      obj["wait_events"] = std::move(waits);
      obj["signal_event"] = sig;
      cmds.push_back(std::move(obj));
      barrierCmds++;
      pendingStageEvents.clear();
      lastBarrierEvent = sig;
      return sig;
    };

    // 按前序遍历函数内所有计算/搬运算子
    funcOp.walk([&](Operation *op) {
      // 1) 收缩算子：Matmul / BatchMatmul / (M, K, N) Broadcast-FMA Generic
      bool isMatmul = isa<linalg::MatmulOp>(op);
      bool isBatchMatmul = isa<linalg::BatchMatmulOp>(op);
      bool isContractGen = false;
      if (auto g = dyn_cast<linalg::GenericOp>(op))
        isContractGen = is2DContractionGeneric(g);

      if (isMatmul || isBatchMatmul || isContractGen) {
        auto linalgOp = cast<linalg::LinalgOp>(op);
        if (!isa<MemRefType>(linalgOp.getDpsInputs()[0].getType()))
          return;
        auto aTy = cast<MemRefType>(linalgOp.getDpsInputs()[0].getType());
        auto bTy = cast<MemRefType>(linalgOp.getDpsInputs()[1].getType());

        int64_t eb = elemByteWidth(aTy.getElementType());
        Value aVal = linalgOp.getDpsInputs()[0];
        Value bVal = linalgOp.getDpsInputs()[1];
        Value cVal = linalgOp.getDpsInits()[0];

        int64_t batchTrips = 1;
        unsigned mAxis = isBatchMatmul ? 1 : 0;
        unsigned kAxisA = isBatchMatmul ? 2 : 1;
        unsigned kAxisB = isBatchMatmul ? 1 : 0;
        unsigned nAxisB = isBatchMatmul ? 2 : 1;
        if (isBatchMatmul)
          batchTrips = aTy.isDynamicDim(0) ? 1 : std::max<int64_t>(1, aTy.getDimSize(0));

        // 依据外层 scf.for 精确恢复 (M_full, N_full, K_full) 与 (Tm, Tn, Tk)
        auto loops = collectEnclosingLoops(op);
        int64_t mFull = aTy.isDynamicDim(mAxis) ? defaultTile[0] : aTy.getDimSize(mAxis);
        int64_t kFull = aTy.isDynamicDim(kAxisA) ? defaultTile[2] : aTy.getDimSize(kAxisA);
        int64_t nFull = bTy.isDynamicDim(nAxisB) ? defaultTile[1] : bTy.getDimSize(nAxisB);
        int64_t tm = std::min(mFull, defaultTile[0]);
        int64_t tn = std::min(nFull, defaultTile[1]);
        int64_t tk = std::min(kFull, defaultTile[2]);

        bool mappedM = false, mappedN = false, mappedK = false;
        SmallVector<LoopInfo> unmappedLoops;
        for (auto &li : loops) {
          Value iv = li.loopOp.getInductionVar();
          if (!mappedM && (subviewOffsetUsesValue(aVal, mAxis, iv) || subviewOffsetUsesValue(cVal, mAxis, iv))) {
            mFull = li.ub - li.lb;
            tm = std::min(mFull, li.step);
            mappedM = true;
          } else if (!mappedN && (subviewOffsetUsesValue(bVal, nAxisB, iv) || subviewOffsetUsesValue(cVal, nAxisB, iv))) {
            nFull = li.ub - li.lb;
            tn = std::min(nFull, li.step);
            mappedN = true;
          } else if (!mappedK && (subviewOffsetUsesValue(aVal, kAxisA, iv) || subviewOffsetUsesValue(bVal, kAxisB, iv))) {
            kFull = li.ub - li.lb;
            tk = std::min(kFull, li.step);
            mappedK = true;
          } else {
            unmappedLoops.push_back(li);
          }
        }
        // 未映射的外层循环（如 head 循环 / batch 循环）计入 batchTrips
        for (const auto &li : unmappedLoops)
          batchTrips *= li.trips;

        // 限制 tile 大小以确保双缓冲或单缓冲可装入目标 SRAM
        int64_t sramCap = prof.fastMem.capacityBytes > 0 ? prof.fastMem.capacityBytes : 262144;
        int64_t mTiles = std::max<int64_t>(1, (mFull + tm - 1) / tm);
        int64_t nTiles = std::max<int64_t>(1, (nFull + tn - 1) / tn);
        int64_t kTiles = std::max<int64_t>(1, (kFull + tk - 1) / tk);
        // 多核集群 TP/EP 切分：沿 N/Batch 维均分到 clusterCores 个 NPU 核
        if (clusterCores > 1) {
          if (nTiles >= clusterCores) {
            nFull = std::max<int64_t>(1, (nFull + clusterCores - 1) / clusterCores);
            tn = std::min(tn, nFull);
            nTiles = std::max<int64_t>(1, (nFull + tn - 1) / tn);
          } else if (batchTrips >= clusterCores) {
            batchTrips = std::max<int64_t>(1, (batchTrips + clusterCores - 1) / clusterCores);
          } else {
            kFull = std::max<int64_t>(1, (kFull + clusterCores - 1) / clusterCores);
            tk = std::min(tk, kFull);
            kTiles = std::max<int64_t>(1, (kFull + tk - 1) / tk);
          }
        }
        int64_t totalTiles = batchTrips * mTiles * nTiles * kTiles;

        // 阶段前屏障，确保上游 VPU/GEMM 写完输入张量
        int64_t stageStartEv = emitBarrier("pre_gemm");
        int64_t curOpIdx = opIndex++;

        // 若总 tile 数超过 maxUnrolledTiles，保留外层 repeat_count 以保持 JSON 轻量且周期 100% 精确
        int64_t repeatFactor = 1;
        int64_t emitBatches = batchTrips;
        int64_t emitMTiles = mTiles;
        int64_t emitNTiles = nTiles;
        if (totalTiles > maxUnrolledTiles) {
          int64_t perMN = std::max<int64_t>(1, kTiles);
          int64_t maxMN = std::max<int64_t>(1, maxUnrolledTiles / perMN);
          int64_t totalMN = batchTrips * mTiles * nTiles;
          repeatFactor = std::max<int64_t>(1, (totalMN + maxMN - 1) / maxMN);
          emitBatches = 1;
          emitMTiles = 1;
          emitNTiles = std::max<int64_t>(1, totalMN / repeatFactor);
        }

        int64_t slot0Bytes = (tm * tk + tk * tn) * eb;
        bool slotPingPongFits = usePingPong && (2 * slot0Bytes <= sramCap);
        int64_t numSlots = slotPingPongFits ? 2 : 1;

        int64_t slotLastCubeEv[2] = {stageStartEv, stageStartEv};
        for (int64_t b = 0; b < emitBatches; ++b) {
          for (int64_t mt = 0; mt < emitMTiles; ++mt) {
            int64_t curM = std::min(tm, std::max<int64_t>(1, mFull - mt * tm));
            for (int64_t nt = 0; nt < emitNTiles; ++nt) {
              int64_t curN = std::min(tn, std::max<int64_t>(1, nFull - nt * tn));
              int64_t prevKCubeEv = stageStartEv;

              for (int64_t kt = 0; kt < kTiles; ++kt) {
                int64_t curK = std::min(tk, std::max<int64_t>(1, kFull - kt * tk));
                int64_t slot = kt % numSlots;
                int64_t dmaBytes = (curM * curK + curK * curN) * eb;
                int64_t gemmFlops = 2 * curM * curN * curK;

                // 1) DMA_LOAD_2D: 仅等待上次使用同一 slot 的 GEMM_TILE 完成（实现 Ping-Pong 重叠！）
                int64_t dmaEv = nextEventId++;
                {
                  llvm::json::Array waits;
                  if (slotLastCubeEv[slot] > 0)
                    waits.push_back(slotLastCubeEv[slot]);
                  llvm::json::Object cmd;
                  cmd["id"] = nextCmdId++;
                  cmd["opcode"] = "DMA_LOAD_2D";
                  cmd["engine"] = "DMA";
                  cmd["op_index"] = curOpIdx;
                  cmd["tile_coord"] = llvm::json::Array{mt, nt, kt};
                  cmd["slot"] = slot;
                  cmd["src_tier"] = prof.mainMem.name.empty() ? "ddr" : prof.mainMem.name;
                  cmd["dst_tier"] = prof.fastMem.name.empty() ? "sram" : prof.fastMem.name;
                  cmd["sram_offset"] = slot * slot0Bytes;
                  cmd["bytes"] = dmaBytes;
                  cmd["repeat_count"] = repeatFactor;
                  cmd["wait_events"] = std::move(waits);
                  cmd["signal_event"] = dmaEv;
                  cmds.push_back(std::move(cmd));
                  dmaLoadCmds += repeatFactor;
                  totalDmaBytes += dmaBytes * repeatFactor;
                }

                // 2) GEMM_TILE: 等待本 tile DMA_LOAD 完成 + 上一 K-tile 同输出累加完成
                int64_t cubeEv = nextEventId++;
                {
                  llvm::json::Array waits;
                  waits.push_back(dmaEv);
                  if (kt > 0 && prevKCubeEv > 0)
                    waits.push_back(prevKCubeEv);
                  llvm::json::Object cmd;
                  cmd["id"] = nextCmdId++;
                  cmd["opcode"] = "GEMM_TILE";
                  cmd["engine"] = "CUBE";
                  cmd["op_index"] = curOpIdx;
                  cmd["tile_coord"] = llvm::json::Array{mt, nt, kt};
                  cmd["slot"] = slot;
                  cmd["m"] = curM;
                  cmd["n"] = curN;
                  cmd["k"] = curK;
                  cmd["flops"] = gemmFlops;
                  cmd["repeat_count"] = repeatFactor;
                  cmd["wait_events"] = std::move(waits);
                  cmd["signal_event"] = cubeEv;
                  cmds.push_back(std::move(cmd));
                  cubeGemmCmds += repeatFactor;
                  totalCubeFlops += gemmFlops * repeatFactor;
                }

                slotLastCubeEv[slot] = cubeEv;
                prevKCubeEv = cubeEv;
              }

              // 3) DMA_STORE_2D: 将累加完的 C[curM, curN] 写回输出层（片上未溢出则走 SRAM，溢出走 DDR）
              int64_t storeBytes = curM * curN * eb;
              int64_t storeEv = nextEventId++;
              {
                llvm::json::Array waits;
                if (prevKCubeEv > 0)
                  waits.push_back(prevKCubeEv);
                llvm::json::Object cmd;
                cmd["id"] = nextCmdId++;
                cmd["opcode"] = "DMA_STORE_2D";
                cmd["engine"] = "DMA";
                cmd["op_index"] = curOpIdx;
                cmd["tile_coord"] = llvm::json::Array{mt, nt, kTiles};
                cmd["src_tier"] = prof.fastMem.name.empty() ? "sram" : prof.fastMem.name;
                cmd["dst_tier"] = (ddrWsBytes > 0)
                                      ? (prof.mainMem.name.empty() ? "ddr" : prof.mainMem.name)
                                      : (prof.fastMem.name.empty() ? "sram" : prof.fastMem.name);
                cmd["bytes"] = storeBytes;
                cmd["repeat_count"] = repeatFactor;
                cmd["wait_events"] = std::move(waits);
                cmd["signal_event"] = storeEv;
                cmds.push_back(std::move(cmd));
                dmaStoreCmds += repeatFactor;
                totalDmaBytes += storeBytes * repeatFactor;
              }
              pendingStageEvents.push_back(storeEv);
            }
          }
        }
        shardedGemmCount++;
        // 对单卡冻结图进行多核 TP 集群扩展探索时，每完成一组 Column+Row 并行投影后发射片上 NoC AllReduce
        if (clusterCores > 1 && (shardedGemmCount % 2 == 0)) {
          int64_t arWait = emitBarrier("pre_tp_allreduce");
          int64_t arSig = nextEventId++;
          int64_t arBytes = mFull * nFull * eb;
          llvm::json::Array waits;
          if (arWait > 0) waits.push_back(arWait);
          llvm::json::Object cmd;
          cmd["id"] = nextCmdId++;
          cmd["opcode"] = "NOC_ALLREDUCE";
          cmd["engine"] = "NOC";
          cmd["op_index"] = opIndex++;
          cmd["lanes"] = clusterCores;
          cmd["topology"] = nocTopology.getValue();
          cmd["reduce_op"] = "sum";
          cmd["bytes"] = arBytes;
          cmd["repeat_count"] = 1;
          cmd["wait_events"] = std::move(waits);
          cmd["signal_event"] = arSig;
          cmds.push_back(std::move(cmd));
          nocCmds++;
          totalNocBytes += arBytes;
          pendingStageEvents.push_back(arSig);
        }
        return;
      }

      // 2) 显式前端多卡集合通信锚点 -> NOC_ALLREDUCE / NOC_ALLGATHER / NOC_ALLTOALL
      if (auto gen = dyn_cast<linalg::GenericOp>(op)) {
        if (auto collKind = gen->getAttrOfType<StringAttr>("aether.collective_kind")) {
          int64_t lanes = clusterCores;
          if (auto la = gen->getAttrOfType<IntegerAttr>("aether.collective_lanes"))
            lanes = std::max<int64_t>(lanes, la.getInt());
          int64_t cBytes = 0;
          if (auto ba = gen->getAttrOfType<IntegerAttr>("aether.collective_bytes"))
            cBytes = ba.getInt();
          std::string opcode = "NOC_ALLREDUCE";
          if (collKind.getValue() == "all_gather") opcode = "NOC_ALLGATHER";
          else if (collKind.getValue() == "all_to_all") opcode = "NOC_ALLTOALL";

          int64_t waitEv = emitBarrier("pre_noc_collective");
          int64_t sigEv = nextEventId++;
          llvm::json::Array waits;
          if (waitEv > 0) waits.push_back(waitEv);
          llvm::json::Object cmd;
          cmd["id"] = nextCmdId++;
          cmd["opcode"] = opcode;
          cmd["engine"] = "NOC";
          cmd["op_index"] = opIndex++;
          cmd["lanes"] = std::max<int64_t>(2, lanes);
          cmd["topology"] = nocTopology.getValue();
          cmd["bytes"] = cBytes;
          cmd["repeat_count"] = 1;
          cmd["wait_events"] = std::move(waits);
          cmd["signal_event"] = sigEv;
          cmds.push_back(std::move(cmd));
          nocCmds++;
          totalNocBytes += cBytes;
          pendingStageEvents.push_back(sigEv);
          return;
        }
      }

      // 2b) 非收缩向量/规约算子 -> VPU_OP
      if (auto gen = dyn_cast<linalg::GenericOp>(op)) {
        if (gen.getNumDpsInits() == 0 || !isa<MemRefType>(gen.getDpsInits()[0].getType()))
          return;
        auto outTy = cast<MemRefType>(gen.getDpsInits()[0].getType());
        int64_t elems = estimateMemRefElems(outTy, defaultDynDim);
        int64_t eb = elemByteWidth(outTy.getElementType());
        auto loops = collectEnclosingLoops(op);
        int64_t trips = 1;
        for (const auto &li : loops)
          trips *= li.trips;

        int64_t bodyOps = countGenericBodyOps(gen);
        int64_t shardElems = std::max<int64_t>(1, (elems + clusterCores - 1) / clusterCores);
        int64_t opsCount = shardElems * bodyOps * trips;
        int64_t readBytes = 0;
        for (Value inp : gen.getDpsInputs()) {
          if (auto mt = dyn_cast<MemRefType>(inp.getType()))
            readBytes += estimateMemRefElems(mt, defaultDynDim) * elemByteWidth(mt.getElementType()) * trips;
        }
        int64_t writeBytes = elems * eb * trips;
        std::string vpuKind = classifyVpuKernel(gen);

        int64_t waitEv = emitBarrier("pre_vpu");
        int64_t sigEv = nextEventId++;
        llvm::json::Array waits;
        if (waitEv > 0)
          waits.push_back(waitEv);
        llvm::json::Object cmd;
        cmd["id"] = nextCmdId++;
        cmd["opcode"] = "VPU_OP";
        cmd["kernel"] = vpuKind;
        cmd["engine"] = "VPU";
        cmd["op_index"] = opIndex++;
        cmd["elements"] = elems * trips;
        cmd["vpu_ops"] = opsCount;
        cmd["read_bytes"] = readBytes;
        cmd["write_bytes"] = writeBytes;
        cmd["repeat_count"] = 1;
        cmd["wait_events"] = std::move(waits);
        cmd["signal_event"] = sigEv;
        cmds.push_back(std::move(cmd));
        vpuCmds++;
        totalVpuOps += opsCount;
        pendingStageEvents.push_back(sigEv);
        return;
      }

      // 3) 显式 memref.copy -> DMA_COPY
      if (auto copyOp = dyn_cast<memref::CopyOp>(op)) {
        auto srcTy = dyn_cast<MemRefType>(copyOp.getSource().getType());
        if (!srcTy)
          return;
        auto loops = collectEnclosingLoops(op);
        int64_t trips = 1;
        for (const auto &li : loops)
          trips *= li.trips;
        int64_t bytes = estimateMemRefElems(srcTy, defaultDynDim) * elemByteWidth(srcTy.getElementType()) * trips;

        int64_t waitEv = emitBarrier("pre_dma_copy");
        int64_t sigEv = nextEventId++;
        llvm::json::Array waits;
        if (waitEv > 0)
          waits.push_back(waitEv);
        llvm::json::Object cmd;
        cmd["id"] = nextCmdId++;
        cmd["opcode"] = "DMA_COPY";
        cmd["engine"] = "DMA";
        cmd["op_index"] = opIndex++;
        cmd["src_tier"] = prof.mainMem.name.empty() ? "ddr" : prof.mainMem.name;
        cmd["dst_tier"] = prof.fastMem.name.empty() ? "sram" : prof.fastMem.name;
        cmd["bytes"] = bytes;
        cmd["repeat_count"] = 1;
        cmd["wait_events"] = std::move(waits);
        cmd["signal_event"] = sigEv;
        cmds.push_back(std::move(cmd));
        dmaCopyCmds++;
        totalDmaBytes += bytes;
        pendingStageEvents.push_back(sigEv);
      }
    });

    // 末尾全局收敛屏障
    emitBarrier("epilogue_sync");

    int64_t totalDmaCmds = dmaLoadCmds + dmaStoreCmds + dmaCopyCmds;
    int64_t totalCmdsLogical = totalDmaCmds + cubeGemmCmds + vpuCmds + nocCmds + barrierCmds;

    // 1) 在 func.func 上写入标准 NPU 命令流遥测属性（供 MLIR FileCheck / 下游工具读取）
    OpBuilder b(funcOp.getContext());
    funcOp->setAttr("aether.npu_target_id", b.getStringAttr(prof.targetId));
    funcOp->setAttr("aether.npu_pingpong_enabled", b.getBoolAttr(usePingPong));
    funcOp->setAttr("aether.npu_cmd_count", b.getI64IntegerAttr(totalCmdsLogical));
    funcOp->setAttr("aether.npu_dma_cmds", b.getI64IntegerAttr(totalDmaCmds));
    funcOp->setAttr("aether.npu_cube_cmds", b.getI64IntegerAttr(cubeGemmCmds));
    funcOp->setAttr("aether.npu_vpu_cmds", b.getI64IntegerAttr(vpuCmds));
    funcOp->setAttr("aether.npu_noc_cmds", b.getI64IntegerAttr(nocCmds));
    funcOp->setAttr("aether.npu_cluster_cores", b.getI64IntegerAttr(clusterCores));
    funcOp->setAttr("aether.npu_total_noc_bytes", b.getI64IntegerAttr(totalNocBytes));
    funcOp->setAttr("aether.npu_barrier_cmds", b.getI64IntegerAttr(barrierCmds));
    funcOp->setAttr("aether.npu_total_dma_bytes", b.getI64IntegerAttr(totalDmaBytes));
    funcOp->setAttr("aether.npu_total_cube_flops", b.getI64IntegerAttr(totalCubeFlops));

    // 2) 若指定了 output-json，则写出规范化 NPU Command Stream JSON 文件
    if (!outputJson.empty()) {
      llvm::json::Object targetObj;
      targetObj["target_id"] = prof.targetId;
      targetObj["cube_engine_id"] = cubeEng->id;
      targetObj["cube_count"] = std::max<int64_t>(1, cubeEng->count);
      targetObj["mac_m"] = std::max<int64_t>(1, cubeEng->macM);
      targetObj["mac_n"] = std::max<int64_t>(1, cubeEng->macN);
      targetObj["mac_k"] = std::max<int64_t>(1, cubeEng->macK);
      targetObj["vpu_engine_id"] = vpuId;
      targetObj["vpu_vector_bits"] = vpuVecBits;
      targetObj["vpu_count"] = vpuCount;
      targetObj["sram_tier"] = prof.fastMem.name;
      targetObj["sram_capacity_bytes"] = prof.fastMem.capacityBytes;
      targetObj["sram_read_bw_gbs"] = prof.fastMem.readBandwidthGBs > 0 ? prof.fastMem.readBandwidthGBs : 512.0;
      targetObj["sram_write_bw_gbs"] = prof.fastMem.writeBandwidthGBs > 0 ? prof.fastMem.writeBandwidthGBs : 512.0;
      targetObj["sram_latency_cycles"] = std::max<int64_t>(1, prof.fastMem.latencyCycles);
      targetObj["ddr_tier"] = prof.mainMem.name;
      targetObj["ddr_read_bw_gbs"] = prof.mainMem.readBandwidthGBs > 0 ? prof.mainMem.readBandwidthGBs : 64.0;
      targetObj["ddr_write_bw_gbs"] = prof.mainMem.writeBandwidthGBs > 0 ? prof.mainMem.writeBandwidthGBs : 64.0;
      targetObj["ddr_latency_cycles"] = std::max<int64_t>(1, prof.mainMem.latencyCycles);
      targetObj["supports_async_dma"] = prof.compute.supportsAsyncDMA;
      targetObj["cluster_cores"] = clusterCores;
      targetObj["noc_bw_gbs"] = nocBandwidthGBs.getValue();
      targetObj["noc_latency_cycles"] = std::max<int64_t>(1, nocLatencyCycles.getValue());
      targetObj["noc_topology"] = nocTopology.getValue();

      llvm::json::Object memObj;
      memObj["sram_workspace_bytes"] = sramWsBytes;
      memObj["ddr_workspace_bytes"] = ddrWsBytes;
      memObj["workspace_bytes"] = totalWsBytes;
      memObj["fits_sram"] = fitsSram;
      memObj["spilled_buffers"] = spilledBufs;

      llvm::json::Object sumObj;
      sumObj["total_cmds"] = totalCmdsLogical;
      sumObj["emitted_entries"] = static_cast<int64_t>(cmds.size());
      sumObj["dma_load_cmds"] = dmaLoadCmds;
      sumObj["dma_store_cmds"] = dmaStoreCmds;
      sumObj["dma_copy_cmds"] = dmaCopyCmds;
      sumObj["cube_gemm_cmds"] = cubeGemmCmds;
      sumObj["vpu_cmds"] = vpuCmds;
      sumObj["noc_cmds"] = nocCmds;
      sumObj["total_noc_bytes"] = totalNocBytes;
      sumObj["barrier_cmds"] = barrierCmds;
      sumObj["total_dma_bytes"] = totalDmaBytes;
      sumObj["total_cube_flops"] = totalCubeFlops;
      sumObj["total_vpu_ops"] = totalVpuOps;

      llvm::json::Object root;
      root["schema_version"] = "aether.npu.cmdstream.v1";
      root["func_name"] = funcOp.getName().str();
      root["pingpong_enabled"] = usePingPong;
      root["target"] = std::move(targetObj);
      root["memory_plan"] = std::move(memObj);
      root["summary"] = std::move(sumObj);
      root["commands"] = std::move(cmds);

      std::error_code ec;
      llvm::raw_fd_ostream os(outputJson, ec);
      if (ec) {
        funcOp.emitError() << "Failed to open output-json '" << outputJson << "': " << ec.message();
        signalPassFailure();
        return;
      }
      os << llvm::formatv("{0:2}", llvm::json::Value(std::move(root))) << "\n";
      os.flush();
    }
  }
};

} // namespace

namespace aether {
namespace backends {
namespace npu {

#define GEN_PASS_REGISTRATION
#include "aether/Backends/NPU/Passes.h.inc"

void registerNPUBackendPasses() {
  registerAetherBackendNPUPasses();
}

} // namespace npu
} // namespace backends
} // namespace aether
