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
//     （`wait_events` / `signal_event`），供 `src/backends/npu/sim/npu_sim.py` 执行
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
#include <array>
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

struct NpuEmitState {
  aether::midend::TargetProfile prof;
  const aether::midend::ComputeUnitSpec *cubeEng = nullptr;
  int64_t vpuVecBits = 256;
  int64_t vpuCount = 1;
  std::string vpuId = "npu_vpu_default";

  int64_t defaultDynDim = 16;
  int64_t sramWsBytes = 0, ddrWsBytes = 0, totalWsBytes = 0, spilledBufs = 0;
  bool fitsSram = true;
  bool usePingPong = true;
  std::array<int64_t, 3> defaultTile = {64, 64, 64};

  int64_t clusterCores = 1;
  int64_t maxUnrolledTiles = 64;
  std::string nocTopology = "ring";
  double nocBandwidthGBs = 128.0;
  int64_t nocLatencyCycles = 16;

  llvm::json::Array cmds;
  int64_t nextCmdId = 0;
  int64_t nextEventId = 1;
  int64_t dmaLoadCmds = 0, dmaStoreCmds = 0, dmaCopyCmds = 0;
  int64_t cubeGemmCmds = 0, vpuCmds = 0, barrierCmds = 0, nocCmds = 0;
  int64_t totalDmaBytes = 0, totalCubeFlops = 0, totalVpuOps = 0, totalNocBytes = 0;
  int64_t shardedGemmCount = 0;
  int64_t lastBarrierEvent = 0;
  int64_t opIndex = 0;
  SmallVector<int64_t> pendingStageEvents;

  int64_t emitBarrier(StringRef reason) {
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
  }

  std::string mainMemName() const { return prof.mainMem.name.empty() ? "ddr" : prof.mainMem.name; }
  std::string fastMemName() const { return prof.fastMem.name.empty() ? "sram" : prof.fastMem.name; }
};

struct ContractionDims {
  int64_t mFull = 1, nFull = 1, kFull = 1;
  int64_t tm = 1, tn = 1, tk = 1;
  int64_t batchTrips = 1;
  int64_t eb = 4;
};

static void extractFuncPlanMetadata(func::FuncOp funcOp, NpuEmitState &st) {
  st.cubeEng = &st.prof.compute;
  const aether::midend::ComputeUnitSpec *vpuEng = nullptr;
  for (const auto &eng : st.prof.engines) {
    if (eng.engineKind == aether::midend::EngineKind::SystolicCube)
      st.cubeEng = &eng;
    else if (eng.engineKind == aether::midend::EngineKind::Vector && !vpuEng)
      vpuEng = &eng;
  }
  st.vpuVecBits = (vpuEng && vpuEng->vectorBits > 0) ? vpuEng->vectorBits
                  : (st.prof.compute.vectorBits > 0 ? st.prof.compute.vectorBits : 256);
  st.vpuCount = (vpuEng && vpuEng->count > 0) ? vpuEng->count : 1;
  st.vpuId = vpuEng ? vpuEng->id : "npu_vpu_default";

  if (auto symDict = funcOp->getAttrOfType<DictionaryAttr>("aether.sym_upper_bounds")) {
    for (auto named : symDict) {
      if (auto ia = dyn_cast<IntegerAttr>(named.getValue()))
        st.defaultDynDim = std::max<int64_t>(st.defaultDynDim, ia.getInt());
    }
  }
  if (auto a = funcOp->getAttrOfType<IntegerAttr>("aether.sram_workspace_bytes"))
    st.sramWsBytes = a.getInt();
  if (auto a = funcOp->getAttrOfType<IntegerAttr>("aether.ddr_workspace_bytes"))
    st.ddrWsBytes = a.getInt();
  if (auto a = funcOp->getAttrOfType<IntegerAttr>("aether.workspace_bytes"))
    st.totalWsBytes = a.getInt();
  if (auto a = funcOp->getAttrOfType<IntegerAttr>("aether.spilled_buffer_count"))
    st.spilledBufs = a.getInt();
  if (auto a = funcOp->getAttrOfType<BoolAttr>("aether.workspace_fits_sram"))
    st.fitsSram = a.getValue();
  if (st.sramWsBytes == 0 && st.totalWsBytes > 0 && st.ddrWsBytes == 0)
    st.sramWsBytes = st.totalWsBytes;
}

static ContractionDims recoverContractionDims(linalg::LinalgOp linalgOp, bool isBatchMatmul,
                                              const NpuEmitState &st) {
  auto aTy = cast<MemRefType>(linalgOp.getDpsInputs()[0].getType());
  auto bTy = cast<MemRefType>(linalgOp.getDpsInputs()[1].getType());
  Value aVal = linalgOp.getDpsInputs()[0];
  Value bVal = linalgOp.getDpsInputs()[1];
  Value cVal = linalgOp.getDpsInits()[0];

  ContractionDims d;
  d.eb = elemByteWidth(aTy.getElementType());
  unsigned mAxis = isBatchMatmul ? 1 : 0;
  unsigned kAxisA = isBatchMatmul ? 2 : 1;
  unsigned kAxisB = isBatchMatmul ? 1 : 0;
  unsigned nAxisB = isBatchMatmul ? 2 : 1;
  if (isBatchMatmul)
    d.batchTrips = aTy.isDynamicDim(0) ? 1 : std::max<int64_t>(1, aTy.getDimSize(0));

  d.mFull = aTy.isDynamicDim(mAxis) ? st.defaultTile[0] : aTy.getDimSize(mAxis);
  d.kFull = aTy.isDynamicDim(kAxisA) ? st.defaultTile[2] : aTy.getDimSize(kAxisA);
  d.nFull = bTy.isDynamicDim(nAxisB) ? st.defaultTile[1] : bTy.getDimSize(nAxisB);
  d.tm = std::min(d.mFull, st.defaultTile[0]);
  d.tn = std::min(d.nFull, st.defaultTile[1]);
  d.tk = std::min(d.kFull, st.defaultTile[2]);

  bool mappedM = false, mappedN = false, mappedK = false;
  for (auto &li : collectEnclosingLoops(linalgOp)) {
    Value iv = li.loopOp.getInductionVar();
    if (!mappedM && (subviewOffsetUsesValue(aVal, mAxis, iv) || subviewOffsetUsesValue(cVal, mAxis, iv))) {
      d.mFull = li.ub - li.lb;
      d.tm = std::min(d.mFull, li.step);
      mappedM = true;
    } else if (!mappedN && (subviewOffsetUsesValue(bVal, nAxisB, iv) || subviewOffsetUsesValue(cVal, nAxisB, iv))) {
      d.nFull = li.ub - li.lb;
      d.tn = std::min(d.nFull, li.step);
      mappedN = true;
    } else if (!mappedK && (subviewOffsetUsesValue(aVal, kAxisA, iv) || subviewOffsetUsesValue(bVal, kAxisB, iv))) {
      d.kFull = li.ub - li.lb;
      d.tk = std::min(d.kFull, li.step);
      mappedK = true;
    } else {
      d.batchTrips *= li.trips;
    }
  }
  return d;
}

static void emitGemmTileSchedule(const ContractionDims &d, int64_t mTiles, int64_t nTiles,
                                 int64_t kTiles, NpuEmitState &st) {
  int64_t totalTiles = d.batchTrips * mTiles * nTiles * kTiles;
  int64_t stageStartEv = st.emitBarrier("pre_gemm");
  int64_t curOpIdx = st.opIndex++;

  int64_t repeatFactor = 1, emitBatches = d.batchTrips, emitMTiles = mTiles, emitNTiles = nTiles;
  if (totalTiles > st.maxUnrolledTiles) {
    int64_t maxMN = std::max<int64_t>(1, st.maxUnrolledTiles / std::max<int64_t>(1, kTiles));
    int64_t totalMN = d.batchTrips * mTiles * nTiles;
    repeatFactor = std::max<int64_t>(1, (totalMN + maxMN - 1) / maxMN);
    emitBatches = 1;
    emitMTiles = 1;
    emitNTiles = std::max<int64_t>(1, totalMN / repeatFactor);
  }

  int64_t sramCap = st.prof.fastMem.capacityBytes > 0 ? st.prof.fastMem.capacityBytes : 262144;
  int64_t slot0Bytes = (d.tm * d.tk + d.tk * d.tn) * d.eb;
  int64_t numSlots = (st.usePingPong && (2 * slot0Bytes <= sramCap)) ? 2 : 1;
  std::string mainTier = st.mainMemName();
  std::string fastTier = st.fastMemName();
  std::string storeDst = (st.ddrWsBytes > 0) ? mainTier : fastTier;

  int64_t slotLastCubeEv[2] = {stageStartEv, stageStartEv};
  for (int64_t b = 0; b < emitBatches; ++b) {
    for (int64_t mt = 0; mt < emitMTiles; ++mt) {
      int64_t curM = std::min(d.tm, std::max<int64_t>(1, d.mFull - mt * d.tm));
      for (int64_t nt = 0; nt < emitNTiles; ++nt) {
        int64_t curN = std::min(d.tn, std::max<int64_t>(1, d.nFull - nt * d.tn));
        int64_t prevKCubeEv = stageStartEv;
        for (int64_t kt = 0; kt < kTiles; ++kt) {
          int64_t curK = std::min(d.tk, std::max<int64_t>(1, d.kFull - kt * d.tk));
          int64_t slot = kt % numSlots;
          int64_t dmaBytes = (curM * curK + curK * curN) * d.eb;
          int64_t gemmFlops = 2 * curM * curN * curK;

          int64_t dmaEv = st.nextEventId++;
          llvm::json::Array dmaWaits;
          if (slotLastCubeEv[slot] > 0) dmaWaits.push_back(slotLastCubeEv[slot]);
          st.cmds.push_back(llvm::json::Object{
              {"id", st.nextCmdId++}, {"opcode", "DMA_LOAD_2D"}, {"engine", "DMA"},
              {"op_index", curOpIdx}, {"tile_coord", llvm::json::Array{mt, nt, kt}},
              {"slot", slot}, {"src_tier", mainTier}, {"dst_tier", fastTier},
              {"sram_offset", slot * slot0Bytes}, {"bytes", dmaBytes},
              {"repeat_count", repeatFactor}, {"wait_events", std::move(dmaWaits)},
              {"signal_event", dmaEv}});
          st.dmaLoadCmds += repeatFactor;
          st.totalDmaBytes += dmaBytes * repeatFactor;

          int64_t cubeEv = st.nextEventId++;
          llvm::json::Array cubeWaits{dmaEv};
          if (kt > 0 && prevKCubeEv > 0) cubeWaits.push_back(prevKCubeEv);
          st.cmds.push_back(llvm::json::Object{
              {"id", st.nextCmdId++}, {"opcode", "GEMM_TILE"}, {"engine", "CUBE"},
              {"op_index", curOpIdx}, {"tile_coord", llvm::json::Array{mt, nt, kt}},
              {"slot", slot}, {"m", curM}, {"n", curN}, {"k", curK},
              {"flops", gemmFlops}, {"repeat_count", repeatFactor},
              {"wait_events", std::move(cubeWaits)}, {"signal_event", cubeEv}});
          st.cubeGemmCmds += repeatFactor;
          st.totalCubeFlops += gemmFlops * repeatFactor;

          slotLastCubeEv[slot] = cubeEv;
          prevKCubeEv = cubeEv;
        }
        int64_t storeBytes = curM * curN * d.eb;
        int64_t storeEv = st.nextEventId++;
        llvm::json::Array stWaits;
        if (prevKCubeEv > 0) stWaits.push_back(prevKCubeEv);
        st.cmds.push_back(llvm::json::Object{
            {"id", st.nextCmdId++}, {"opcode", "DMA_STORE_2D"}, {"engine", "DMA"},
            {"op_index", curOpIdx}, {"tile_coord", llvm::json::Array{mt, nt, kTiles}},
            {"src_tier", fastTier}, {"dst_tier", storeDst}, {"bytes", storeBytes},
            {"repeat_count", repeatFactor}, {"wait_events", std::move(stWaits)},
            {"signal_event", storeEv}});
        st.dmaStoreCmds += repeatFactor;
        st.totalDmaBytes += storeBytes * repeatFactor;
        st.pendingStageEvents.push_back(storeEv);
      }
    }
  }
}

static void emitContractionOp(linalg::LinalgOp linalgOp, bool isBatchMatmul, NpuEmitState &st) {
  if (!isa<MemRefType>(linalgOp.getDpsInputs()[0].getType()))
    return;
  ContractionDims d = recoverContractionDims(linalgOp, isBatchMatmul, st);
  int64_t mTiles = std::max<int64_t>(1, (d.mFull + d.tm - 1) / d.tm);
  int64_t nTiles = std::max<int64_t>(1, (d.nFull + d.tn - 1) / d.tn);
  int64_t kTiles = std::max<int64_t>(1, (d.kFull + d.tk - 1) / d.tk);

  if (st.clusterCores > 1) {
    if (nTiles >= st.clusterCores) {
      d.nFull = std::max<int64_t>(1, (d.nFull + st.clusterCores - 1) / st.clusterCores);
      d.tn = std::min(d.tn, d.nFull);
      nTiles = std::max<int64_t>(1, (d.nFull + d.tn - 1) / d.tn);
    } else if (d.batchTrips >= st.clusterCores) {
      d.batchTrips = std::max<int64_t>(1, (d.batchTrips + st.clusterCores - 1) / st.clusterCores);
    } else {
      d.kFull = std::max<int64_t>(1, (d.kFull + st.clusterCores - 1) / st.clusterCores);
      d.tk = std::min(d.tk, d.kFull);
      kTiles = std::max<int64_t>(1, (d.kFull + d.tk - 1) / d.tk);
    }
  }

  emitGemmTileSchedule(d, mTiles, nTiles, kTiles, st);
  st.shardedGemmCount++;
  if (st.clusterCores > 1 && (st.shardedGemmCount % 2 == 0)) {
    int64_t arWait = st.emitBarrier("pre_tp_allreduce");
    int64_t arSig = st.nextEventId++;
    int64_t arBytes = d.mFull * d.nFull * d.eb;
    llvm::json::Array waits;
    if (arWait > 0) waits.push_back(arWait);
    st.cmds.push_back(llvm::json::Object{
        {"id", st.nextCmdId++}, {"opcode", "NOC_ALLREDUCE"}, {"engine", "NOC"},
        {"op_index", st.opIndex++}, {"lanes", st.clusterCores},
        {"topology", st.nocTopology}, {"reduce_op", "sum"}, {"bytes", arBytes},
        {"repeat_count", 1}, {"wait_events", std::move(waits)}, {"signal_event", arSig}});
    st.nocCmds++;
    st.totalNocBytes += arBytes;
    st.pendingStageEvents.push_back(arSig);
  }
}

static void emitCollectiveOrVpuOp(linalg::GenericOp gen, NpuEmitState &st) {
  if (auto collKind = gen->getAttrOfType<StringAttr>("aether.collective_kind")) {
    int64_t lanes = st.clusterCores;
    if (auto la = gen->getAttrOfType<IntegerAttr>("aether.collective_lanes"))
      lanes = std::max<int64_t>(lanes, la.getInt());
    int64_t cBytes = 0;
    if (auto ba = gen->getAttrOfType<IntegerAttr>("aether.collective_bytes"))
      cBytes = ba.getInt();
    std::string opcode = "NOC_ALLREDUCE";
    if (collKind.getValue() == "all_gather") opcode = "NOC_ALLGATHER";
    else if (collKind.getValue() == "all_to_all") opcode = "NOC_ALLTOALL";

    int64_t waitEv = st.emitBarrier("pre_noc_collective");
    int64_t sigEv = st.nextEventId++;
    llvm::json::Array waits;
    if (waitEv > 0) waits.push_back(waitEv);
    st.cmds.push_back(llvm::json::Object{
        {"id", st.nextCmdId++}, {"opcode", opcode}, {"engine", "NOC"},
        {"op_index", st.opIndex++}, {"lanes", std::max<int64_t>(2, lanes)},
        {"topology", st.nocTopology}, {"bytes", cBytes}, {"repeat_count", 1},
        {"wait_events", std::move(waits)}, {"signal_event", sigEv}});
    st.nocCmds++;
    st.totalNocBytes += cBytes;
    st.pendingStageEvents.push_back(sigEv);
    return;
  }

  if (gen.getNumDpsInits() == 0 || !isa<MemRefType>(gen.getDpsInits()[0].getType()))
    return;
  auto outTy = cast<MemRefType>(gen.getDpsInits()[0].getType());
  int64_t elems = estimateMemRefElems(outTy, st.defaultDynDim);
  int64_t eb = elemByteWidth(outTy.getElementType());
  int64_t trips = 1;
  for (const auto &li : collectEnclosingLoops(gen))
    trips *= li.trips;

  int64_t bodyOps = countGenericBodyOps(gen);
  int64_t shardElems = std::max<int64_t>(1, (elems + st.clusterCores - 1) / st.clusterCores);
  int64_t opsCount = shardElems * bodyOps * trips;
  int64_t readBytes = 0;
  for (Value inp : gen.getDpsInputs()) {
    if (auto mt = dyn_cast<MemRefType>(inp.getType()))
      readBytes += estimateMemRefElems(mt, st.defaultDynDim) * elemByteWidth(mt.getElementType()) * trips;
  }
  int64_t writeBytes = elems * eb * trips;
  std::string vpuKind = classifyVpuKernel(gen);

  int64_t waitEv = st.emitBarrier("pre_vpu");
  int64_t sigEv = st.nextEventId++;
  llvm::json::Array waits;
  if (waitEv > 0) waits.push_back(waitEv);
  st.cmds.push_back(llvm::json::Object{
      {"id", st.nextCmdId++}, {"opcode", "VPU_OP"}, {"kernel", vpuKind}, {"engine", "VPU"},
      {"op_index", st.opIndex++}, {"elements", elems * trips}, {"vpu_ops", opsCount},
      {"read_bytes", readBytes}, {"write_bytes", writeBytes}, {"repeat_count", 1},
      {"wait_events", std::move(waits)}, {"signal_event", sigEv}});
  st.vpuCmds++;
  st.totalVpuOps += opsCount;
  st.pendingStageEvents.push_back(sigEv);
}

static void emitDmaCopyOp(memref::CopyOp copyOp, NpuEmitState &st) {
  auto srcTy = dyn_cast<MemRefType>(copyOp.getSource().getType());
  if (!srcTy)
    return;
  int64_t trips = 1;
  for (const auto &li : collectEnclosingLoops(copyOp))
    trips *= li.trips;
  int64_t bytes = estimateMemRefElems(srcTy, st.defaultDynDim) * elemByteWidth(srcTy.getElementType()) * trips;

  int64_t waitEv = st.emitBarrier("pre_dma_copy");
  int64_t sigEv = st.nextEventId++;
  llvm::json::Array waits;
  if (waitEv > 0) waits.push_back(waitEv);
  st.cmds.push_back(llvm::json::Object{
      {"id", st.nextCmdId++}, {"opcode", "DMA_COPY"}, {"engine", "DMA"},
      {"op_index", st.opIndex++}, {"src_tier", st.mainMemName()},
      {"dst_tier", st.fastMemName()}, {"bytes", bytes}, {"repeat_count", 1},
      {"wait_events", std::move(waits)}, {"signal_event", sigEv}});
  st.dmaCopyCmds++;
  st.totalDmaBytes += bytes;
  st.pendingStageEvents.push_back(sigEv);
}

static void attachNpuTelemetryAttrs(func::FuncOp funcOp, const NpuEmitState &st,
                                    int64_t totalDmaCmds, int64_t totalCmdsLogical) {
  OpBuilder b(funcOp.getContext());
  funcOp->setAttr("aether.npu_target_id", b.getStringAttr(st.prof.targetId));
  funcOp->setAttr("aether.npu_pingpong_enabled", b.getBoolAttr(st.usePingPong));
  funcOp->setAttr("aether.npu_cmd_count", b.getI64IntegerAttr(totalCmdsLogical));
  funcOp->setAttr("aether.npu_dma_cmds", b.getI64IntegerAttr(totalDmaCmds));
  funcOp->setAttr("aether.npu_cube_cmds", b.getI64IntegerAttr(st.cubeGemmCmds));
  funcOp->setAttr("aether.npu_vpu_cmds", b.getI64IntegerAttr(st.vpuCmds));
  funcOp->setAttr("aether.npu_noc_cmds", b.getI64IntegerAttr(st.nocCmds));
  funcOp->setAttr("aether.npu_cluster_cores", b.getI64IntegerAttr(st.clusterCores));
  funcOp->setAttr("aether.npu_total_noc_bytes", b.getI64IntegerAttr(st.totalNocBytes));
  funcOp->setAttr("aether.npu_barrier_cmds", b.getI64IntegerAttr(st.barrierCmds));
  funcOp->setAttr("aether.npu_total_dma_bytes", b.getI64IntegerAttr(st.totalDmaBytes));
  funcOp->setAttr("aether.npu_total_cube_flops", b.getI64IntegerAttr(st.totalCubeFlops));
}

static LogicalResult writeNpuCmdStreamJson(func::FuncOp funcOp, NpuEmitState &st,
                                           int64_t totalCmdsLogical, StringRef outputJson) {
  llvm::json::Object targetObj;
  targetObj["target_id"] = st.prof.targetId;
  targetObj["cube_engine_id"] = st.cubeEng->id;
  targetObj["cube_count"] = std::max<int64_t>(1, st.cubeEng->count);
  targetObj["mac_m"] = std::max<int64_t>(1, st.cubeEng->macM);
  targetObj["mac_n"] = std::max<int64_t>(1, st.cubeEng->macN);
  targetObj["mac_k"] = std::max<int64_t>(1, st.cubeEng->macK);
  targetObj["vpu_engine_id"] = st.vpuId;
  targetObj["vpu_vector_bits"] = st.vpuVecBits;
  targetObj["vpu_count"] = st.vpuCount;
  targetObj["sram_tier"] = st.prof.fastMem.name;
  targetObj["sram_capacity_bytes"] = st.prof.fastMem.capacityBytes;
  targetObj["sram_read_bw_gbs"] = st.prof.fastMem.readBandwidthGBs > 0 ? st.prof.fastMem.readBandwidthGBs : 512.0;
  targetObj["sram_write_bw_gbs"] = st.prof.fastMem.writeBandwidthGBs > 0 ? st.prof.fastMem.writeBandwidthGBs : 512.0;
  targetObj["sram_latency_cycles"] = std::max<int64_t>(1, st.prof.fastMem.latencyCycles);
  targetObj["ddr_tier"] = st.prof.mainMem.name;
  targetObj["ddr_read_bw_gbs"] = st.prof.mainMem.readBandwidthGBs > 0 ? st.prof.mainMem.readBandwidthGBs : 64.0;
  targetObj["ddr_write_bw_gbs"] = st.prof.mainMem.writeBandwidthGBs > 0 ? st.prof.mainMem.writeBandwidthGBs : 64.0;
  targetObj["ddr_latency_cycles"] = std::max<int64_t>(1, st.prof.mainMem.latencyCycles);
  targetObj["supports_async_dma"] = st.prof.compute.supportsAsyncDMA;
  targetObj["cluster_cores"] = st.clusterCores;
  targetObj["noc_bw_gbs"] = st.nocBandwidthGBs;
  targetObj["noc_latency_cycles"] = std::max<int64_t>(1, st.nocLatencyCycles);
  targetObj["noc_topology"] = st.nocTopology;

  llvm::json::Object memObj{
      {"sram_workspace_bytes", st.sramWsBytes}, {"ddr_workspace_bytes", st.ddrWsBytes},
      {"workspace_bytes", st.totalWsBytes}, {"fits_sram", st.fitsSram},
      {"spilled_buffers", st.spilledBufs}};

  llvm::json::Object sumObj{
      {"total_cmds", totalCmdsLogical}, {"emitted_entries", static_cast<int64_t>(st.cmds.size())},
      {"dma_load_cmds", st.dmaLoadCmds}, {"dma_store_cmds", st.dmaStoreCmds},
      {"dma_copy_cmds", st.dmaCopyCmds}, {"cube_gemm_cmds", st.cubeGemmCmds},
      {"vpu_cmds", st.vpuCmds}, {"noc_cmds", st.nocCmds},
      {"total_noc_bytes", st.totalNocBytes}, {"barrier_cmds", st.barrierCmds},
      {"total_dma_bytes", st.totalDmaBytes}, {"total_cube_flops", st.totalCubeFlops},
      {"total_vpu_ops", st.totalVpuOps}};

  llvm::json::Object root{
      {"schema_version", "aether.npu.cmdstream.v1"},
      {"func_name", funcOp.getName().str()},
      {"pingpong_enabled", st.usePingPong},
      {"target", std::move(targetObj)},
      {"memory_plan", std::move(memObj)},
      {"summary", std::move(sumObj)},
      {"commands", std::move(st.cmds)}};

  std::error_code ec;
  llvm::raw_fd_ostream os(outputJson, ec);
  if (ec) {
    funcOp.emitError() << "Failed to open output-json '" << outputJson << "': " << ec.message();
    return failure();
  }
  os << llvm::formatv("{0:2}", llvm::json::Value(std::move(root))) << "\n";
  os.flush();
  return success();
}

struct AetherEmitNPUCmdStreamPass
    : public aether::backends::npu::impl::AetherEmitNPUCmdStreamBase<AetherEmitNPUCmdStreamPass> {
  using Base::Base;

  void runOnOperation() override {
    func::FuncOp funcOp = getOperation();
    if (funcOp.isExternal() || funcOp.getBody().empty())
      return;

    NpuEmitState st;
    st.prof = *aether::midend::TargetProfile::fromName("generic-npu-sram256k");
    if (!target.empty() || !targetJson.empty()) {
      std::string err;
      auto resolved = aether::midend::TargetProfile::resolve(target, targetJson, &err);
      if (!resolved) {
        funcOp.emitError() << err;
        signalPassFailure();
        return;
      }
      st.prof = *resolved;
    }

    extractFuncPlanMetadata(funcOp, st);
    st.usePingPong = enablePingPong && st.prof.compute.supportsAsyncDMA;
    st.defaultTile = st.prof.deriveMatmulTileSizes(4);
    st.clusterCores = std::max<int64_t>(1, numCores);
    st.maxUnrolledTiles = maxUnrolledTiles;
    st.nocTopology = nocTopology.getValue();
    st.nocBandwidthGBs = nocBandwidthGBs.getValue();
    st.nocLatencyCycles = nocLatencyCycles.getValue();

    funcOp.walk([&](Operation *op) {
      bool isMatmul = isa<linalg::MatmulOp>(op);
      bool isBatchMatmul = isa<linalg::BatchMatmulOp>(op);
      bool isContractGen = isa<linalg::GenericOp>(op) && is2DContractionGeneric(cast<linalg::GenericOp>(op));
      if (isMatmul || isBatchMatmul || isContractGen) {
        emitContractionOp(cast<linalg::LinalgOp>(op), isBatchMatmul, st);
        return;
      }
      if (auto gen = dyn_cast<linalg::GenericOp>(op)) {
        emitCollectiveOrVpuOp(gen, st);
        return;
      }
      if (auto copyOp = dyn_cast<memref::CopyOp>(op)) {
        emitDmaCopyOp(copyOp, st);
      }
    });

    st.emitBarrier("epilogue_sync");
    int64_t totalDmaCmds = st.dmaLoadCmds + st.dmaStoreCmds + st.dmaCopyCmds;
    int64_t totalCmdsLogical = totalDmaCmds + st.cubeGemmCmds + st.vpuCmds + st.nocCmds + st.barrierCmds;
    attachNpuTelemetryAttrs(funcOp, st, totalDmaCmds, totalCmdsLogical);

    if (!outputJson.empty() && failed(writeNpuCmdStreamJson(funcOp, st, totalCmdsLogical, outputJson)))
      signalPassFailure();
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
