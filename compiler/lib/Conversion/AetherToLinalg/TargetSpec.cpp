#include "aether/Conversion/TargetSpec.h"

#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"

#include <algorithm>

namespace aether {
namespace conversion {

static EngineKind parseEngineKind(llvm::StringRef kind) {
  if (kind == "vector" || kind == "simd_vector") return EngineKind::Vector;
  if (kind == "systolic_cube" || kind == "systolic_npu") return EngineKind::SystolicCube;
  if (kind == "fixed_asic") return EngineKind::FixedASIC;
  if (kind == "pim" || kind == "pim_engine") return EngineKind::PIM;
  return EngineKind::Scalar;
}

bool ComputeUnitSpec::canExecute(llvm::StringRef opName) const {
  if (supportedOps.empty()) return true;
  for (const auto &s : supportedOps) {
    if (s == "*" || s == "all_fallback" || s == opName) return true;
  }
  return false;
}

std::array<int64_t, 3> TargetProfile::deriveMatmulTileSizes(int64_t elemBytes) const {
  int64_t tm = std::max<int64_t>(1, compute.macM);
  int64_t tn = std::max<int64_t>(1, compute.macN);
  int64_t tk = std::max<int64_t>(1, compute.macK);

  int64_t bufFactor = compute.supportsAsyncDMA ? 2 : 1;
  int64_t budgetBytes = fastMem.capacityBytes > 0 ? (fastMem.capacityBytes / 4) : (16 * 1024);
  int64_t maxDim = (compute.engineKind == EngineKind::SystolicCube || compute.kind == "systolic_cube") ? 64 : 32;

  auto workingSet = [&](int64_t m, int64_t n, int64_t k) -> int64_t {
    return (m * k + k * n + m * n) * elemBytes * bufFactor;
  };

  bool progressed = true;
  while (progressed) {
    progressed = false;
    if (tn * 2 <= maxDim && workingSet(tm, tn * 2, tk) <= budgetBytes) {
      tn *= 2;
      progressed = true;
    }
    if (tm * 2 <= maxDim && workingSet(tm * 2, tn, tk) <= budgetBytes) {
      tm *= 2;
      progressed = true;
    }
    if (tk * 2 <= maxDim && workingSet(tm, tn, tk * 2) <= budgetBytes) {
      tk *= 2;
      progressed = true;
    }
  }
  return {tm, tn, tk};
}

const ComputeUnitSpec *TargetProfile::findBestEngineForOp(llvm::StringRef opName) const {
  const EngineKind priority[] = {
      EngineKind::PIM,
      EngineKind::FixedASIC,
      EngineKind::SystolicCube,
      EngineKind::Vector,
      EngineKind::Scalar,
  };
  for (EngineKind k : priority) {
    for (const auto &eng : engines) {
      if (eng.engineKind == k && eng.canExecute(opName))
        return &eng;
    }
  }
  return engines.empty() ? &compute : &engines.front();
}

std::optional<TargetProfile> TargetProfile::fromName(llvm::StringRef name) {
  if (name == "rv64gc" || name == "rv64gc-scalar") {
    TargetProfile p;
    p.targetId = "rv64gc";
    p.compute = ComputeUnitSpec{"rv64_core", "scalar", EngineKind::Scalar, 1, 0, 8, 8, 8, false, "l1_dcache", {"*"}};
    p.engines.push_back(p.compute);
    p.fastMem = MemorySpaceSpec{"l1_dcache", 0, 32 * 1024, 64, 32.0, 32.0, 4, true};
    p.mainMem = MemorySpaceSpec{"ddr4", 0, 0, 64, 25.6, 25.6, 120, false};
    p.memoryTiers = {p.fastMem, p.mainMem};
    p.preferStaticWorkspace = true;
    return p;
  }
  if (name == "rv64gcv" || name == "rv64gcv-v256") {
    TargetProfile p;
    p.targetId = "rv64gcv-v256";
    p.compute = ComputeUnitSpec{"rvv_v256", "vector", EngineKind::Vector, 1, 256, 8, 16, 8, false, "l1_dcache", {"*"}};
    p.engines.push_back(p.compute);
    p.engines.push_back(ComputeUnitSpec{"rv64_scalar", "scalar", EngineKind::Scalar, 1, 0, 1, 1, 1, false, "l1_dcache", {"*"}});
    p.fastMem = MemorySpaceSpec{"l1_dcache", 0, 64 * 1024, 64, 64.0, 64.0, 4, true};
    p.mainMem = MemorySpaceSpec{"ddr5", 0, 0, 64, 51.2, 51.2, 100, false};
    p.memoryTiers = {p.fastMem, p.mainMem};
    p.preferStaticWorkspace = true;
    return p;
  }
  if (name == "generic-npu-sram256k" || name == "npu-256k") {
    TargetProfile p;
    p.targetId = "generic-npu-sram256k";
    p.compute = ComputeUnitSpec{"npu_cube", "systolic_cube", EngineKind::SystolicCube, 1, 512, 16, 16, 16, true, "onchip_sram", {"linalg.matmul", "linalg.batch_matmul"}};
    p.engines.push_back(p.compute);
    p.engines.push_back(ComputeUnitSpec{"npu_vec", "vector", EngineKind::Vector, 1, 512, 1, 16, 1, true, "onchip_sram", {"linalg.generic", "linalg.fill"}});
    p.engines.push_back(ComputeUnitSpec{"npu_ctrl", "scalar", EngineKind::Scalar, 1, 0, 1, 1, 1, false, "onchip_sram", {"*"}});
    p.fastMem = MemorySpaceSpec{"onchip_sram", 1, 256 * 1024, 128, 512.0, 512.0, 2, true};
    p.mainMem = MemorySpaceSpec{"hbm", 0, 0, 128, 256.0, 256.0, 80, false};
    p.memoryTiers = {p.fastMem, p.mainMem};
    p.preferStaticWorkspace = true;
    return p;
  }
  if (name == "generic-npu-sram2m" || name == "npu-2m") {
    TargetProfile p;
    p.targetId = "generic-npu-sram2m";
    p.compute = ComputeUnitSpec{"npu_cube_xl", "systolic_cube", EngineKind::SystolicCube, 4, 1024, 32, 32, 16, true, "onchip_sram", {"linalg.matmul", "linalg.batch_matmul"}};
    p.engines.push_back(p.compute);
    p.engines.push_back(ComputeUnitSpec{"npu_norm_asic", "fixed_asic", EngineKind::FixedASIC, 1, 0, 1, 1, 1, false, "onchip_sram", {"aether.rms_norm", "aether.softmax"}});
    p.engines.push_back(ComputeUnitSpec{"npu_vec_xl", "vector", EngineKind::Vector, 4, 1024, 1, 32, 1, true, "onchip_sram", {"linalg.generic", "linalg.fill"}});
    p.engines.push_back(ComputeUnitSpec{"npu_ctrl", "scalar", EngineKind::Scalar, 1, 0, 1, 1, 1, false, "onchip_sram", {"*"}});
    p.fastMem = MemorySpaceSpec{"onchip_sram", 1, 2 * 1024 * 1024, 256, 2048.0, 2048.0, 2, true};
    p.mainMem = MemorySpaceSpec{"hbm3", 0, 0, 256, 1200.0, 1200.0, 60, false};
    p.memoryTiers = {p.fastMem, p.mainMem};
    p.preferStaticWorkspace = true;
    return p;
  }
  return std::nullopt;
}

std::optional<TargetProfile> TargetProfile::fromJsonFile(llvm::StringRef jsonPath,
                                                         std::string *errOut) {
  auto bufOrErr = llvm::MemoryBuffer::getFile(jsonPath);
  if (!bufOrErr) {
    if (errOut) *errOut = "Cannot read target JSON file: " + jsonPath.str();
    return std::nullopt;
  }
  auto parsed = llvm::json::parse(bufOrErr.get()->getBuffer());
  if (!parsed) {
    if (errOut) *errOut = "Invalid JSON in target file: " + llvm::toString(parsed.takeError());
    return std::nullopt;
  }
  const auto *root = parsed->getAsObject();
  if (!root) {
    if (errOut) *errOut = "Target JSON root must be an object";
    return std::nullopt;
  }

  TargetProfile p;
  if (auto id = root->getString("target_id")) p.targetId = id->str();
  else p.targetId = "custom-json-target";
  if (auto pref = root->getBoolean("prefer_static_workspace")) p.preferStaticWorkspace = *pref;

  auto parseMem = [](const llvm::json::Object &obj, MemorySpaceSpec def) -> MemorySpaceSpec {
    if (auto s = obj.getString("name")) def.name = s->str();
    if (auto v = obj.getInteger("space_id")) def.spaceId = *v;
    if (auto v = obj.getInteger("capacity_bytes")) def.capacityBytes = *v;
    if (auto v = obj.getInteger("alignment_bytes")) def.alignmentBytes = *v;
    if (auto v = obj.getNumber("read_bandwidth_gbs")) def.readBandwidthGBs = *v;
    if (auto v = obj.getNumber("write_bandwidth_gbs")) def.writeBandwidthGBs = *v;
    else def.writeBandwidthGBs = def.readBandwidthGBs;
    if (auto v = obj.getInteger("latency_cycles")) def.latencyCycles = *v;
    if (auto v = obj.getBoolean("is_scratchpad")) def.isScratchpad = *v;
    return def;
  };

  if (const auto *fm = root->getObject("fast_mem"))
    p.fastMem = parseMem(*fm, MemorySpaceSpec{"onchip_sram", 1, 256 * 1024, 128, 512.0, 512.0, 2, true});
  if (const auto *mm = root->getObject("main_mem"))
    p.mainMem = parseMem(*mm, MemorySpaceSpec{"ddr", 0, 0, 128, 128.0, 128.0, 80, false});

  if (const auto *tiers = root->getArray("memory_tiers")) {
    for (const auto &tv : *tiers) {
      if (const auto *to = tv.getAsObject())
        p.memoryTiers.push_back(parseMem(*to, MemorySpaceSpec{}));
    }
    if (!p.memoryTiers.empty() && p.fastMem.name.empty())
      p.fastMem = p.memoryTiers.front();
    if (p.memoryTiers.size() >= 2 && p.mainMem.name.empty())
      p.mainMem = p.memoryTiers.back();
  } else {
    p.memoryTiers = {p.fastMem, p.mainMem};
  }

  auto parseEng = [](const llvm::json::Object &obj) -> ComputeUnitSpec {
    ComputeUnitSpec e;
    if (auto s = obj.getString("id")) e.id = s->str();
    if (auto s = obj.getString("kind")) {
      e.kind = s->str();
      e.engineKind = parseEngineKind(e.kind);
    }
    if (auto v = obj.getInteger("count")) e.count = *v;
    if (auto v = obj.getInteger("vector_bits")) e.vectorBits = *v;
    if (auto v = obj.getInteger("mac_m")) e.macM = *v;
    if (auto v = obj.getInteger("mac_n")) e.macN = *v;
    if (auto v = obj.getInteger("mac_k")) e.macK = *v;
    if (auto v = obj.getBoolean("supports_async_dma")) e.supportsAsyncDMA = *v;
    if (auto s = obj.getString("local_tier")) e.localTierName = s->str();
    if (const auto *opsArr = obj.getArray("supported_ops")) {
      for (const auto &ov : *opsArr) {
        if (auto os = ov.getAsString())
          e.supportedOps.push_back(os->str());
      }
    }
    return e;
  };

  if (const auto *engs = root->getArray("engines")) {
    for (const auto &ev : *engs) {
      if (const auto *eo = ev.getAsObject())
        p.engines.push_back(parseEng(*eo));
    }
  }
  if (const auto *comp = root->getObject("compute")) {
    p.compute = parseEng(*comp);
    if (p.engines.empty()) p.engines.push_back(p.compute);
  } else if (!p.engines.empty()) {
    p.compute = p.engines.front();
  }
  return p;
}

std::optional<TargetProfile> TargetProfile::resolve(llvm::StringRef targetName,
                                                    llvm::StringRef targetJson,
                                                    std::string *errOut) {
  if (!targetJson.empty())
    return fromJsonFile(targetJson, errOut);
  if (!targetName.empty()) {
    auto res = fromName(targetName);
    if (!res && errOut)
      *errOut = "Unknown TargetProfile '" + targetName.str() +
                "' (supported: rv64gc, rv64gcv-v256, generic-npu-sram256k, generic-npu-sram2m)";
    return res;
  }
  return std::nullopt;
}

llvm::SmallVector<std::string> TargetProfile::listPresetNames() {
  return {"rv64gc", "rv64gcv-v256", "generic-npu-sram256k", "generic-npu-sram2m"};
}

} // namespace conversion
} // namespace aether
