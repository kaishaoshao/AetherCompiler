#include "aether/Conversion/TargetSpec.h"

#include <algorithm>

namespace aether {
namespace conversion {

std::array<int64_t, 3> TargetProfile::deriveMatmulTileSizes(int64_t elemBytes) const {
  int64_t tm = std::max<int64_t>(1, compute.macM);
  int64_t tn = std::max<int64_t>(1, compute.macN);
  int64_t tk = std::max<int64_t>(1, compute.macK);

  // 工作集估算：(A_tile + B_tile + C_tile) * elemBytes * (双缓冲 ? 2 : 1)
  // 留出 75% 片上容量给激活、权重预取与标量/向量寄存器，避免 L1/SRAM 抖动。
  int64_t bufFactor = compute.supportsAsyncDMA ? 2 : 1;
  int64_t budgetBytes = fastMem.capacityBytes > 0 ? (fastMem.capacityBytes / 4) : (16 * 1024);
  int64_t maxDim = (compute.kind == "systolic_cube") ? 64 : 32;

  auto workingSet = [&](int64_t m, int64_t n, int64_t k) -> int64_t {
    return (m * k + k * n + m * n) * elemBytes * bufFactor;
  };

  // 按 N -> M -> K 轮转倍增，优先拉宽向量化/脉动输出维度 N，直到逼近预算上限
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

std::optional<TargetProfile> TargetProfile::fromName(llvm::StringRef name) {
  if (name == "rv64gc" || name == "rv64gc-scalar") {
    return TargetProfile{
        "rv64gc",
        ComputeUnitSpec{"scalar", /*vectorBits=*/0, 8, 8, 8, false},
        MemorySpaceSpec{"l1_dcache", 0, 32 * 1024, 64, 32.0},
        MemorySpaceSpec{"ddr4", 0, 0, 64, 25.6},
        /*preferStaticWorkspace=*/true,
    };
  }
  if (name == "rv64gcv" || name == "rv64gcv-v256") {
    return TargetProfile{
        "rv64gcv-v256",
        ComputeUnitSpec{"vector", /*vectorBits=*/256, 8, 16, 8, false},
        MemorySpaceSpec{"l1_dcache", 0, 64 * 1024, 64, 64.0},
        MemorySpaceSpec{"ddr5", 0, 0, 64, 51.2},
        /*preferStaticWorkspace=*/true,
    };
  }
  if (name == "generic-npu-sram256k" || name == "npu-256k") {
    return TargetProfile{
        "generic-npu-sram256k",
        ComputeUnitSpec{"systolic_cube", /*vectorBits=*/512, 16, 16, 16, true},
        MemorySpaceSpec{"onchip_sram", 1, 256 * 1024, 128, 512.0},
        MemorySpaceSpec{"hbm", 0, 0, 128, 256.0},
        /*preferStaticWorkspace=*/true,
    };
  }
  if (name == "generic-npu-sram2m" || name == "npu-2m") {
    return TargetProfile{
        "generic-npu-sram2m",
        ComputeUnitSpec{"systolic_cube", /*vectorBits=*/1024, 32, 32, 16, true},
        MemorySpaceSpec{"onchip_sram", 1, 2 * 1024 * 1024, 256, 2048.0},
        MemorySpaceSpec{"hbm3", 0, 0, 256, 1200.0},
        /*preferStaticWorkspace=*/true,
    };
  }
  return std::nullopt;
}

llvm::SmallVector<std::string> TargetProfile::listPresetNames() {
  return {"rv64gc", "rv64gcv-v256", "generic-npu-sram256k", "generic-npu-sram2m"};
}

} // namespace conversion
} // namespace aether
