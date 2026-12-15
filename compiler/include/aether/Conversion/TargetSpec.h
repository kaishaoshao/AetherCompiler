//===----------------------------------------------------------------------===//
// Hardware-Agnostic Midend Target Abstraction (`TargetProfile`)
//
// 融合 `feat/learn` 的多异构引擎 + 多级非对称存储思想，以零外部依赖 C++17 +
// LLVM JSON 解析器原生实现：
//   1. `EngineKind` + `ComputeEngineSpec`：支持 Scalar / Vector / SystolicCube /
//      FixedASIC / PIM 多异构计算引擎与能力驱动路由 `findBestEngineForOp()`；
//   2. `MemorySpaceSpec` 多级存储层次：支持读写非对称带宽（HBF/Flash）、延迟、
//      对齐粒度与片上 SRAM 容量；
//   3. `TargetProfile::fromJsonFile(path)`：架构师无需改 C++ 代码，仅写一个 JSON
//      即可驱动 Tiling、Min-Peak 调度与双层 SRAM/DDR 静态内存规划。
//===----------------------------------------------------------------------===//

#ifndef AETHER_CONVERSION_TARGETSPEC_H
#define AETHER_CONVERSION_TARGETSPEC_H

#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"

#include <array>
#include <cstdint>
#include <optional>
#include <string>

namespace aether {
namespace conversion {

enum class EngineKind {
  Scalar,
  Vector,
  SystolicCube,
  FixedASIC,
  PIM,
};

/// 存储层次抽象（L1 Cache / NPU 片上 SRAM / HBM / DDR / HBF Flash / PIM）。
struct MemorySpaceSpec {
  std::string name;
  int64_t spaceId = 0;           // MLIR memref memory space ID (0 = DDR/HBM, 1 = on-chip SRAM)
  int64_t capacityBytes = 0;     // 0 = unbounded / main memory
  int64_t alignmentBytes = 64;   // 向量加载或 DMA Burst 最小对齐字节数
  double readBandwidthGBs = 0.0; // 读带宽（GB/s）
  double writeBandwidthGBs = 0.0;// 写带宽（GB/s，支持 Flash/HBF 读写非对称建模）
  int64_t latencyCycles = 1;
  bool isScratchpad = true;
};

/// 异构计算引擎抽象（标量 / RVV 向量 / 脉动矩阵核 / 固定功能 ASIC / PIM）。
struct ComputeUnitSpec {
  std::string id = "default_unit";
  std::string kind = "scalar";   // "scalar" | "vector" | "systolic_cube" | "fixed_asic" | "pim"
  EngineKind engineKind = EngineKind::Scalar;
  int64_t count = 1;
  int64_t vectorBits = 0;
  int64_t macM = 8;
  int64_t macN = 8;
  int64_t macK = 8;
  bool supportsAsyncDMA = false;
  std::string localTierName = "l1_dcache";
  llvm::SmallVector<std::string> supportedOps;

  bool canExecute(llvm::StringRef opName) const;
};

/// 完整硬件无关中端目标画像（多引擎 + 多级存储 + 外部 JSON 可扩展）。
struct TargetProfile {
  std::string targetId;
  ComputeUnitSpec compute;                     // 主计算引擎（用于 Matmul 分块求解）
  llvm::SmallVector<ComputeUnitSpec> engines;  // 异构多引擎列表
  MemorySpaceSpec fastMem;                     // 片上快存（L1 / On-chip SRAM）
  MemorySpaceSpec mainMem;                     // 片外主存（DDR / HBM）
  llvm::SmallVector<MemorySpaceSpec> memoryTiers;
  bool preferStaticWorkspace = true;

  /// 解析式 Matmul/BatchMatmul 分块求解器。
  std::array<int64_t, 3> deriveMatmulTileSizes(int64_t elemBytes = 4) const;

  /// 能力驱动异构引擎路由：PIM -> FixedASIC -> SystolicCube -> Vector -> Scalar。
  const ComputeUnitSpec *findBestEngineForOp(llvm::StringRef opName) const;

  /// 按名称解析内置目标画像。
  static std::optional<TargetProfile> fromName(llvm::StringRef name);

  /// 从外部 JSON 配置文件加载自定义目标画像（基于 LLVM 内置 llvm::json）。
  static std::optional<TargetProfile> fromJsonFile(llvm::StringRef jsonPath,
                                                   std::string *errOut = nullptr);

  /// 统一入口：优先加载 targetJson，其次匹配内置 preset 名称。
  static std::optional<TargetProfile> resolve(llvm::StringRef targetName,
                                              llvm::StringRef targetJson,
                                              std::string *errOut = nullptr);

  static llvm::SmallVector<std::string> listPresetNames();
};

} // namespace conversion
} // namespace aether

#endif // AETHER_CONVERSION_TARGETSPEC_H
