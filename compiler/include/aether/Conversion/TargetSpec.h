//===----------------------------------------------------------------------===//
// Hardware-Agnostic Midend Target Abstraction (`TargetProfile`)
//
// 设计原则（Zero ISA Lock-In）：
//   - 所有中端调度 Pass（Linalg Tiling、Static Memory Planning、SRAM 容量检查）
//     只依赖本头文件的声明式硬件抽象（ComputeUnitSpec + MemorySpaceSpec），
//     绝不硬编码任何特定 RISC-V 或未知 NPU 的指令集细节。
//   - 未来自研 NPU 硬件参数定型后，只需新增一个 TargetProfile 配置项（或通过
//     命令行/JSON 传入自定义容量与对齐），即可直接复用全部中端优化流水线。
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

/// 存储层次抽象（L1 Cache / NPU 片上 SRAM / Host DDR / HBM）。
struct MemorySpaceSpec {
  std::string name;
  int64_t spaceId = 0;          // MLIR memref memory space ID (0 = default/DDR, 1 = on-chip SRAM)
  int64_t capacityBytes = 0;    // 0 = unbounded / main memory
  int64_t alignmentBytes = 64;  // 向量加载或 DMA Burst 最小对齐字节数
  double bandwidthGBs = 0.0;
};

/// 计算单元抽象（标量 / RVV 向量 / NPU 脉动矩阵核）。
struct ComputeUnitSpec {
  std::string kind;             // "scalar" | "vector" | "systolic_cube"
  int64_t vectorBits = 0;       // e.g., 256 (RVV VLEN=256), 512, 0
  int64_t macM = 8;             // 原生矩阵微核粒度 M
  int64_t macN = 8;             // 原生矩阵微核粒度 N
  int64_t macK = 8;             // 原生矩阵微核粒度 K
  bool supportsAsyncDMA = false;// True -> 为双缓冲留出 2x 片上 SRAM 预算
};

/// 完整硬件无关中端目标画像。
struct TargetProfile {
  std::string targetId;
  ComputeUnitSpec compute;
  MemorySpaceSpec fastMem;      // L1 Cache 或 NPU 片上 SRAM
  MemorySpaceSpec mainMem;      // DDR / HBM
  bool preferStaticWorkspace = true;

  /// 纯解析式 Matmul/BatchMatmul 分块求解器：
  /// 仅依据 (compute.macM/N/K, supportsAsyncDMA, fastMem.capacityBytes) 自动推导
  /// 满足片上工作集约束且贴合微核粒度的 (M_tile, N_tile, K_tile)。
  std::array<int64_t, 3> deriveMatmulTileSizes(int64_t elemBytes = 4) const;

  /// 按名称解析内置目标画像（"rv64gc", "rv64gcv-v256", "generic-npu-sram256k", "generic-npu-sram2m"）。
  static std::optional<TargetProfile> fromName(llvm::StringRef name);

  /// 列出所有内置目标名称（用于错误诊断提示）。
  static llvm::SmallVector<std::string> listPresetNames();
};

} // namespace conversion
} // namespace aether

#endif // AETHER_CONVERSION_TARGETSPEC_H
