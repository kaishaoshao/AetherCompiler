#ifndef AETHER_BACKENDS_NPU_PASSES_H
#define AETHER_BACKENDS_NPU_PASSES_H

#include "mlir/Pass/Pass.h"

namespace aether {
namespace backends {
namespace npu {

#define GEN_PASS_DECL
#include "aether/Backends/NPU/Passes.h.inc"

/// 注册 NPU 命令流后端专属 Pass（如 --aether-emit-npu-cmdstream）。
void registerNPUBackendPasses();

} // namespace npu
} // namespace backends
} // namespace aether

#endif // AETHER_BACKENDS_NPU_PASSES_H
