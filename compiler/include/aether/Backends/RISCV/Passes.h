#ifndef AETHER_BACKENDS_RISCV_PASSES_H
#define AETHER_BACKENDS_RISCV_PASSES_H

#include "mlir/Pass/Pass.h"

namespace aether {
namespace backends {
namespace riscv {

#define GEN_PASS_DECL
#include "aether/Backends/RISCV/Passes.h.inc"

/// 注册 RISC-V / RVV 1.0 后端专属 Pass（如 --aether-outline-rvv-microkernel）。
void registerRISCVBackendPasses();

} // namespace riscv
} // namespace backends
} // namespace aether

#endif // AETHER_BACKENDS_RISCV_PASSES_H
