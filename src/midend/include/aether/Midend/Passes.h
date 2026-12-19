#ifndef AETHER_MIDEND_PASSES_H
#define AETHER_MIDEND_PASSES_H

#include "mlir/Pass/Pass.h"

namespace aether {
namespace midend {

#define GEN_PASS_DECL
#include "aether/Midend/Passes.h.inc"

/// 注册全部硬件参数化中端 Pass（AetherToLinalg / Fuse / Schedule / Tile / StaticMemoryPlan / DMAStaging）。
void registerMidendPasses();

} // namespace midend
} // namespace aether

#endif // AETHER_MIDEND_PASSES_H
