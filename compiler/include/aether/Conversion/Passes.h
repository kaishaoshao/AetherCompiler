#ifndef AETHER_CONVERSION_PASSES_H
#define AETHER_CONVERSION_PASSES_H

#include "mlir/Pass/Pass.h"

namespace aether {
namespace conversion {

#define GEN_PASS_DECL
#include "aether/Conversion/Passes.h.inc"

/// 注册全部独立隔离的参考中后端 Conversion Pass（如 `--aether-to-linalg`）。
void registerConversionPasses();

} // namespace conversion
} // namespace aether

#endif // AETHER_CONVERSION_PASSES_H
