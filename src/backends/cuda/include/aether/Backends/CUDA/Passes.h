#ifndef AETHER_BACKENDS_CUDA_PASSES_H
#define AETHER_BACKENDS_CUDA_PASSES_H

#include "mlir/Pass/Pass.h"

namespace aether {
namespace backends {
namespace cuda {

#define GEN_PASS_DECL
#include "aether/Backends/CUDA/Passes.h.inc"

/// 注册 NVIDIA CUDA / NVPTX 后端专属 Pass（`--aether-outline-cuda-kernels`）。
void registerCUDABackendPasses();

} // namespace cuda
} // namespace backends
} // namespace aether

#endif // AETHER_BACKENDS_CUDA_PASSES_H
