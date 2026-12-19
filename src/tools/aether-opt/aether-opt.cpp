#include "aether/Dialect/Aether/AetherDialect.h"
#include "aether/Dialect/AetherR/AetherRDialect.h"
#include "aether/Dialect/AetherSH/AetherSHDialect.h"
#include "aether/Midend/Passes.h"
#include "aether/Transforms/Passes.h"
#ifdef AETHER_ENABLE_BACKEND_RISCV
#include "aether/Backends/RISCV/Passes.h"
#endif
#ifdef AETHER_ENABLE_BACKEND_NPU
#include "aether/Backends/NPU/Passes.h"
#endif
#ifdef AETHER_ENABLE_BACKEND_CUDA
#include "aether/Backends/CUDA/Passes.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#endif

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/TilingInterfaceImpl.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"
#include "mlir/Transforms/Passes.h"

int main(int argc, char **argv) {
  mlir::registerCanonicalizerPass();
  mlir::registerCSEPass();
  aether::registerFrontendPasses();
  aether::midend::registerMidendPasses();
#ifdef AETHER_ENABLE_BACKEND_RISCV
  aether::backends::riscv::registerRISCVBackendPasses();
#endif
#ifdef AETHER_ENABLE_BACKEND_NPU
  aether::backends::npu::registerNPUBackendPasses();
#endif
#ifdef AETHER_ENABLE_BACKEND_CUDA
  aether::backends::cuda::registerCUDABackendPasses();
#endif

  mlir::DialectRegistry registry;
  registry.insert<aether::sh::AetherSHDialect,
                  aether::AetherDialect,
                  aether::r::AetherRDialect,
                  mlir::affine::AffineDialect,
                  mlir::arith::ArithDialect,
                  mlir::bufferization::BufferizationDialect,
                  mlir::func::FuncDialect,
                  mlir::linalg::LinalgDialect,
                  mlir::math::MathDialect,
                  mlir::memref::MemRefDialect,
                  mlir::scf::SCFDialect,
                  mlir::tensor::TensorDialect>();
#ifdef AETHER_ENABLE_BACKEND_CUDA
  registry.insert<mlir::gpu::GPUDialect, mlir::LLVM::LLVMDialect>();
#endif
  mlir::linalg::registerTilingInterfaceExternalModels(registry);

  return mlir::asMainReturnCode(
      mlir::MlirOptMain(argc, argv, "Aether Compiler (Frontend + Midend + Pluggable Backends) MLIR Optimizer\n", registry));
}
