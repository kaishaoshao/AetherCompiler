#include "aether/Conversion/Passes.h"
#include "aether/Dialect/Aether/AetherDialect.h"
#include "aether/Dialect/AetherR/AetherRDialect.h"
#include "aether/Dialect/AetherSH/AetherSHDialect.h"
#include "aether/Transforms/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"
#include "mlir/Transforms/Passes.h"

int main(int argc, char **argv) {
  mlir::registerCanonicalizerPass();
  mlir::registerCSEPass();
  aether::registerFrontendPasses();
  aether::conversion::registerConversionPasses();

  mlir::DialectRegistry registry;
  registry.insert<aether::sh::AetherSHDialect,
                  aether::AetherDialect,
                  aether::r::AetherRDialect,
                  mlir::arith::ArithDialect,
                  mlir::func::FuncDialect,
                  mlir::linalg::LinalgDialect,
                  mlir::math::MathDialect,
                  mlir::tensor::TensorDialect>();

  return mlir::asMainReturnCode(
      mlir::MlirOptMain(argc, argv, "Aether Frontend & Reference Lowering MLIR Optimizer\n", registry));
}
