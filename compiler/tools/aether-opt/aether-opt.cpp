#include "aether/Dialect/Aether/AetherDialect.h"
#include "aether/Dialect/AetherR/AetherRDialect.h"
#include "aether/Dialect/AetherSH/AetherSHDialect.h"
#include "aether/Transforms/Passes.h"

#include "mlir/IR/DialectRegistry.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"
#include "mlir/Transforms/Passes.h"

int main(int argc, char **argv) {
  mlir::registerCanonicalizerPass();
  mlir::registerCSEPass();
  aether::registerFrontendPasses();

  mlir::DialectRegistry registry;
  registry.insert<aether::sh::AetherSHDialect,
                  aether::AetherDialect,
                  aether::r::AetherRDialect>();

  return mlir::asMainReturnCode(
      mlir::MlirOptMain(argc, argv, "Aether Frontend MLIR Optimizer\n", registry));
}
