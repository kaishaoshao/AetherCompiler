#include "aether/Dialect/AetherR/AetherRDialect.h"
#include "mlir/IR/Builders.h"

#include "aether/Dialect/AetherR/AetherRDialect.cpp.inc"

#define GET_OP_CLASSES
#include "aether/Dialect/AetherR/AetherROps.cpp.inc"

using namespace aether::r;

void AetherRDialect::initialize() {
  addOperations<
#define GET_OP_LIST
#include "aether/Dialect/AetherR/AetherROps.cpp.inc"
      >();
}
