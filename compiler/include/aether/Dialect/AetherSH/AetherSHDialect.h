#ifndef AETHER_DIALECT_AETHERSH_AETHERSHDIALECT_H
#define AETHER_DIALECT_AETHERSH_AETHERSHDIALECT_H

#include "mlir/IR/Dialect.h"
#include "mlir/IR/Attributes.h"
#include "mlir/Support/LogicalResult.h"

#include "aether/Dialect/AetherSH/AetherSHDialect.h.inc"

#define GET_ATTRDEF_CLASSES
#include "aether/Dialect/AetherSH/AetherSHAttrDefs.h.inc"

#endif // AETHER_DIALECT_AETHERSH_AETHERSHDIALECT_H
