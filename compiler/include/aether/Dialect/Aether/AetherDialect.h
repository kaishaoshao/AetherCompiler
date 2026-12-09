#ifndef AETHER_DIALECT_AETHER_AETHERDIALECT_H
#define AETHER_DIALECT_AETHER_AETHERDIALECT_H

#include "mlir/IR/Dialect.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "aether/Dialect/AetherSH/AetherSHDialect.h"

#include "aether/Dialect/Aether/AetherDialect.h.inc"

#define GET_ATTRDEF_CLASSES
#include "aether/Dialect/Aether/AetherAttrDefs.h.inc"

#define GET_TYPEDEF_CLASSES
#include "aether/Dialect/Aether/AetherTypeDefs.h.inc"

#define GET_OP_CLASSES
#include "aether/Dialect/Aether/AetherOps.h.inc"

#endif // AETHER_DIALECT_AETHER_AETHERDIALECT_H
