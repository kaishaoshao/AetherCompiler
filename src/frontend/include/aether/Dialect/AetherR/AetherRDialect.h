#ifndef AETHER_DIALECT_AETHERR_AETHERRDIALECT_H
#define AETHER_DIALECT_AETHERR_AETHERRDIALECT_H

#include "mlir/IR/Dialect.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "aether/Dialect/Aether/AetherDialect.h"

#include "aether/Dialect/AetherR/AetherRDialect.h.inc"

#define GET_OP_CLASSES
#include "aether/Dialect/AetherR/AetherROps.h.inc"

#endif // AETHER_DIALECT_AETHERR_AETHERRDIALECT_H
