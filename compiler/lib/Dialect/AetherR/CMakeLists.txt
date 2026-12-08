add_mlir_dialect_library(AetherRDialect
  AetherRDialect.cpp

  DEPENDS
  AetherRIncGen

  LINK_LIBS PUBLIC
  AetherDialect
  AetherSHDialect
  MLIRIR
  MLIRSideEffectInterfaces
  MLIRSupport
)
