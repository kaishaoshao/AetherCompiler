add_mlir_dialect_library(AetherDialect
  AetherDialect.cpp

  DEPENDS
  AetherIncGen

  LINK_LIBS PUBLIC
  AetherSHDialect
  MLIRIR
  MLIRSideEffectInterfaces
  MLIRSupport
)
