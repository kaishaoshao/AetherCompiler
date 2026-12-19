add_mlir_dialect_library(AetherSHDialect
  AetherSHDialect.cpp

  DEPENDS
  AetherSHIncGen

  LINK_LIBS PUBLIC
  MLIRIR
  MLIRSupport
)
