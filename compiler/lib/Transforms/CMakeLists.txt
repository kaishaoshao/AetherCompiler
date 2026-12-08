add_mlir_library(AetherTransforms
  LegalizeRelaxedOps.cpp
  ValidateDevices.cpp
  FrontendPipeline.cpp

  DEPENDS
  AetherTransformsPassIncGen

  LINK_LIBS PUBLIC
  AetherDialect
  AetherRDialect
  AetherSHDialect
  MLIRIR
  MLIRPass
  MLIRTransforms
  MLIRSupport
)
