add_mlir_library(AetherBackendRISCV
  AetherOutlineMicrokernel.cpp

  DEPENDS
  AetherBackendRISCVPassIncGen

  LINK_LIBS PUBLIC
  AetherMidend
  MLIRFuncDialect
  MLIRLinalgDialect
  MLIRMemRefDialect
  MLIRIR
  MLIRPass
  MLIRTransforms
  MLIRSupport
)
