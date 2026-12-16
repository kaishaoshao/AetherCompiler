add_mlir_library(AetherBackendRISCV
  AetherOutlineMicrokernel.cpp

  DEPENDS
  AetherBackendRISCVPassIncGen

  LINK_LIBS PUBLIC
  AetherMidend
  MLIRFuncDialect
  MLIRLinalgDialect
  MLIRMemRefDialect
  MLIRSCFDialect
  MLIRIR
  MLIRPass
  MLIRTransforms
  MLIRSupport
)
