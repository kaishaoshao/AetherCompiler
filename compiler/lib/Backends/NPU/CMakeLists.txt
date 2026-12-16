add_mlir_library(AetherBackendNPU
  AetherEmitNPUCmdStream.cpp

  DEPENDS
  AetherBackendNPUPassIncGen

  LINK_LIBS PUBLIC
  AetherMidend
  MLIRArithDialect
  MLIRFuncDialect
  MLIRLinalgDialect
  MLIRMemRefDialect
  MLIRSCFDialect
  MLIRIR
  MLIRPass
  MLIRTransforms
  MLIRSupport
)
