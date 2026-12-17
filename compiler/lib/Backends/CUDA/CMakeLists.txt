add_mlir_library(AetherBackendCUDA
  AetherOutlineCUDAKernels.cpp

  DEPENDS
  AetherBackendCUDAPassIncGen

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
