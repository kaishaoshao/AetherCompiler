add_mlir_library(AetherBackendCUDA
  AetherOutlineCUDAKernels.cpp
  CUDAPatternMatchers.cpp
  CUDAHorizontalFusion.cpp

  DEPENDS
  AetherBackendCUDAPassIncGen

  LINK_LIBS PUBLIC
  AetherMidend
  MLIRFuncDialect
  MLIRLinalgDialect
  MLIRMemRefDialect
  MLIRSCFDialect
  MLIRArithDialect
  MLIRMathDialect
  MLIRIR
  MLIRPass
  MLIRTransforms
  MLIRSupport
)
