add_mlir_library(AetherBackendCUDA
  AetherOutlineCUDAKernels.cpp
  CUDAPatternMatchers.cpp
  CUDAHorizontalFusion.cpp
  AetherGPUAutoCodegen.cpp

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
  MLIRGPUDialect
  MLIRLLVMDialect
  MLIRIR
  MLIRPass
  MLIRTransforms
  MLIRSupport
)
