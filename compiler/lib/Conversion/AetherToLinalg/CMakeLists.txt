add_mlir_library(AetherToLinalg
  TargetSpec.cpp
  AetherToLinalg.cpp
  AetherLinalgFuse.cpp
  AetherScheduleMinPeak.cpp
  AetherLinalgTile.cpp
  AetherStaticMemoryPlan.cpp
  AetherDMAStaging.cpp
  AetherEmitNPUCmdStream.cpp
  AetherOutlineMicrokernel.cpp

  DEPENDS
  AetherConversionPassIncGen

  LINK_LIBS PUBLIC
  AetherDialect
  AetherSHDialect
  MLIRAffineDialect
  MLIRArithDialect
  MLIRBufferizationDialect
  MLIRFuncDialect
  MLIRLinalgDialect
  MLIRLinalgTransforms
  MLIRMathDialect
  MLIRMemRefDialect
  MLIRSCFDialect
  MLIRSCFTransforms
  MLIRTensorDialect
  MLIRTilingInterface
  MLIRIR
  MLIRPass
  MLIRTransforms
  MLIRSupport
)
