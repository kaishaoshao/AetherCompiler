add_mlir_library(AetherMidend
  TargetSpec.cpp
  AetherToLinalg.cpp
  AetherToLinalgElementwise.cpp
  AetherToLinalgMatmulQuant.cpp
  AetherToLinalgAttentionNorm.cpp
  AetherToLinalgControlFlow.cpp
  AetherLinalgFuse.cpp
  AetherScheduleMinPeak.cpp
  AetherLinalgTile.cpp
  AetherStaticMemoryPlan.cpp
  AetherDMAStaging.cpp

  DEPENDS
  AetherMidendPassIncGen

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
