add_mlir_library(AetherMidend
  TargetSpec.cpp
  Conversion/AetherToLinalg.cpp
  Conversion/AetherToLinalgElementwise.cpp
  Conversion/AetherToLinalgMatmulQuant.cpp
  Conversion/AetherToLinalgAttentionNorm.cpp
  Conversion/AetherToLinalgControlFlow.cpp
  Conversion/AetherToLinalgConvReduce.cpp
  Transforms/AetherLinalgFuse.cpp
  Transforms/AetherScheduleMinPeak.cpp
  Transforms/AetherLinalgTile.cpp
  Transforms/AetherStaticMemoryPlan.cpp
  Transforms/AetherDMAStaging.cpp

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
