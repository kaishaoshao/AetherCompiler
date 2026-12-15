add_mlir_library(AetherToLinalg
  AetherToLinalg.cpp
  AetherLinalgTile.cpp

  DEPENDS
  AetherConversionPassIncGen

  LINK_LIBS PUBLIC
  AetherDialect
  AetherSHDialect
  MLIRAffineDialect
  MLIRArithDialect
  MLIRFuncDialect
  MLIRLinalgDialect
  MLIRLinalgTransforms
  MLIRMathDialect
  MLIRSCFDialect
  MLIRSCFTransforms
  MLIRTensorDialect
  MLIRTilingInterface
  MLIRIR
  MLIRPass
  MLIRTransforms
  MLIRSupport
)
