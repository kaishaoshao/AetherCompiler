add_mlir_library(AetherToLinalg
  AetherToLinalg.cpp

  DEPENDS
  AetherConversionPassIncGen

  LINK_LIBS PUBLIC
  AetherDialect
  AetherSHDialect
  MLIRArithDialect
  MLIRFuncDialect
  MLIRLinalgDialect
  MLIRMathDialect
  MLIRTensorDialect
  MLIRIR
  MLIRPass
  MLIRTransforms
  MLIRSupport
)
