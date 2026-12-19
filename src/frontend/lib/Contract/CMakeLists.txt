add_mlir_library(AetherContract
  Bytecode.cpp

  LINK_LIBS PUBLIC
  AetherDialect
  MLIRBytecodeReader
  MLIRBytecodeWriter
  MLIRIR
  MLIRParser
  MLIRSupport
)
