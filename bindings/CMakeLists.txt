nanobind_add_module(_core
  STABLE_ABI
  src/aether_core.cpp
)

target_link_libraries(_core PRIVATE
  AetherSHDialect
  AetherDialect
  AetherRDialect
  AetherContract
  AetherTransforms
  MLIRIR
  MLIRPass
  MLIRTransforms
  MLIRBytecodeWriter
  MLIRBytecodeReader
)

install(TARGETS _core LIBRARY DESTINATION aether)
