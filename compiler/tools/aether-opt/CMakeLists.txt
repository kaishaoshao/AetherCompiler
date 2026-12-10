add_llvm_executable(aether-opt
  aether-opt.cpp
)

llvm_update_compile_flags(aether-opt)
target_link_libraries(aether-opt PRIVATE
  AetherSHDialect
  AetherDialect
  AetherRDialect
  AetherContract
  AetherTransforms
  AetherToLinalg
  MLIROptLib
  MLIRIR
  MLIRPass
  MLIRTransforms
)
