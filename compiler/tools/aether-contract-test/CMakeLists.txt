add_llvm_executable(aether-contract-test
  aether_contract_test.cpp
)

llvm_update_compile_flags(aether-contract-test)
target_link_libraries(aether-contract-test PRIVATE
  AetherSHDialect
  AetherDialect
  AetherRDialect
  AetherContract
  AetherTransforms
  MLIRIR
  MLIRPass
  MLIRTransforms
)
