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
  AetherMidend
  MLIROptLib
  MLIRIR
  MLIRPass
  MLIRTransforms
)

if(AETHER_ENABLE_BACKEND_RISCV)
  target_link_libraries(aether-opt PRIVATE AetherBackendRISCV)
  target_compile_definitions(aether-opt PRIVATE AETHER_ENABLE_BACKEND_RISCV=1)
endif()

if(AETHER_ENABLE_BACKEND_NPU)
  target_link_libraries(aether-opt PRIVATE AetherBackendNPU)
  target_compile_definitions(aether-opt PRIVATE AETHER_ENABLE_BACKEND_NPU=1)
endif()

if(AETHER_ENABLE_BACKEND_CUDA)
  target_link_libraries(aether-opt PRIVATE AetherBackendCUDA)
  target_compile_definitions(aether-opt PRIVATE AETHER_ENABLE_BACKEND_CUDA=1)
endif()
