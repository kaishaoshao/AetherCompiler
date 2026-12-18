# ==============================================================================
# AetherCompiler Commercial C Runtime Library (`libaether_rt.a`) + `aether-run`
# Zero Python / Zero MLIR / Zero 3rd-party runtime dependencies!
# ==============================================================================
add_library(aether_rt STATIC
  src/aether_runtime.c
  src/aether_weights.c
  src/aether_serving.c
  src/aether_npu_iss.c
  src/aether_llm_engine.c
)
target_include_directories(aether_rt PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_compile_options(aether_rt PRIVATE -Wall -Wextra -std=c99)
target_link_libraries(aether_rt PUBLIC ${CMAKE_DL_LIBS})

add_executable(aether-run
  tools/aether_run.c
)
target_compile_options(aether-run PRIVATE -Wall -Wextra -std=c99)
target_link_libraries(aether-run PRIVATE aether_rt)

# Pure-C unit test (x86_cpu dlopen + static workspace + ABI validation)
add_library(aether_mock_kernel SHARED
  tests/mock_kernel.c
)
target_compile_options(aether_mock_kernel PRIVATE -Wall -Wextra -std=c99 -fno-sanitize=all)

add_executable(aether-runtime-test
  tests/test_aether_runtime_c.c
)
target_compile_options(aether-runtime-test PRIVATE -Wall -Wextra -std=c99)
target_link_libraries(aether-runtime-test PRIVATE aether_rt m)

add_executable(aether-serve tools/aether_serve.c)
target_link_libraries(aether-serve PRIVATE aether_rt m)
target_compile_options(aether-serve PRIVATE -Wall -Wextra -std=c99)

add_executable(aether-serving-test tests/test_aether_serving_c.c)
target_link_libraries(aether-serving-test PRIVATE aether_rt m)
target_compile_options(aether-serving-test PRIVATE -Wall -Wextra -std=c99)


add_executable(aether-npu-iss tools/aether_npu_iss_cli.c)
target_link_libraries(aether-npu-iss PRIVATE aether_rt m)
target_compile_options(aether-npu-iss PRIVATE -Wall -Wextra -std=c99)

add_library(aether_rt_shared SHARED
  src/aether_runtime.c
  src/aether_weights.c
  src/aether_serving.c
  src/aether_npu_iss.c
  src/aether_llm_engine.c
)
target_include_directories(aether_rt_shared PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(aether_rt_shared PRIVATE -Wall -Wextra -std=c99 -fno-sanitize=all)
target_link_libraries(aether_rt_shared PUBLIC ${CMAKE_DL_LIBS} m)
