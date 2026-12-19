# AetherCompiler Commercial C99 Runtime (`libaether_rt.a`) + CLI Tools
set(AETHER_RT_SOURCES
  lib/Core/aether_runtime.c
  lib/Core/aether_weights.c
  lib/Serving/aether_serving.c
  lib/Serving/aether_llm_engine.c
  lib/NPU/aether_npu_iss.c
)

add_library(aether_rt STATIC ${AETHER_RT_SOURCES})
target_include_directories(aether_rt PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(aether_rt PRIVATE -Wall -Wextra -std=c99)
target_link_libraries(aether_rt PUBLIC ${CMAKE_DL_LIBS})

add_library(aether_rt_shared SHARED ${AETHER_RT_SOURCES})
target_include_directories(aether_rt_shared PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(aether_rt_shared PRIVATE -Wall -Wextra -std=c99 -fno-sanitize=all)
target_link_libraries(aether_rt_shared PUBLIC ${CMAKE_DL_LIBS} m)

add_executable(aether-run cli/aether_run.c)
target_compile_options(aether-run PRIVATE -Wall -Wextra -std=c99)
target_link_libraries(aether-run PRIVATE aether_rt)

add_executable(aether-serve cli/aether_serve.c)
target_compile_options(aether-serve PRIVATE -Wall -Wextra -std=c99)
target_link_libraries(aether-serve PRIVATE aether_rt m)

add_executable(aether-npu-iss cli/aether_npu_iss_cli.c)
target_compile_options(aether-npu-iss PRIVATE -Wall -Wextra -std=c99)
target_link_libraries(aether-npu-iss PRIVATE aether_rt m)
