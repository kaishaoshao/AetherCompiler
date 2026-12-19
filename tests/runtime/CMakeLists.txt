add_library(aether_mock_kernel SHARED mock_kernel.c)
target_compile_options(aether_mock_kernel PRIVATE -Wall -Wextra -std=c99 -fno-sanitize=all)

add_executable(aether-runtime-test test_aether_runtime_c.c)
target_compile_options(aether-runtime-test PRIVATE -Wall -Wextra -std=c99)
target_link_libraries(aether-runtime-test PRIVATE aether_rt m)

add_executable(aether-serving-test test_aether_serving_c.c)
target_compile_options(aether-serving-test PRIVATE -Wall -Wextra -std=c99)
target_link_libraries(aether-serving-test PRIVATE aether_rt m)
