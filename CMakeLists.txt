cmake_minimum_required(VERSION 3.22)
project(AetherFrontend VERSION 0.1.0 LANGUAGES CXX C)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# ==============================================================================
# 1. 自动探测 libmlir-19-dev 安装路径（允许用户通过 -DMLIR_DIR 显式覆盖）
# ==============================================================================
if(NOT DEFINED MLIR_DIR AND EXISTS "/usr/lib/llvm-19/lib/cmake/mlir/MLIRConfig.cmake")
  set(MLIR_DIR "/usr/lib/llvm-19/lib/cmake/mlir" CACHE PATH "Path to MLIRConfig.cmake")
endif()
if(NOT DEFINED LLVM_DIR AND EXISTS "/usr/lib/llvm-19/lib/cmake/llvm/LLVMConfig.cmake")
  set(LLVM_DIR "/usr/lib/llvm-19/lib/cmake/llvm" CACHE PATH "Path to LLVMConfig.cmake")
endif()

find_package(MLIR REQUIRED CONFIG)
message(STATUS "AetherFrontend: Using MLIRConfig.cmake in: ${MLIR_DIR}")
message(STATUS "AetherFrontend: Using LLVMConfig.cmake in: ${LLVM_DIR}")

list(APPEND CMAKE_MODULE_PATH "${MLIR_CMAKE_DIR}")
list(APPEND CMAKE_MODULE_PATH "${LLVM_CMAKE_DIR}")
include(TableGen)
include(AddLLVM)
include(AddMLIR)
include(HandleLLVMOptions)

include_directories(${LLVM_INCLUDE_DIRS} ${MLIR_INCLUDE_DIRS})
include_directories(${PROJECT_SOURCE_DIR}/compiler/include)
include_directories(${PROJECT_BINARY_DIR}/compiler/include)
add_definitions(${LLVM_DEFINITIONS})

# ==============================================================================
# 1.5 可插拔后端编译开关（中端 libAetherMidend 零依赖任何具体后端）
# ==============================================================================
option(AETHER_ENABLE_BACKEND_RISCV "Enable RISC-V / RVV 1.0 backend MLIR passes" ON)
option(AETHER_ENABLE_BACKEND_NPU "Enable NPU Command Stream backend MLIR passes" ON)
option(AETHER_ENABLE_BACKEND_CUDA "Enable NVIDIA CUDA / NVPTX GPU backend MLIR passes" ON)
message(STATUS "AetherCompiler: AETHER_ENABLE_BACKEND_RISCV=${AETHER_ENABLE_BACKEND_RISCV}")
message(STATUS "AetherCompiler: AETHER_ENABLE_BACKEND_NPU=${AETHER_ENABLE_BACKEND_NPU}")
message(STATUS "AetherCompiler: AETHER_ENABLE_BACKEND_CUDA=${AETHER_ENABLE_BACKEND_CUDA}")

# ==============================================================================
# 2. 编译 C++ MLIR 前端核心 (L0 AetherSH -> L1 Aether/Contract -> L2 AetherR -> L3 Transforms)
# ==============================================================================
add_subdirectory(compiler)
add_subdirectory(runtime)

# ==============================================================================
# 3. 可选编译 nanobind Python 扩展 (L4 aether._core)
# ==============================================================================
option(AETHER_BUILD_PYTHON "Build nanobind Python bindings (aether._core)" ON)
if(AETHER_BUILD_PYTHON)
  find_package(Python 3.10 COMPONENTS Interpreter Development.Module REQUIRED)
  execute_process(
    COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
    OUTPUT_STRIP_TRAILING_WHITESPACE
    OUTPUT_VARIABLE nanobind_ROOT
    RESULT_VARIABLE _nb_res
  )
  if(NOT _nb_res EQUAL 0)
    message(FATAL_ERROR "nanobind not found in ${Python_EXECUTABLE}. Run: pip install nanobind")
  endif()
  find_package(nanobind CONFIG REQUIRED)
  add_subdirectory(bindings)
endif()

# ==============================================================================
# 4. 启用 CTest 自动化验证 (aether-contract-test + MLIR FileCheck 套件)
# ==============================================================================
enable_testing()
add_subdirectory(tests)
