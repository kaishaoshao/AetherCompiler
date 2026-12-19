cmake_minimum_required(VERSION 3.22)
project(AetherCompiler VERSION 0.3.0 LANGUAGES CXX C)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Unified LLVM-style output directories: build/bin/* and build/lib/*
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")

# ==============================================================================
# 1. Auto-detect libmlir-19-dev (override with -DMLIR_DIR / -DLLVM_DIR)
# ==============================================================================
if(NOT DEFINED MLIR_DIR AND EXISTS "/usr/lib/llvm-19/lib/cmake/mlir/MLIRConfig.cmake")
  set(MLIR_DIR "/usr/lib/llvm-19/lib/cmake/mlir" CACHE PATH "Path to MLIRConfig.cmake")
endif()
if(NOT DEFINED LLVM_DIR AND EXISTS "/usr/lib/llvm-19/lib/cmake/llvm/LLVMConfig.cmake")
  set(LLVM_DIR "/usr/lib/llvm-19/lib/cmake/llvm" CACHE PATH "Path to LLVMConfig.cmake")
endif()

find_package(MLIR REQUIRED CONFIG)
message(STATUS "AetherCompiler: Using MLIRConfig.cmake in: ${MLIR_DIR}")
message(STATUS "AetherCompiler: Using LLVMConfig.cmake in: ${LLVM_DIR}")

list(APPEND CMAKE_MODULE_PATH "${MLIR_CMAKE_DIR}")
list(APPEND CMAKE_MODULE_PATH "${LLVM_CMAKE_DIR}")
include(TableGen)
include(AddLLVM)
include(AddMLIR)
include(HandleLLVMOptions)

include_directories(${LLVM_INCLUDE_DIRS} ${MLIR_INCLUDE_DIRS})
include_directories(
  ${PROJECT_SOURCE_DIR}/src/frontend/include
  ${PROJECT_BINARY_DIR}/src/frontend/include
  ${PROJECT_SOURCE_DIR}/src/midend/include
  ${PROJECT_BINARY_DIR}/src/midend/include
  ${PROJECT_SOURCE_DIR}/src/backends/cuda/include
  ${PROJECT_BINARY_DIR}/src/backends/cuda/include
  ${PROJECT_SOURCE_DIR}/src/backends/riscv/include
  ${PROJECT_BINARY_DIR}/src/backends/riscv/include
  ${PROJECT_SOURCE_DIR}/src/backends/npu/include
  ${PROJECT_BINARY_DIR}/src/backends/npu/include
)
add_definitions(${LLVM_DEFINITIONS})

# ==============================================================================
# 2. Pluggable Backend Switches (Midend has ZERO backend dependencies)
# ==============================================================================
option(AETHER_ENABLE_BACKEND_RISCV "Enable RISC-V / RVV 1.0 backend MLIR passes" ON)
option(AETHER_ENABLE_BACKEND_NPU   "Enable NPU Command Stream backend MLIR passes" ON)
option(AETHER_ENABLE_BACKEND_CUDA  "Enable NVIDIA CUDA / NVPTX GPU backend MLIR passes" ON)
option(AETHER_BUILD_PYTHON         "Build nanobind Python bindings (aether._core)" ON)

message(STATUS "AetherCompiler: AETHER_ENABLE_BACKEND_RISCV=${AETHER_ENABLE_BACKEND_RISCV}")
message(STATUS "AetherCompiler: AETHER_ENABLE_BACKEND_NPU=${AETHER_ENABLE_BACKEND_NPU}")
message(STATUS "AetherCompiler: AETHER_ENABLE_BACKEND_CUDA=${AETHER_ENABLE_BACKEND_CUDA}")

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
endif()

# ==============================================================================
# 3. Pipeline-Ordered Source Tree (`src/frontend` -> `src/midend` -> `src/backends` -> `src/runtime`)
# ==============================================================================
add_subdirectory(src)

# ==============================================================================
# 4. Unified CTest Verification (`tests/mlir`, `tests/runtime`)
# ==============================================================================
enable_testing()
add_subdirectory(tests)
