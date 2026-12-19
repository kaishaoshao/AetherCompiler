# 1.1 节：基于 `libmlir-19-dev` 的 CMake + Ninja 构建体系与 TableGen 宏

## 1. 这节课做什么

从零搭建 AetherCompiler Frontend 的 CMake + Ninja 构建骨架，打通 **Ubuntu `libmlir-19-dev` 自动探测 → TableGen 生成 `.h.inc`/`.cpp.inc` → C++17 方言静态库编译 → `nanobind` Python 扩展链接 → `CTest` 注册** 整条工程构建链：

```text
scripts/setup_mlir19.sh (安装 libmlir-19-dev + mlir-19-tools + .venv)
  ──▶ 顶层 CMakeLists.txt (自动探测 /usr/lib/llvm-19/lib/cmake/mlir)
  ──▶ src/frontend/include/.../CMakeLists.txt (mlir-tblgen 生成 *.h.inc / *.cpp.inc)
  ──▶ src/frontend/lib/.../CMakeLists.txt (按 L0 -> L1 -> L2 -> L3 严格单向编译静态库)
  ──▶ bindings/CMakeLists.txt (nanobind 编译 aether._core 扩展)
  ──▶ tests/CMakeLists.txt (注册 aether-contract-test + MLIR FileCheck 到 ctest)
```

## 2. 核心代码实现（附逐行注释）

| 文件 | 职责 |
| :--- | :--- |
| `scripts/setup_mlir19.sh` | 一键配置 LLVM 19 apt 源、安装 `libmlir-19-dev` 与初始化 `.venv`。 |
| `CMakeLists.txt` | 顶层构建入口：探测 MLIR 19、加载 LLVM/MLIR CMake 宏、编排 4 大子目录。 |
| `src/frontend/include/aether/Dialect/AetherSH/CMakeLists.txt` | 调用 `mlir_tablegen` 生成 L0 方言头文件并注册并行屏障目标。 |
| `src/frontend/lib/Dialect/AetherSH/CMakeLists.txt` | 编译静态库并声明对 TableGen 目标的显式 `DEPENDS`。 |

### A. 顶层 `CMakeLists.txt`

```cmake
cmake_minimum_required(VERSION 3.22)
project(AetherFrontend VERSION 0.1.0 LANGUAGES CXX C)

# 强制开启 C++17（LLVM/MLIR 19 最低要求 C++17），关闭 GNU 私有扩展保证跨编译器可移植；
# 同时生成 compile_commands.json 供 clangd / IDE 跳转与静态分析使用。
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# ==============================================================================
# 1. 自动探测 libmlir-19-dev 安装路径
#    关键点：用 if(NOT DEFINED ...) 保护，既让 Ubuntu apt 用户零参数开箱即用，
#    也允许自编 LLVM SDK 团队通过 -DMLIR_DIR=/custom/path 显式覆盖。
# ==============================================================================
if(NOT DEFINED MLIR_DIR AND EXISTS "/usr/lib/llvm-19/lib/cmake/mlir/MLIRConfig.cmake")
  set(MLIR_DIR "/usr/lib/llvm-19/lib/cmake/mlir" CACHE PATH "Path to MLIRConfig.cmake")
endif()
if(NOT DEFINED LLVM_DIR AND EXISTS "/usr/lib/llvm-19/lib/cmake/llvm/LLVMConfig.cmake")
  set(LLVM_DIR "/usr/lib/llvm-19/lib/cmake/llvm" CACHE PATH "Path to LLVMConfig.cmake")
endif()

# 加载 MLIRConfig.cmake（它内部会自动 find_package(LLVM) 并导出 MLIR_CMAKE_DIR 等变量）。
find_package(MLIR REQUIRED CONFIG)
message(STATUS "AetherFrontend: Using MLIRConfig.cmake in: ${MLIR_DIR}")
message(STATUS "AetherFrontend: Using LLVMConfig.cmake in: ${LLVM_DIR}")

# 把 MLIR/LLVM 提供的 CMake 模块目录加入搜索路径，才能 include(TableGen/AddMLIR)。
list(APPEND CMAKE_MODULE_PATH "${MLIR_CMAKE_DIR}")
list(APPEND CMAKE_MODULE_PATH "${LLVM_CMAKE_DIR}")
include(TableGen)
include(AddLLVM)
include(AddMLIR)
# HandleLLVMOptions 会把编译标志（如 -fno-rtti / 警告选项）自动与预编译的 LLVM/MLIR SDK 对齐！
include(HandleLLVMOptions)

# 必须同时包含源码 include（手写 .h）与构建目录 include（mlir-tblgen 生成的 *.h.inc）！
include_directories(${LLVM_INCLUDE_DIRS} ${MLIR_INCLUDE_DIRS})
include_directories(${PROJECT_SOURCE_DIR}/src/frontend/include)
include_directories(${PROJECT_BINARY_DIR}/src/frontend/include)
add_definitions(${LLVM_DEFINITIONS})

# ==============================================================================
# 2. 编译 C++ MLIR 前端核心 (L0 AetherSH -> L1 Aether/Contract -> L2 AetherR -> L3 Transforms)
# ==============================================================================
add_subdirectory(compiler)

# ==============================================================================
# 3. 可选编译 nanobind Python 扩展 (L4 aether._core)
#    纯调试 C++ Pass 时可传 -DAETHER_BUILD_PYTHON=OFF 跳过 Python 环境探测。
# ==============================================================================
option(AETHER_BUILD_PYTHON "Build nanobind Python bindings (aether._core)" ON)
if(AETHER_BUILD_PYTHON)
  find_package(Python 3.10 COMPONENTS Interpreter Development.Module REQUIRED)
  # 直接向当前激活的 Python 询问 nanobind 的 CMake 配置路径，避免硬编码 site-packages。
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
```

### B. TableGen 生成模板：`src/frontend/include/aether/Dialect/AetherSH/CMakeLists.txt`

```cmake
# 1. LLVM TableGen 宏约定读取变量 LLVM_TARGET_DEFINITIONS 作为当前 .td 输入文件。
set(LLVM_TARGET_DEFINITIONS AetherSHAttrs.td)

# 2. 分别生成方言类声明/定义与属性类声明/定义（产物落在 build/src/frontend/include/... 下）。
mlir_tablegen(AetherSHDialect.h.inc -gen-dialect-decls -dialect=aether_sh)
mlir_tablegen(AetherSHDialect.cpp.inc -gen-dialect-defs -dialect=aether_sh)
mlir_tablegen(AetherSHAttrDefs.h.inc -gen-attrdef-decls -attrdefs-dialect=aether_sh)
mlir_tablegen(AetherSHAttrDefs.cpp.inc -gen-attrdef-defs -attrdefs-dialect=aether_sh)

# 3. 打包成一个公开的 CMake 自定义目标，供 lib/ 下库用 DEPENDS 显式建立编译屏障。
add_public_tablegen_target(AetherSHIncGen)
```

### C. 静态库链接模板：`src/frontend/lib/Dialect/AetherSH/CMakeLists.txt`

```cmake
add_mlir_dialect_library(AetherSHDialect
  AetherSHDialect.cpp

  # 【关键屏障】强制 Ninja 先跑完 AetherSHIncGen 生成 .h.inc/.cpp.inc，再编 .cpp。
  DEPENDS
  AetherSHIncGen

  # Layer 0 严格只允许依赖 MLIR Core，禁止链接任何上层 Aether 方言。
  LINK_LIBS PUBLIC
  MLIRIR
  MLIRSupport
)
```

---

## 3. 难点与工程注意事项（必看踩坑指南）

1. **为什么必须同时加 `PROJECT_SOURCE_DIR/src/frontend/include` 和 `PROJECT_BINARY_DIR/src/frontend/include`？**
   - 手写的 `AetherSHDialect.h` 在源码目录，而 `mlir-tblgen` 生成的 `AetherSHDialect.h.inc` 在 `build/` 构建目录（保持源码树绝对干净）。如果漏掉 `PROJECT_BINARY_DIR`，编译会立刻报 `fatal error: 'aether/Dialect/AetherSH/AetherSHDialect.h.inc' file not found`。
2. **为什么漏写 `DEPENDS AetherSHIncGen` 时单核能编过、多核 Ninja 会偶发失败？**
   - 单核编译可能凑巧先执行了 TableGen；但 Ninja 32 核并行时会同时拉起 `AetherSHDialect.cpp` 与 `mlir-tblgen`，形成典型的构建竞态（Build Race）。凡是 `#include "*.inc"` 的静态库，**必须显式 `DEPENDS` 对应的 `IncGen` 目标**。
3. **关于 `HandleLLVMOptions` 与 RTTI / 异常标志的坑点**：
   - Ubuntu 官方 `libmlir-19-dev` 默认编译参数通常关闭 RTTI（`-fno-rtti`）或开启特定 LLVM 宏定义。如果绕开 `HandleLLVMOptions` 自己配编译参数，链接阶段极易出现 `undefined reference to typeinfo for mlir::Dialect`。
   - **注意事项**：`nanobind` 在某些场景下需要 C++ 异常（`-fexceptions`），如果本机 `libmlir-19-dev` 带 `-fno-exceptions`，可在 `bindings/CMakeLists.txt` 中只针对 `_core` 局部开启 `target_compile_options(_core PRIVATE -fexceptions)`，不影响 `compiler/` 下的 MLIR 静态库。
4. **为什么 CMake 链接关系就是架构红线？**
   - 我们让 `AetherSHDialect` 只链 `MLIRIR/MLIRSupport`，`AetherDialect` 只链 `AetherSHDialect`，`AetherRDialect` 链 `AetherDialect`。这样如果将来有人不小心在 L0 或 L1 里 `#include` 了 `AetherR` 或硬件头文件，**CMake 在链接期就会直接报错拦截**，比口头代码评审可靠一百倍。

---

## 4. 验证步骤

```bash
# 1. 首次在 Ubuntu/WSL 机器上安装 libmlir-19-dev 与 Python 虚拟环境
bash scripts/setup_mlir19.sh
source .venv/bin/activate

# 2. 用 CMake + Ninja 生成并编译全部目标
cmake -G Ninja -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo -DPython_EXECUTABLE=$(which python3)
cmake --build build -j$(nproc)

# 3. 确认 aether-opt 与 aether-contract-test 均成功产出
./build/src/tools/aether-opt/aether-opt --help | grep aether
./build/src/frontend/tools/aether-contract-test/aether-contract-test
```
