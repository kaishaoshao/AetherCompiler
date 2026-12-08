# 1.1 节：基于 `libmlir-19-dev` 的 CMake + Ninja 构建体系与 TableGen 宏

## 1. 这节课做什么

搭好整个 C++ MLIR 前端工程的构建骨架：自动探测 Ubuntu `libmlir-19-dev` 安装目录、按严格依赖顺序编排 `compiler/` 与 `bindings/`，并理解 MLIR TableGen 目标（`add_public_tablegen_target`）在 Ninja 并行构建中的防竞态机制。

## 2. 文件职责对照表

| 文件 | 职责 |
| :--- | :--- |
| `scripts/setup_mlir19.sh` | 一键安装 LLVM 19 官方 apt 源、`libmlir-19-dev`、`mlir-19-tools` 及 `.venv`。 |
| `CMakeLists.txt` | 顶层入口：探测 `MLIR_DIR`/`LLVM_DIR`，引入 MLIR CMake 宏，衔接 `compiler/` 与 `bindings/`。 |
| `pyproject.toml` | `scikit-build-core` 商业 Python 打包配置及 `pytest` 入口配置。 |
| `compiler/CMakeLists.txt` | 按 `include → lib → tools` 顺序调度头文件生成、静态库编译与工具链接。 |

## 3. 核心配置逐段精讲

### 3.1 `MLIR_DIR` 自动探测（`CMakeLists.txt`）

```cmake
if(NOT DEFINED MLIR_DIR AND EXISTS "/usr/lib/llvm-19/lib/cmake/mlir/MLIRConfig.cmake")
  set(MLIR_DIR "/usr/lib/llvm-19/lib/cmake/mlir" CACHE PATH "Path to MLIRConfig.cmake")
endif()
```

- **设计原因**：Ubuntu 安装 `libmlir-19-dev` 后，CMake 配置文件默认落在 `/usr/lib/llvm-19/lib/cmake/mlir`。写死路径会破坏自编 LLVM SDK 的兼容性，完全不写默认探测又会增加新人命令行负担；`if(NOT DEFINED MLIR_DIR ...)` 同时满足**开箱即用**与 **`-DMLIR_DIR=...` 显式覆盖**。

### 3.2 TableGen 并行依赖隔离（`compiler/include/aether/Dialect/AetherSH/CMakeLists.txt`）

```cmake
set(LLVM_TARGET_DEFINITIONS AetherSHAttrs.td)
mlir_tablegen(AetherSHDialect.h.inc -gen-dialect-decls -dialect=aether_sh)
mlir_tablegen(AetherSHDialect.cpp.inc -gen-dialect-defs -dialect=aether_sh)
mlir_tablegen(AetherSHAttrDefs.h.inc -gen-attrdef-decls -attrdefs-dialect=aether_sh)
mlir_tablegen(AetherSHAttrDefs.cpp.inc -gen-attrdef-defs -attrdefs-dialect=aether_sh)
add_public_tablegen_target(AetherSHIncGen)
```

- **逐行作用**：
  1. `LLVM_TARGET_DEFINITIONS` 指定本目录 `mlir-tblgen` 的输入 `.td` 文件；
  2. 4 条 `mlir_tablegen(...)` 在构建目录生成对应的 `.h.inc` / `.cpp.inc`；
  3. `add_public_tablegen_target(AetherSHIncGen)` 注册一个显式构建屏障目标。在 `compiler/lib/Dialect/AetherSH/CMakeLists.txt` 中通过 `DEPENDS AetherSHIncGen` 声明依赖，确保 Ninja 32 核并行编译时**绝不会在 `.inc` 还没生成前就编译 `.cpp`**。

### 3.3 可选开关 `AETHER_BUILD_PYTHON`

当只调试纯 C++ Pass 和 `aether-opt` 时，可通过 `-DAETHER_BUILD_PYTHON=OFF` 跳过 Python/nanobind 探测，大幅缩短纯 C++ 开发循环。

## 4. 验证步骤

```bash
# 1. 首次在 Ubuntu/WSL 机器上安装 libmlir-19-dev 与 Python 虚拟环境
bash scripts/setup_mlir19.sh
source .venv/bin/activate

# 2. 使用 CMake + Ninja 生成并编译全部 C++ 目标与 aether._core
cmake -G Ninja -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo -DPython_EXECUTABLE=$(which python3)
cmake --build build -j$(nproc)

# 3. 确认 aether-opt 已生成
./build/compiler/tools/aether-opt/aether-opt --help | grep aether
```
