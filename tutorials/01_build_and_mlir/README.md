# Chapter 01: 环境准备与 CMake + Ninja + MLIR 构建体系

> **本章目标**：在 Linux / WSL Ubuntu 上准备好 LLVM/MLIR 开发 SDK、CMake + Ninja 构建工具链与 Python `nanobind` 环境，为后续编译 `aether_sh` / `aether` / `aether_r` 三层方言与 `aether._core` 做好准备。

## 1. 基础构建工具

```bash
sudo apt-get update
sudo apt-get install -y cmake ninja-build clang lld python3-dev python3-venv git wget
```

## 2. 安装或编译 LLVM / MLIR 19+

### 方式 A：使用 LLVM 官方 apt 源（推荐，5 分钟完成）

```bash
wget https://apt.llvm.org/llvm.sh
chmod +x llvm.sh
sudo ./llvm.sh 19
sudo apt-get install -y libmlir-19-dev mlir-19-tools clang-19 lld-19
```

确认 `MLIRConfig.cmake` 位置（通常在 `/usr/lib/llvm-19/lib/cmake/mlir`）：

```bash
find /usr/lib/llvm-19 -name "MLIRConfig.cmake"
```

### 方式 B：从源码编译固定版本 MLIR SDK（团队 CI 推荐）

```bash
git clone --depth 1 --branch llvmorg-19.1.7 https://github.com/llvm/llvm-project.git ~/sdk/llvm-project
cmake -G Ninja -S ~/sdk/llvm-project/llvm -B ~/sdk/llvm-build \
  -DCMAKE_BUILD_TYPE=Release \
  -DLLVM_ENABLE_PROJECTS="mlir" \
  -DLLVM_TARGETS_TO_BUILD="host" \
  -DLLVM_ENABLE_ASSERTIONS=ON \
  -DLLVM_ENABLE_RTTI=ON \
  -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ \
  -DLLVM_USE_LINKER=lld \
  -DCMAKE_INSTALL_PREFIX=$HOME/sdk/mlir-19
cmake --build ~/sdk/llvm-build --target install
```

## 3. 创建 Python 虚拟环境

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install nanobind scikit-build-core torch safetensors numpy pytest
```

## 4. Phase 1 标准构建命令（代码落地后执行）

```bash
cmake -G Ninja -S . -B build \
  -DMLIR_DIR=/usr/lib/llvm-19/lib/cmake/mlir \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DPython_EXECUTABLE=$(which python3)

cmake --build build -j$(nproc)
```
