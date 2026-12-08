#!/usr/bin/env bash
# ==============================================================================
# AetherCompiler Frontend - Ubuntu 22.04/24.04 LLVM/MLIR 19 一键环境脚本
# 用法: bash scripts/setup_mlir19.sh
# ==============================================================================
set -euo pipefail

echo "[1/3] 添加 LLVM 19 官方 apt 源并安装 libmlir-19-dev + mlir-19-tools + clang-19 + lld-19..."
sudo apt-get update
sudo apt-get install -y wget lsb-release software-properties-common gnupg cmake ninja-build python3-dev python3-venv

if ! dpkg -s libmlir-19-dev >/dev/null 2>&1; then
  wget -qO /tmp/llvm.sh https://apt.llvm.org/llvm.sh
  chmod +x /tmp/llvm.sh
  sudo /tmp/llvm.sh 19
  sudo apt-get install -y libmlir-19-dev mlir-19-tools clang-19 lld-19
fi

echo "[2/3] 验证 MLIR 19 CMake 配置与工具..."
MLIR_CMAKE_DIR="/usr/lib/llvm-19/lib/cmake/mlir"
if [ ! -f "${MLIR_CMAKE_DIR}/MLIRConfig.cmake" ]; then
  echo "ERROR: 未找到 ${MLIR_CMAKE_DIR}/MLIRConfig.cmake" >&2
  exit 1
fi
echo "  ✓ MLIR_DIR = ${MLIR_CMAKE_DIR}"
/usr/lib/llvm-19/bin/mlir-tblgen --version | head -n 2

echo "[3/3] 准备项目独立 Python 虚拟环境 (.venv)..."
if [ ! -d ".venv" ]; then
  python3 -m venv .venv
fi
.venv/bin/pip install --upgrade pip
.venv/bin/pip install nanobind scikit-build-core numpy pytest

echo ""
echo "✓ 环境准备完成！下一步执行:"
echo "  source .venv/bin/activate"
echo "  cmake -G Ninja -S . -B build -DMLIR_DIR=/usr/lib/llvm-19/lib/cmake/mlir -DPython_EXECUTABLE=\$(which python3)"
echo "  cmake --build build -j\$(nproc)"
