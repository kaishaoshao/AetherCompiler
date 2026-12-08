# AetherCompiler Frontend (`dev/frontend`)

**面向未知 NPU 中后端的商业级、教程化、高度模块化 AI 编译器前端（Modular / MAX 架构风格）**

`dev/frontend` 从零独立构建，专注于将各类 AI 模型统一下降到一个**强类型、符号化、硬件无关的标准图 IR 契约层（`aether` 方言 / `.aetherbc` MLIR Bytecode）**，并在芯片中后端尚未定型阶段，通过内置 `aether.interpreter` 完成端到端大模型（Mini-Llama Prefill + Decode）推理与逐算子精度验证。

---

## 核心特性

- **严格七层模块化架构**：`aether_sh`（L0 符号形状） → `aether` + `.aetherbc`（L1 强类型前后端唯一契约） → `aether_r`（L2 宽松接收层） → `Transforms`（L3 硬件无关 Pass） → `nanobind`（L4 自动绑定） → `aether.graph/nn`（L5 统一构图与模块库） → `interpreter/target`（L6 解释执行与虚拟芯片 Roofline）。
- **零硬件臆测，平滑对接未知 NPU**：前端仅保留逻辑 `DeviceRef`、通用 `metadata` 扩展槽、`aether.custom` 自定义算子口与只读 `TargetSpec` 能力查询。
- **商业级 CMake + Ninja + `libmlir-19-dev` 构建**：自动探测 `/usr/lib/llvm-19/lib/cmake/mlir`，含 `aether-opt`、`FileCheck` 用例与 `nanobind` 扩展 `aether._core`。
- **书籍化分函数精讲教程**：[tutorials/README.md](tutorials/README.md) 按“大课含小课”结构逐函数拆解每一层 C++ MLIR 与 Python SDK 实现。

---

## 快速验证

### 1. 立即运行 Python SDK + Mini-Llama 端到端推理与精度对拍（零外部依赖）

```bash
PYTHONPATH=python python3 tutorials/ch04-interpreter-and-llm/run_mini_llama.py
PYTHONPATH=python pytest -v tests/python/test_frontend_end_to_end.py
```

### 2. 安装 `libmlir-19-dev` 并用 CMake + Ninja 编译全部 C++ 方言、`aether-opt` 与 `aether._core`

```bash
bash scripts/setup_mlir19.sh
source .venv/bin/activate
cmake -G Ninja -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo -DPython_EXECUTABLE=$(which python3)
cmake --build build -j$(nproc)
```

---

## 文档与教程导航

- **架构与模块设计规范**：[docs/frontend/](docs/frontend/)（`00_ARCHITECTURE_AND_LAYERING.md` ~ `05_ROADMAP_AND_TUTORIAL_PLAN.md`）
- **书籍化分函数实战教程**：[tutorials/README.md](tutorials/README.md)（`ch00` ~ `ch04`）

## License

本项目采用 [Apache License 2.0](LICENSE)。
