# AetherCompiler Frontend (`dev/frontend`)

**面向未知 NPU 中后端的商业级、教程化、高度模块化 AI 编译器前端（Modular / MAX 架构风格）**

`dev/frontend` 从零独立构建，专注于将各类白盒模型（**Qwen3**、**DeepSeek-MoE**、Mini-Llama）与黑盒模型（**`torch.export`**）统一下降到一个**强类型、符号化、硬件无关的标准图 IR 契约层（`aether` 方言 / `.aetherbc` MLIR Bytecode）**，并在芯片中后端尚未定型阶段，通过内置 `AetherInterpreter` / `AetherTorchInterpreter` 完成真实大模型推理与六维正确性验证。

---

## 核心特性

- **严格七层模块化架构**：`aether_sh`（L0 符号形状） → `aether` + `.aetherbc`（L1 强类型前后端唯一契约） → `aether_r`（L2 宽松接收层） → `Transforms`（L3 硬件无关 Pass） → `nanobind`（L4 自动绑定） → `aether.graph/nn`（L5 统一构图与模块库） → `models/importers/weights/interpreter/target`（L6 可插拔生态与验证层）。
- **已支持最新主流模型架构与导入入口**：
  - **Qwen3（稠密旗舰）**：Per-Head QK-Norm + NeoX Half-Split RoPE（$\theta=10^6$）+ GQA + KV Cache 原地更新 + `tie_word_embeddings` + SafeTensors 零拷贝加载（实测 **Qwen3-0.6B** 28 层真实权重端到端吐字与对拍）。
  - **DeepSeek-V3 风格稀疏 MoE**：Shared Expert + Top-K Routed SwiGLU Experts（`aether.custom` 原生承载）。
  - **PyTorch `torch.export` 黑盒统一导入**：保留动态 `torch.export.Dim` 符号维并统一降阶至 Layer 1 `aether` IR。
- **商业级 CMake + Ninja + `libmlir-19-dev` 构建**：自动探测 `/usr/lib/llvm-19/lib/cmake/mlir`，含 `aether-opt`、`aether-contract-test`（`.aetherbc` 往返校验）、8 份 `FileCheck` 正负向用例与 `nanobind` 扩展 `aether._core`。
- **书籍化逐行注释代码精讲教程**：[tutorials/README.md](tutorials/README.md)（`ch00` ~ `ch05`，每节内嵌完整带注释代码与难点坑点剖析）。

---

## 快速验证

### 1. 运行全量 Python 六维验证门禁（含 200 轮随机图 Fuzz、Qwen3、DeepSeek-MoE 与 `torch.export`）

```bash
# 无第三方依赖模式（17 项核心门禁 + Mini-Llama 闭环）
PYTHONPATH=python python3 -m pytest -v tests/python/

# PyTorch 完整模式（21 项全量门禁，含 Qwen3 / DeepSeek-MoE / torch.export）
TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONPATH=python:/home/kaikai/learn/models/.pydeps \
  /home/kaikai/work/venv-ta/bin/python3 -m pytest -v tests/python/
```

### 2. 运行真实 Qwen3-0.6B 端到端推理与 Golden 精度对拍

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONPATH=python:/home/kaikai/learn/models/.pydeps \
  /home/kaikai/work/venv-ta/bin/python3 tutorials/ch05-real-models/run_qwen3_0_6b.py
```

### 3. 安装 `libmlir-19-dev` 并用 CMake + Ninja 编译全部 C++ 方言、`aether-opt` 与 `aether._core`

```bash
bash scripts/setup_mlir19.sh
source .venv/bin/activate
cmake -G Ninja -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo -DPython_EXECUTABLE=$(which python3)
cmake --build build -j$(nproc)
ctest --test-dir build --output-on-failure
```

---

## 文档与教程导航

- **架构与模块设计规范**：[docs/frontend/](docs/frontend/)（`00_ARCHITECTURE_AND_LAYERING.md` ~ `05_ROADMAP_AND_TUTORIAL_PLAN.md`）
- **书籍化逐行注释实战教程**：[tutorials/README.md](tutorials/README.md)（`ch00` ~ `ch05`）

## License

本项目采用 [Apache License 2.0](LICENSE)。
