# AetherCompiler Frontend (`dev/frontend`)

**面向未知 NPU 中后端的商业级、教程化、高度模块化 AI 编译器前端（Modular / MAX 架构风格）**

`dev/frontend` 从零独立构建，专注于将各类白盒模型（**Qwen3**、**Granite-3.1 32-Expert MoE**、**Whisper**、**DeepSeek-MoE**、Mini-Llama）与黑盒生态（**`torch.export`**、**`ONNX (Opset 14-21)`**）统一下降到一个**强类型、符号化、硬件无关的标准图 IR 契约层（`aether` 方言 / `.aetherbc` MLIR Bytecode）**，并在芯片中后端尚未定型阶段，通过内置 `AetherInterpreter` / `AetherTorchInterpreter` 完成真实多模态与大规模 MoE 推理及六维正确性验证。

---

## 核心特性

- **严格七层模块化架构**：`aether_sh`（L0 符号形状与结合律/公因子消元） → `aether` + `.aetherbc`（L1 强类型前后端唯一契约） → `aether_r`（L2 宽松接收层） → `Transforms`（L3 硬件无关 Pass） → `nanobind`（L4 自动绑定） → `aether.graph/nn/tensor`（L5 构图、模块库与三态 `RealizationContext`） → `models/importers/weights/interpreter/target`（L6 可插拔生态与验证层）。
- **已实测通过的 3 套真实开源模型权重 + 2 套黑盒导入器**：
  - **真实稠密 LLM — `Qwen/Qwen3-0.6B`**（28 层，QK-Norm + NeoX RoPE + GQA + KV Cache）：`104.5 ms` 编译，`Prefill & Decode Cosine Sim = 1.000000, Max Abs Diff = 0.00e+00`，真实续写 `'The capital of France is' -> ' Paris. ...'`。
  - **真实 32 专家稀疏 MoE — `ibm-granite/granite-3.1-1b-a400m-instruct`**（24 层 × 32 专家 Top-8 + MuP Scaling + 融合 3D 专家权重）：仅 `657 ops / 219 外部权重`，`99.2 ms` 编译，`Prefill & Decode Cosine Sim = 1.000000 (Max Abs Diff = 1.91e-06)`，真实续写 `'The capital of France is' -> ' Paris.\nParagraph 0 states'`。
  - **真实跨模态语音模型 — `openai/whisper-tiny`**（Conv1d + LayerNorm + GELU + 双符号 `dec_len / enc_len` Cross-Attention）：Encoder + Decoder 双图 `41.0 ms` 编译，双方 `Cosine Sim = 1.000000, Max Abs Diff = 0.00e+00`。
  - **Modular MAX 风格 `RealizationContext`**：同一份 `Tensor` 代码在 `EagerContext` / `LazyContext` / `GraphCompileContext` 三态间零改动切换。
  - **双工业黑盒导入器**：`torch.export`（保留 `torch.export.Dim`）与 `ONNX (Opset 14-21)`（含 `analyze_onnx_coverage` 覆盖率诊断门禁与符号 `Reshape([0, -1])` 消元）。
- **商业级 CMake + Ninja + `libmlir-19-dev` 构建**：自动探测 `/usr/lib/llvm-19/lib/cmake/mlir`，含 `aether-opt`、`aether-contract-test`（`.aetherbc` 往返校验）、8 份 `FileCheck` 正负向用例与 `nanobind` 扩展 `aether._core`（已实测 `ctest 9/9` + `aether._core` 全部通过）。
- **书籍化逐行注释代码精讲教程**：[tutorials/README.md](tutorials/README.md)（`ch00` ~ `ch07`，每节内嵌完整零省略代码与难点坑点剖析）。

---

## 快速验证

### 1. 运行全量 Python 六维验证门禁（含 200 轮 Fuzz、Qwen3、Whisper、Granite-MoE、`torch.export` 与 `ONNX`）

```bash
# 无第三方依赖模式（纯核心门禁 + Mini-Llama + Granite-MoE 符号图门禁）
PYTHONPATH=python python3 -m pytest -v tests/python/

# PyTorch + ONNX + SafeTensors 完整模式（全部 28 项全量门禁，含原生 C++ `aether._core`）
TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONPATH=python:/home/kaikai/learn/models/.pydeps \
  /home/kaikai/work/venv-ta/bin/python3 -m pytest -v tests/python/
```

### 2. 运行三大真实开源模型端到端演示脚本

```bash
# Qwen3-0.6B (Dense LLM)
TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONPATH=python:/home/kaikai/learn/models/.pydeps \
  /home/kaikai/work/venv-ta/bin/python3 tutorials/ch05-real-models/run_qwen3_0_6b.py

# Whisper-tiny (Audio Encoder + Text Decoder Cross-Attention)
TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONPATH=python:/home/kaikai/learn/models/.pydeps \
  /home/kaikai/work/venv-ta/bin/python3 tutorials/ch06-cross-modal-and-onnx/run_whisper_tiny.py

# Granite-3.1-1B-A400M-Instruct (24-Layer x 32-Expert Top-8 Sparse MoE)
TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONPATH=python:/home/kaikai/learn/models/.pydeps \
  /home/kaikai/work/venv-ta/bin/python3 tutorials/ch07-real-moe/run_granite_moe.py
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
- **书籍化逐行注释实战教程**：[tutorials/README.md](tutorials/README.md)（`ch00` ~ `ch07`）

## License

本项目采用 [Apache License 2.0](LICENSE)。
