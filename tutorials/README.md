# 《Aether AI 编译器前端开发实战：从三层 MLIR 方言到多模态与 32 专家 MoE 端到端闭环》全书目录

更新日期：2026-12-09。

这是一套面向 AI 芯片 / 编译器前端工程师的**“商业单核 × 书籍化逐行注释代码精讲”**实战教程。全书直接基于本仓库 `compiler/`、`bindings/`、`python/aether/` 的真实商业代码底座编写，目标是在**芯片 NPU 中后端架构尚未定型**的前提下，从零搭建一套 Modular (MAX) 风格的强类型图编译器前端，将白盒模型（**Qwen3**、**Granite-3.1 32-Expert MoE**、**Whisper**、**DeepSeek-MoE**、Mini-Llama）与黑盒生态（**`torch.export`**、**`ONNX (Opset 14-21)`**）统一下降到唯一的硬件无关契约层（`aether` 方言 / `.aetherbc` 字节码），并跑通三款真实开源权重推理与六维正确性验证门禁。

> **状态口径说明（严格诚实原则）**：
> - `[已验证]`：本机已实际运行 `pytest` / 200 轮 Fuzz / 真实 **Qwen3-0.6B**、**Whisper-tiny**、**Granite-3.1-1B-A400M** SafeTensors 推理与 Golden 对拍并 100% 通过门禁。
> - `[待 MLIR-19 编译验证]`：C++17 / TableGen / `nanobind` / `FileCheck` / `aether-contract-test` 代码已完整落地并面向 `libmlir-19-dev` 编写，执行 `bash scripts/setup_mlir19.sh` 安装 `libmlir-19-dev` 后即可一行 `cmake --build build && ctest --test-dir build --output-on-failure` 编译验证。

---

## 各章产物如何衔接

| 学完章节 | 手上应有的产物 | 下一章怎样使用 |
| :---: | :--- | :--- |
| **Ch00** | 明确七层单向依赖 DAG 与“四留四不留”前后端契约边界。 | Ch01 严格按 L0 → L1 → L2 顺序落地 CMake 与方言。 |
| **Ch01** | `libmlir-19-dev` + CMake/Ninja 工程骨架，以及 `aether_sh` / `aether` / `aether_r` 三层方言静态库。 | Ch02 编写 Pass 把 `aether_r` 合法化到 `aether` 并输出 `.aetherbc`。 |
| **Ch02** | `LegalizeRelaxedOps`、`ValidateDevices`、`FrontendPipeline`、`Bytecode` 序列化及 `aether-opt` CLI。 | Ch03 通过 `nanobind` 把 C++ 构图与流水线暴露给 Python SDK。 |
| **Ch03** | `aether._core` 扩展、`aether.graph`（符号维 + 隐式 Chain + 行号透传）与 `aether.nn` 模块库。 | Ch04 直接用 `aether.nn` 写 LLM 模型并用解释器跑通对拍与六维验证。 |
| **Ch04** | `aether.interpreter`、`PrecisionDebugger`、Mini-Llama 闭环与六维验证门禁（含 200 轮 Fuzz）。 | Ch05 接入 PyTorch 加速后端、SafeTensors、真实最新 `Qwen3-0.6B`、DeepSeek-MoE 与 `torch.export`。 |
| **Ch05** | 真实 **Qwen3-0.6B** 推理吐字与对拍、**DeepSeek-MoE** 稀疏路由、**`torch.export`** 统一降阶。 | Ch06 扩展三态 `RealizationContext`、`ONNX` 导入器与跨模态语音模型。 |
| **Ch06** | `Eager/Lazy/GraphCompile` 三态统一 `Tensor`、`ONNX` 覆盖率分析与导入、真实 **Whisper-tiny** 双图协同。 | Ch07 实战 24 层 × 32 专家真实 MoE 大模型 `Granite-3.1-1B-A400M`。 |
| **Ch07** | 真实 **Granite-3.1-1B-A400M**（32 专家 Top-8 + MuP Scaling）端到端生成与对拍闭环。 | 芯片微架构冻结后，中后端直接消费 `.aetherbc` 契约无缝接入。 |

---

## 全书目录导航

### 第 0 章：架构导读与模块化边界
- [0.1 节：为什么采用 Modular 风格及七层模块化架构](ch00-overview/01-modular-style-and-7-layers.md) `[已验证]`

### 第 1 章：CMake + Ninja 构建与三层 MLIR 方言（L0–L2）
- [1.1 节：基于 `libmlir-19-dev` 的 CMake + Ninja 构建体系与 TableGen 宏](ch01-build-and-dialects/01-cmake-ninja-mlir19.md) `[待 MLIR-19 编译验证]`
- [1.2 节：Layer 0 `aether_sh` 符号维度方言与规范化求解](ch01-build-and-dialects/02-aether-sh-symbolic-dims.md) `[待 MLIR-19 编译验证]`
- [1.3 节：Layer 1 `aether` 核心强类型方言与 Layer 2 `aether_r` 宽松方言](ch01-build-and-dialects/03-aether-core-and-relaxed-dialects.md) `[待 MLIR-19 编译验证]`

### 第 2 章：硬件无关前端 Pass 流水线与 `.aetherbc` 字节码（L3 + Contract）
- [2.1 节：`LegalizeRelaxedOps`（`aether_r → aether` 四大降级模式）](ch02-frontend-passes/01-legalize-relaxed-ops.md) `[待 MLIR-19 编译验证]`
- [2.2 节：`ValidateDevices`、`.aetherbc` 字节码、SHA-256 指纹与 `aether-opt`](ch02-frontend-passes/02-device-validation-and-bytecode.md) `[待 MLIR-19 编译验证]`

### 第 3 章：`nanobind` 桥接层与 Modular 风格 Python SDK（L4–L5）
- [3.1 节：`aether._core`（`nanobind` C++ 桥接与 `FileLineColLoc` 透传）](ch03-nanobind-and-python-sdk/01-nanobind-core-bridge.md) `[待 MLIR-19 编译验证]`
- [3.2 节：`aether.graph` 与 `aether.nn`（符号维、隐式 Chain 与 `Module.compile`）](ch03-nanobind-and-python-sdk/02-graph-and-nn-sdk.md) `[已验证]`

### 第 4 章：MO 图解释器、Mini-Llama LLM 实战与六维验证门禁（L6 闭环）
- [4.1 节：`aether.interpreter`、强契约执行校验、`PrecisionDebugger` 与 Roofline](ch04-interpreter-and-llm/01-interpreter-and-precision-debugger.md) `[已验证]`
- [4.2 节：Mini-Llama（RMSNorm + RoPE + GQA + KV Cache + SwiGLU）Prefill & Decode 实战](ch04-interpreter-and-llm/02-mini-llama-prefill-decode.md) `[已验证]`
- [4.3 节：前端正确性六维验证体系与自动化测试（含 200 轮 Fuzz & Bytecode 往返）](ch04-interpreter-and-llm/03-frontend-verification-suite.md) `[已验证]`

### 第 5 章：真实最新稠密模型实战与 PyTorch 统一降阶（Qwen3 / DeepSeek-MoE / `torch.export`）
- [5.1 节：对接最新真实模型 Qwen3-0.6B（QK-Norm + NeoX RoPE + SafeTensors 零拷贝加载）](ch05-real-models/01-qwen3-architecture-and-safetensors.md) `[已验证]`
- [5.2 节：DeepSeek-V3 稀疏 MoE 扩展与 `torch.export` 黑盒统一导入](ch05-real-models/02-deepseek-moe-and-torch-export.md) `[已验证]`

### 第 6 章：三态执行上下文、`ONNX` 商业导入与跨模态语音模型（`Whisper-tiny`）
- [6.1 节：三态执行上下文 `RealizationContext` 与 `ONNX (Opset 14-21)` 商业导入器](ch06-cross-modal-and-onnx/01-realization-context-and-onnx-importer.md) `[已验证]`
- [6.2 节：真实跨模态语音模型 `openai/whisper-tiny`（Encoder + Decoder 双图协同）](ch06-cross-modal-and-onnx/02-whisper-tiny-encoder-decoder.md) `[已验证]`

### 第 7 章：真实 32 专家稀疏 MoE 端到端实战（`Granite-3.1-1B-A400M`）
- [7.1 节：真实 32 专家稀疏 MoE 端到端实战（`ibm-granite/granite-3.1-1b-a400m-instruct`）](ch07-real-moe/01-granite-32-expert-moe-end-to-end.md) `[已验证]`
