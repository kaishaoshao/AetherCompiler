# AetherCompiler Frontend (`dev/frontend`)

**面向未知 NPU 中后端的商业级、教程化、高度模块化 AI 编译器前端（Modular / MAX 架构风格）**

`dev/frontend` 从零独立构建，专注于将各类 AI 模型（白盒 `aether.nn` / `aether.graph` 与黑盒 `torch.export` / `ONNX`）**统一下降到一个强类型、符号化、硬件无关的标准图 IR 契约层（`aether` 方言 / `.aetherbc` MLIR Bytecode）**，并在芯片中后端尚未定型阶段，通过内置 `aether.interpreter` 完成端到端大模型（LLM）推理与逐算子精度验证。

---

## 核心特性

- **严格七层模块化架构**：`aether_sh`（L0 符号形状） → `aether` + `.aetherbc`（L1 强类型前后端唯一契约） → `aether_r`（L2 宽松接收层） → `Transforms`（L3 硬件无关 Pass） → `nanobind`（L4 自动绑定） → `aether.graph/tensor`（L5 统一构图与 Eager/Lazy/Compile） → `nn/sharding/importers/interpreter`（L6 可插拔子包）。
- **零硬件臆测，平滑对接未知 NPU**：前端仅保留逻辑 `DeviceRef`、通用 `metadata` 扩展槽、`aether.custom` 自定义算子口与只读 `TargetSpec` 能力查询，不为未定型硬件做任何过早耦合。
- **商业级工程底座**：`CMake + Ninja + LLVM/MLIR + nanobind`（TableGen JSON 自动生成 C++ 绑定与 `.pyi` 类型存根）、`constant.external` 图权分离（零拷贝 SafeTensors）、`!aether.buffer` + `!aether.chain` 原生 KV Cache 副作用建模。
- **商业单核 × 教程化渐进**：7 章实战教程直接运行在真实商业代码底座之上并纳入 CI 回归验证，优先打通 LLM（Mini-Llama & Qwen2.5-0.5B）Prefill + Decode 端到端闭环。
- **Clean-Room 商业合规**：全栈基于 Apache-2.0 自主实现。

---

## 设计文档导航（`docs/frontend/`）

所有架构与详细设计方案统一沉淀在 `docs/frontend/`：

1. [00. 总体架构与严格模块化分层规范](docs/frontend/00_ARCHITECTURE_AND_LAYERING.md)
2. [01. 三层核心方言详细规范（`aether_sh` / `aether` / `aether_r`）](docs/frontend/01_DIALECT_SPEC.md)
3. [02. 硬件无关前端编译流水线与 `.aetherbc` 契约规范](docs/frontend/02_FRONTEND_PASS_PIPELINE.md)
4. [03. `nanobind` 自动绑定与模块化 Python SDK 设计](docs/frontend/03_NANOBIND_AND_PYTHON_SDK.md)
5. [04. MO 图解释器、精度调试器与虚拟芯片抽象设计](docs/frontend/04_INTERPRETER_AND_VERIFICATION.md)
6. [05. 分阶段商业实施路线图与教程化开发计划](docs/frontend/05_ROADMAP_AND_TUTORIAL_PLAN.md)

---

## 渐进式实战教程导航（`tutorials/`）

查看 [tutorials/README.md](tutorials/README.md) 了解从零构建 CMake+Ninja 三层 MLIR 方言到跑通 LLM Prefill/Decode 推理的完整 7 章学习与开发路径。

---

## 当前开发状态

- **Phase 0（已完成）**：`dev/frontend` 干净初始化、全套模块化设计方案定稿入库。
- **Phase 1（下一步）**：搭建 CMake + Ninja + MLIR + `nanobind` 最小编译闭环（`aether_sh`/`aether`/`aether_r` + `aether-opt` + `aether.graph` + `aether.interpreter` + Ch01~Ch04）。
- **Phase 2（规划中）**：`RealizationContext` + `aether.nn` + SafeTensors + Mini-Llama / Qwen2.5-0.5B LLM 端到端闭环（Ch05~Ch06）。
- **Phase 3（规划中）**：`torch.export` / `ONNX` 统一导入 + `aether.sharding` + 虚拟芯片 Roofline 分析（Ch07）。

---

## License

本项目采用 [Apache License 2.0](LICENSE)。
