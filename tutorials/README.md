# Aether Frontend 渐进式实战教程

本目录按**“商业单核 × 教程化渐进”**原则组织：每一章教程都直接运行在 `compiler/`、`bindings/`、`python/aether/` 的真实商业代码底座之上，并纳入自动化 CI 回归验证，确保永不腐化。

## 章节总览

| 章节 | 目录 | 对应阶段 | 核心内容与可运行目标 | 状态 |
| :---: | :--- | :---: | :--- | :---: |
| **Ch01** | `01_build_and_mlir/` | Phase 1 | LLVM/MLIR + CMake + Ninja + `nanobind` 环境搭建与 `aether-opt` 验证 | 文档就绪，待 Phase 1 代码落地 |
| **Ch02** | `02_dialects_and_sym_shapes/` | Phase 1 | `aether_sh` / `aether` / `aether_r` 三层方言设计与符号维度代数化简 | 规划中 |
| **Ch03** | `03_frontend_passes/` | Phase 1 | `LegalizeRelaxedOps`（广播/负轴/`-1` Reshape）、Chain 化简、Device 校验与 `.aetherbc` | 规划中 |
| **Ch04** | `04_python_bindings_and_graph/` | Phase 1 | TableGen JSON → `nanobind` 自动代码生成、`Location` 透传与 `aether.graph` 构图 | 规划中 |
| **Ch05** | `05_eager_compile_and_interpreter/` | Phase 2 | `RealizationContext`（Eager/Lazy/Compile）、`aether.nn` 与 `aether.interpreter` 精度调试 | 规划中 |
| **Ch06** | `06_llm_end_to_end/` | Phase 2 | **LLM 端到端实战**：Mini-Llama & Qwen2.5-0.5B Prefill + Decode + KV Cache Buffer + SafeTensors 精度对拍 | 规划中 |
| **Ch07** | `07_importers_and_custom_ops/` | Phase 3 | `torch.export` / `ONNX` 统一导入降阶到 `aether`、`aether.custom` 与虚拟芯片 Roofline 分析 | 规划中 |

## 先修阅读

在动手跟练之前，建议先通读 [docs/frontend/00_ARCHITECTURE_AND_LAYERING.md](../docs/frontend/00_ARCHITECTURE_AND_LAYERING.md) 与 [docs/frontend/01_DIALECT_SPEC.md](../docs/frontend/01_DIALECT_SPEC.md)，建立对七层模块边界和三层方言契约的整体认知。
