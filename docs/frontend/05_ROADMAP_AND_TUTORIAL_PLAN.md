# 05. 分阶段商业实施路线图与教程化开发计划（v1.1 实装状态）

> **当前总览（2026-12-14）**：**Phase 0 ~ Phase 4（含 2026 前沿模型硬件原语）全部前端架构、商业工程加固与进阶 IR 里程碑已 100% 完成并验收通过**（`CTest 25/25` + `Clang-19 ASan/UBSan 25/25` + 8 套本地真实模型 + 5 套 2026 旗舰模型 Blackwell GPU 实测 + `Ch00`–`Ch16` 实战教程）。

---

## 1. 五阶段商业落地里程碑

| 阶段 | 状态 | 核心工程交付物 | 实测验收结果 |
| :--- | :---: | :--- | :--- |
| **Phase 0: 架构与契约定稿** | `[已完成]` | 独立初始化 `dev/frontend`；建立 `docs/frontend/00~05` 规范与七层模块边界 | 模块依赖 DAG 零循环、前后端契约零歧义 |
| **Phase 1: 最小编译与解释闭环** | `[已完成]` | CMake + Ninja + LLVM/MLIR-19 + `nanobind`；L0–L2 三层方言；`LegalizeRelaxedOps`；`aether-opt`；`AetherInterpreter`；教程 `Ch00–Ch04` | MLP & Mini-Llama 误差 `< 1e-5`；200 轮随机差分 Fuzz 100% 通过 |
| **Phase 2: 商业多模态大模型闭环** | `[已完成]` | 8 套真实开源权重端到端闭环（`Qwen3-0.6B` / `Qwen3-FP8` / `Qwen2.5-AWQ` / `Granite-3.1-1B-A400M MoE` / `Whisper-tiny` / `ViT-tiny` / `Mamba-130M SSM` / `SmolVLM-256M`）；`RealizationContext`；`SafeTensors` 零拷贝加载；教程 `Ch05–Ch11` | 全部 8 套真实模型导出原生 `.aetherbc` 且 Golden 对拍 `CosSim = 1.000000` |
| **Phase 3: 商业工程硬化、进阶 IR 与中后端模板** | `[已完成]` | `BytecodeDialectInterface` ABI v1.0；`aether.weight_plan` + 离线权重打包器；真单源直连 C++ 构图（0.13s/28L）；`aether.call` / `cond` / `while` / `assume`；L3 水平 GEMM 融合与 AMP `bf16`；`torch.export` 复合 SymInt + 36 算子 ONNX + 自动子图切分 Fallback；`aether-compile` + `aether-analyze` 双 CLI；源码高亮诊断；LRU/ABI 缓存；ASan+UBSan CI；隔离的 `AetherToLinalg` 模板；教程 `Ch12–Ch15` + 附录 A | `CTest 22/22` + `ASan/UBSan 22/22` + `Pytest 54/54` 全绿；`scikit-build-core` 零 `PYTHONPATH` 安装通过 |
| **Phase 4: 对接自研 NPU 中后端与规模化部署** | `[待芯片 ISA 定型]` | 1. 接入真实芯片 `TargetSpec`；<br/>2. 复制 `compiler/lib/Conversion/AetherToLinalg/` 创建 `AetherTo<YourNPU>/` 实现 Tiling/SRAM/DMA/CodeGen；<br/>3. 消费 `.aetherbc` + `aether.weight_plan` 对接 NPU Runtime | **前端方言、API 与模型库零破坏性改动** |

---

## 2. 四卷本 16 篇全栈教程索引（全部 `[已验证]`）

完整章节导航见 [tutorials/README.md](../../tutorials/README.md)：
- **卷一 · 编译器底座（`Ch00–Ch03`）**：Modular 风格七层架构、CMake/Ninja/MLIR-19、三层方言、Frontend Pipeline、`nanobind` 与 Python SDK；
- **卷二 · 验证门禁与主流模型（`Ch04–Ch07`）**：解释器与六维验证（200 轮 Fuzz）、`Qwen3-0.6B`、`DeepSeek MoE` & `torch.export`、`RealizationContext` & `ONNX`、`Whisper-tiny`、`Granite-3.1` 32 专家 MoE；
- **卷三 · 商业进阶特性（`Ch08–Ch10`）**：原生 MLIR-19 合流与 FP8/AWQ 量化、`ViT-tiny` 与公共积木/CLI、2-NPU TP/EP 多卡切分与 L3 水平 GEMM 融合；
- **卷四 · 前沿架构、中后端模板与进阶 IR（`Ch11–Ch16` + 附录 A）**：`Mamba-130M` & `SmolVLM-256M`、`AetherToLinalg` 隔离中后端模板、ABI v1.0 / `weight_plan` / 单源构图 / `aether.call`、`.aetherbc` 芯片选型分析器与 ASan/UBSan、结构化控制流 `cond`/`while` + L0 `assume` + AMP + 黑盒自动切图 Fallback、2026 前沿原语（`!aether.fp8_e8m0fnu` / `!aether.fp4_e2m1fn` / 量化转置穿透折叠 / 3D `aether.grouped_matmul`）、工程师 30 分钟扩展速查手册。
