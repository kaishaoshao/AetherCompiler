# 05. 分阶段商业实施路线图与教程化开发计划

> **推进策略**：以**“LLM 端到端闭环优先、教程与商业底座同步提交、向后零返工”**为原则，分 4 个 Phase 推进 `dev/frontend`；每个阶段交付物均对应可独立编译运行的教程章节与自动化 CI 测试。

---

## 1. 四阶段商业落地里程碑

| 阶段 | 建议周期 | 核心工程交付物 | 验收标准（Definition of Done） |
| :--- | :--- | :--- | :--- |
| **Phase 0: 框架与设计定稿（当前）** | 第 1 周 | 1. 干净初始化 `dev/frontend` 分支；<br/>2. 全套模块化设计规范文档 (`docs/frontend/00~05`) 与教程大纲 (`tutorials/README.md`) | 分支结构清晰、模块边界与契约零歧义、团队评审通过 |
| **Phase 1: 最小编译与解释闭环** | 第 2~4 周 | 1. CMake + Ninja + LLVM/MLIR + `nanobind` 工程构建打通；<br/>2. `aether_sh`（Static/Sym/Expr）+ `aether` 20 个核心 Op + `aether_r` 6 个 Op；<br/>3. `LegalizeRelaxedOps` + `aether-opt`；<br/>4. `aether.graph` + `aether.interpreter` 初版；<br/>5. 教程 **Ch01 ~ Ch04** | Python 构图 → `aether_r → aether` → 导出 `.aetherbc` → `aether.interpreter` 跑通 3 层 MLP，与 PyTorch 误差 `< 1e-5`；`lit` + `pytest` 100% 通过 |
| **Phase 2: 商业 LLM 完整闭环** | 第 5~10 周 | 1. 补全 `aether` 至 ~100 个 Op（含 `buffer`/`chain`/`constant.external`/`custom`/`rms_norm`/`softmax`）；<br/>2. 实现 `RealizationContext`（Eager/Lazy/Compile）+ `aether.nn`；<br/>3. 完整 7 步前端 Pass Pipeline + `PrecisionDebugger`；<br/>4. `SafeTensors` 零拷贝加载器；<br/>5. 教程 **Ch05 ~ Ch06** | 1. CI 极速档：2 层 Mini-Llama Prefill + 8 步 Decode 误差达标 (`CosSim > 0.9999`)；<br/>2. 真实模型档：无缝加载 HuggingFace **Qwen2.5-0.5B** SafeTensors 在解释器上正确吐字 |
| **Phase 3: 生态导入与分布式前端** | 第 11~16 周 | 1. `torch.export` → `aether_r` 与 `ONNX` → `aether_r` 导入器；<br/>2. 算子支持率分析器与自动子图切分；<br/>3. `aether.sharding`（`DeviceMesh` + 自动插逻辑通信 Op）；<br/>4. 虚拟 `TargetSpec` + Roofline 分析器；<br/>5. 教程 **Ch07** | 外部未修改 PyTorch/ONNX 模型自动下沉至同一套 `aether` IR；构图 32 层 LLM 耗时 `< 1.5s` |
| **Phase 4: 对接未知 NPU 中后端** | NPU 架构冻结后 | 1. 接入真实芯片 `TargetSpec`；<br/>2. 中后端团队直接消费稳定 `.aetherbc`（Layer 1 契约）开始 Layout/Fusion/Tiling/CodeGen 研发 | **前端 API、方言与已有模型库零破坏性改动** |

---

## 2. 7 章教程化开发大纲（与商业代码同步交付）

每一章教程均位于 `tutorials/<chapter>/`，包含 **原理讲解 `README.md` + 可直接运行的示例代码 + CI 验证脚本**：

1. **`tutorials/01_build_and_mlir/`**：CMake + Ninja + LLVM/MLIR 环境搭建与 `aether-opt` 初体验
2. **`tutorials/02_dialects_and_sym_shapes/`**：三层方言（`aether_sh` / `aether` / `aether_r`）与符号维度代数推导
3. **`tutorials/03_frontend_passes/`**：`LegalizeRelaxedOps` 合法化、Chain 化简、Device 校验与 `.aetherbc` 字节码
4. **`tutorials/04_python_bindings_and_graph/`**：TableGen JSON → `nanobind` 自动绑定、`Location` 行号透传与 `aether.graph` 构图
5. **`tutorials/05_eager_compile_and_interpreter/`**：`RealizationContext`（Eager/Lazy/Compile）、`aether.nn` 与 `aether.interpreter` 精度调试
6. **`tutorials/06_llm_end_to_end/`**：**LLM 端到端实战**（Mini-Llama & Qwen2.5-0.5B Prefill + Decode + KV Cache Buffer + SafeTensors）
7. **`tutorials/07_importers_and_custom_ops/`**：`torch.export` / `ONNX` 导入统一降阶、`aether.custom` 扩展与虚拟芯片 Roofline 分析


---

## 3. `v0.1.0-frontend` 实际交付同步记录（2026-12-11）

相比最初 Phase 0 规划，当前 `dev/frontend` 已**超额完成 Phase 0 ~ Phase 3 全部前端里程碑**并达到封版就绪状态：
- **核心架构与单源契约**：完整实现 L0 `aether_sh` / L1 `aether`（含 `BytecodeDialectInterface` ABI v1.0、`aether.weight_plan`、`aether.call`、多卡集合通信 `all_reduce/all_gather/all_to_all`、量化 `quant.dequantize`）/ L2 `aether_r` / L3 硬件无关优化流水线（含水平 GEMM 融合与子图内联），Python `Graph` 默认直连 C++ MLIR-19 `OpBuilder` 构图（`via_direct_builder=True`），并附带严格隔离的中后端参考模板 `compiler/lib/Conversion/AetherToLinalg/`。
- **实测模型矩阵（8 套真实开源权重）**：`Qwen3-0.6B`、`Qwen3-0.6B-FP8`、`Qwen2.5-0.5B-Instruct-AWQ`、`Granite-3.1-1B-A400M`（32 专家 MoE）、`Whisper-tiny`（Encoder+Decoder）、`ViT-tiny-224`、`Mamba-130M`（O(1) SSM）、`SmolVLM-256M`（图文 VLM），全部实测 Golden 对拍 `CosSim = 1.000000` 并导出原生 `.aetherbc`。
- **生态与商业工程工具链**：`torch.export`（含复合 `SymInt` SymPy AST 映射）与 36 算子 `ONNX` 导入器；`aether-compile` + `aether-analyze` 双 CLI；带 ABI 失效与 LRU 配额的 `CompileCache`；基于 `ScopedDiagCapture` 的源码高亮 `AetherCompileError`；离线权重打包器 `apply_weight_plan`；GitHub Actions CI（常规 + Clang-19 ASan/UBSan 双任务）。
- **四卷本教程体系**：已从最初规划的 7 章扩展为 **15 篇全栈 `[已验证]` 实战教程**（[tutorials/README.md](../../tutorials/README.md)，`Ch00`–`Ch14` + 附录 A 工程师速查手册）。
