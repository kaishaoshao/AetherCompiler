# 00. Aether Frontend 总体架构与严格模块化分层规范

> **状态**：正式实装版（**v1.2** · 对应 `dev/frontend` 全栈实测状态：`CTest 25/25` + `Clang-19 ASan/UBSan 25/25` + 8 套本地真实模型 + 5 套 2026 旗舰模型 Blackwell GPU 实测 + `Ch00`–`Ch16` 教程）
> **适用分支**：`dev/frontend`（从零独立开发，不受历史实验分支约束）
> **核心使命**：将来自不同入口的 AI 模型（白盒 `aether.nn`/`aether.graph` 与黑盒 `torch.export`/`ONNX`）统一下沉到一个**强类型、符号化、硬件无关、可解释执行、ABI 版本化**的标准图 IR 契约层（`aether` 方言 / `.aetherbc` 字节码），为未来未知的 NPU 中后端提供零返工的稳定输入。

---

## 1. 设计背景与核心约束

在自研 AI 芯片项目中，硬件微架构、片上 SRAM 层次、数据排布（Layout）、量化打包格式与指令集（ISA）在早期往往持续演进。如果在硬件尚未冻结时就让前端混入芯片假设，会导致中后端定型后前端被迫大规模重写。

因此，Aether Frontend 严格恪守以下 **五条工程铁律**：

1. **单一汇聚契约（Single Convergence Contract）**：所有模型入口统一收敛到唯一的前端输出层——**`aether` 强类型图方言**及其带 `BytecodeDialectInterface`（ABI v1.0）的稳定二进制产物 **`.aetherbc`（MLIR Bytecode）**。
2. **真单源直连构图（Single Source of Truth）**：Python `Graph(..., native_direct=True)` 在构图期直接驱动 C++ MLIR-19 `mlir::OpBuilder` 发射节点，并通过 `PyGraphBuilder::exportArtifact` 在 C++ 侧克隆 `ModuleOp` 执行 Pass 与导出，彻底消除双轨漂移与二次翻译开销。
3. **显式语义与零隐式魔法**：广播、跨设备传输（`aether.transfer`）、多卡集合通信（`aether.collective.*`）、状态修改副作用（`!aether.chain`）、控制流区域（`aether.cond`/`aether.while`）与权重重排计划（`aether.weight_plan`）全部在 Layer 1 显式建模。
4. **单向依赖隔离（Strict One-Way Dependency DAG）**：中后端参考模板（`compiler/lib/Conversion/AetherToLinalg/`）严格单向依赖 `AetherDialect`，前端 L0–L4 与 `bindings/` 对中后端实现零反向依赖。
5. **教程化与商业验证双闭环**：每一层代码均配套逐行精讲教程（`Ch00`–`Ch16` + 附录 A）与全自动 CTest / ASan+UBSan / Pytest / 200 轮 Fuzz / 真实权重 Golden 对拍门禁。

---

## 2. 为什么选择 Modular (MAX) 范式而非 IREE 范式

| 维度 | IREE / StableHLO 范式 | Aether (Modular / MAX 范式) | 对未知 NPU 的商业价值 |
| :--- | :--- | :--- | :--- |
| **前端 IR 形态** | 偏向低级算子分解，高阶语义易丢失 | 保留 `rms_norm`/`layer_norm`/`quant.dequantize`/`custom` 等高阶强类型原语 | 中后端可直接按芯片定制大算子融合，无需从碎算子逆向还原 |
| **动态形状** | 依赖泛化的 `?` 动态维度 | L0 `aether_sh` 命名符号代数 + `aether.assume` 值域/整除约束 | 一次编译通吃任意 Prefill/Decode 形状，并向后端透传对齐假设 |
| **权重与状态** | 易内联常量或隐式变量 | `aether.constant.external` 零拷贝引用 + `aether.weight_plan` 派生契约 + `!aether.buffer`/`!aether.chain` | 70B+ 权重零拷贝；L3 融合权重自动生成离线打包清单 |
| **扩展性** | 改写黑盒导入器成本高 | 白盒 `aether.nn` + 黑盒 `torch.export`/`ONNX` 自动子图切分 Fallback 双轨并进 | 新架构（MoE/SSM/VLM）30 分钟接入，外部模型平滑混合执行 |

---

## 3. 严格七层模块化架构与依赖 DAG

```mermaid
flowchart TB
    L7["Layer 7: 商业交付与生态入口<br/>aether-compile CLI · aether-analyze CLI · CompileCache(LRU/ABI) · 8 套真实模型"]
    L6["Layer 6: 可插拔高层框架与验证闭环<br/>aether.nn · aether.importers(torch/ONNX/Hybrid切分) · aether.distributed · aether.weights(SafeTensors/Packer) · aether.interpreter(Torch & Zero-Dep) · aether.analysis"]
    L5["Layer 5: 显式构图与统一张量层<br/>aether.graph(直连 C++ Builder / Subgraph / Cond / While / Assume) · aether.tensor(RealizationContext) · aether.diagnostics(源码高亮)"]
    L4["Layer 4: C++/Python 单源桥接层<br/>bindings/src/aether_core.cpp (nanobind · ScopedDiagCapture · inspect_bytecode)"]
    L3["Layer 3: 硬件无关前端优化流水线<br/>LegalizeRelaxedOps · SimplifyWithConstraints · EliminateIdentityOps(Reshape/Cast) · FoldWeightTranspose · FuseHorizontalMatmul · InlineCalls · AutoMixedPrecision · SpecializeShapes · ValidateDevices"]
    L2["Layer 2: 宽松前端方言 aether_r<br/>隐式广播 · -1 维度推导 · 负轴规范化"]
    L1["Layer 1: 前后端唯一契约 aether + .aetherbc<br/>36+ 强类型算子 · BytecodeDialectInterface v1.0 · aether.weight_plan · cond/while/call/assume"]
    L0["Layer 0: 自包含符号形状方言 aether_sh<br/>ConstDim / SymDim / ExprDim(规范化+公因子消元) / ShapeAttr"]
    MID["[严格隔离 · 单向依赖] 参考中后端模板<br/>compiler/lib/Conversion/AetherToLinalg (--aether-to-linalg)"]

    L7 --> L6 --> L5 --> L4 --> L3
    L3 --> L2 --> L1 --> L0
    L3 --> L1
    MID -.只读消费 .aetherbc / L1.-> L1
```

### 3.1 模块间依赖规则（CMake & Python 强制门禁）
- `AetherSHDialect`（L0）：零内部依赖，仅依赖 `MLIRIR` / `MLIRSupport`。
- `AetherDialect`（L1）：仅依赖 L0 `AetherSHDialect`。
- `AetherRDialect`（L2）：仅依赖 L0 + L1。
- `AetherTransforms`（L3）与 `AetherContract`：依赖 L0–L2，**严禁引用任何 `Conversion/` 或硬件 Target 头文件**。
- `Conversion/AetherToLinalg`（参考中后端）：单向依赖 L0–L1 与标准 MLIR `Linalg/Tensor/Func/Arith/Math`，未来芯片定型后复制为 `Conversion/AetherTo<YourNPU>/` 即可。

---

## 4. 前后端契约边界：面对未知 NPU 的“四留四不留”

### 必须留在前端契约里的 4 项扩展能力（Four Hooks）
1. **符号形状与整除约束**：`#aether_sh.sym` / `#aether_sh.expr` + `aether.assume`（将 `seq_len % 16 == 0` 等对齐知识无损传给中后端）。
2. **显式内存与通信语义**：`!aether.buffer` + `!aether.chain` + `aether.transfer` + `aether.collective.{all_reduce, all_gather, all_to_all}`。
3. **高阶语义与自定义算子逃生舱**：`aether.quant.dequantize`、`aether.custom`（带 `DictionaryAttr` 参数）、`aether.cond`/`aether.while`/`aether.call`。
4. **权重解耦与重排契约**：`aether.constant.external` + 模块级 `aether.weight_plan` + `BytecodeDialectInterface` ABI 版本号。

### 坚决不放进前端的 4 项后端决策（Four Deferrals）
1. 芯片私有数据布局（NHWC / FRACTAL_NZ / 私有分形排布）。
2. SRAM Tiling 分块尺寸、Double-Buffering 与 DMA 异步流水调度。
3. 硬件寄存器分配与具体 ISA 指令选择。
4. 芯片特定算子融合策略与片上内存地址静态规划。

---

## 5. 工程仓库结构总览

```text
AetherCompiler/
├── CMakeLists.txt & pyproject.toml         # CMake+Ninja + scikit-build-core (aether-compile / aether-analyze)
├── .github/workflows/ci.yml                # CI 双任务：常规构建验证 + Clang-19 ASan/UBSan 内存安全门禁
├── docs/frontend/00~05_*.md                # 本套权威架构与契约规范文档（v1.1 实装同步）
├── compiler/
│   ├── include/aether/ & lib/Dialect/      # L0 AetherSH · L1 Aether (ABI v1.0) · L2 AetherR
│   ├── lib/Contract/                       # .aetherbc MLIR Bytecode 读写与 SHA-256 摘要
│   ├── lib/Transforms/                     # L3 全部硬件无关 Pass 与流水线
│   ├── lib/Conversion/AetherToLinalg/      # 严格隔离的参考中后端 Lowering 模板
│   └── tools/{aether-opt, aether-contract-test}/
├── bindings/src/aether_core.cpp            # L4 nanobind 单源核心（含 ScopedDiagCapture & inspect_bytecode）
├── python/aether/
│   ├── graph/                              # L5 直连构图、IR 容器、单源分派表、符号维度代数
│   ├── tensor/                             # RealizationContext (Eager / Lazy / GraphCompile)
│   ├── nn/                                 # Module 框架、通用积木 blocks.py、量化层 quant.py
│   ├── models/                             # 8 套实测模型（Qwen3/FP8/AWQ/Granite MoE/Whisper/ViT/Mamba/SmolVLM）
│   ├── importers/                          # torch.export(复合SymInt) · 36算子ONNX · partitioner.py(混合切图Fallback)
│   ├── distributed/                        # DeviceMesh · TP/EP 切分积木
│   ├── weights/                            # WeightRegistry(SafeTensors) · packer.py(apply_weight_plan)
│   ├── interpreter/                        # AetherTorchInterpreter · 零依赖 AetherInterpreter · PrecisionDebugger
│   ├── target/                             # TargetSpec 虚拟芯片画像 · analyzer.py(.aetherbc 芯片选型分析器)
│   ├── diagnostics.py · cache.py · cli.py  # 源码高亮诊断 · LRU/ABI 磁盘缓存 · aether-compile CLI
├── tests/{mlir, python}/                   # 22 项 CTest (含 FileCheck/Contract) + 54 项 Pytest
└── tutorials/                              # 四卷本全栈实战教程（Ch00–Ch16 + 附录 A）
```
