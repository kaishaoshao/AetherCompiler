# 00. Aether Frontend 总体架构与严格模块化分层规范

> **状态**：正式定稿（v1.0）
> **适用分支**：`dev/frontend`（从零独立开发，不受历史实验分支约束）
> **核心使命**：将来自不同入口的 AI 模型（白盒 `aether.nn`/`aether.graph` 与黑盒 `torch.export`/`ONNX`）统一下沉到一个**强类型、符号化、硬件无关、可解释执行**的标准图 IR 契约层（`aether` 方言 / `.aetherbc` 字节码），为未来未知的 NPU 中后端提供零返工的稳定输入。

---

## 1. 设计背景与核心约束

在自研 AI 芯片项目中，硬件微架构、片上 SRAM 层次、数据排布（Layout）、量化打包格式与指令集（ISA）往往在早期仍处于演进状态。如果在硬件尚未冻结时就让前端混入芯片假设，会导致中后端定型后前端被迫大规模重写。

因此，Aether Frontend 确立以下 **五条工程铁律**：

1. **单一汇聚契约（Single Convergence Contract）**：所有模型入口统一收敛到唯一的前端输出层——**`aether` 强类型图方言**及其稳定二进制产物 **`.aetherbc`（MLIR Bytecode）**。
2. **零硬件臆测（Zero Hardware Speculation）**：前端不预设芯片片上存储层级、不写死私有 Layout、不做硬件相关算子融合与显存静态分配；只保留通用的**逻辑设备标签（`DeviceRef`）**、**通用元数据扩展槽（`metadata`）**、**自定义算子口（`aether.custom`）** 与 **能力查询接口（`TargetSpec`）**。
3. **严格单向依赖（Strict Acyclic Layering）**：模块之间严格按层级单向依赖，禁止任何反向依赖或跨层穿透，保证任意一层可独立编译、独立测试、独立替换。
4. **商业级单核 + 教程化渐进（Single Core, Layered Tutorials）**：教程与商业代码共用同一套真实底座，每一章教程都在 CI 中作为回归测试执行，既降低团队上手成本，又确保商业质量。
5. **Clean-Room 商业合规**：架构范式深度吸收 Modular (MAX) 的分层图编译器思想（区别于 IREE 的过早降阶范式），所有 C++/MLIR/Python 代码基于 Apache-2.0（LLVM/MLIR）与 BSD-3-Clause（`nanobind`）完全自主实现，无任何专有许可污染。

---

## 2. 为什么选择 Modular (MAX) 范式而非 IREE 范式

| 架构维度 | IREE 扁平导入范式 (`torch-mlir/onnx → StableHLO → Linalg`) | Aether / Modular 分层图契约范式 (`Python/Importer → aether_r → aether + aether_sh`) |
| :--- | :--- | :--- |
| **模型统一汇聚点** | 依赖外部通用 IR（StableHLO/TOSA），语义扩展受上游掣肘 | 自有强类型 **`aether`** 图 IR，自主掌控商业 LLM 与异构计算语义 |
| **动态形状建模** | 依赖 `?`（`kDynamic`）+ 额外形状推导子图 | 一等公民 **符号维度（Static / Symbolic / Algebraic）**，编译期静态证明形状等价 |
| **状态与副作用** | 纯值语义 Tensor，KV Cache 原地更新与集合通信表达困难 | 原生 **`!aether.buffer`**（可变内存）+ **`!aether.chain`**（显式副作用序令牌） |
| **大模型权重管理** | 易与常量属性耦合，百 GB 权重编译期内存压力大 | **`aether.constant.external`** 严格图权分离，零拷贝对接 SafeTensors/GGUF |
| **无芯片期验证** | 需走完整 CPU Lowering 链路，调试定位困难 | 内置 **`aether.interpreter`** 直接拓扑执行 `aether` IR，内置逐算子精度调试器 |
| **开发体验** | 离线 AOT 为主，调试割裂 | **`RealizationContext`** 统一 Eager 调试、Lazy 构建与 AOT 符号编译 |

---

## 3. 严格七层模块化架构与依赖 DAG

为了最大化模块化、严格隔离未知的 NPU 中后端，Aether Frontend 划分为 **7 个物理与逻辑完全解耦的层次**：

```mermaid
flowchart TD
    subgraph L6["Layer 6: 用户编程与生态导入层 (Python SDK)"]
        direction LR
        M_NN["aether.nn<br/>(Module / LLM Layers)"]
        M_IMP["aether.importers<br/>(torch.export / ONNX)"]
        M_SHD["aether.sharding<br/>(DeviceMesh / Placement)"]
        M_WGT["aether.weights<br/>(SafeTensors / GGUF mmap)"]
    end

    subgraph L5["Layer 5: 统一执行与构图层 (Python)"]
        M_TEN["aether.tensor<br/>(Tensor + RealizationContext)"]
        M_GRP["aether.graph<br/>(Graph / Dim / Weight / ops.*)"]
    end

    subgraph L4["Layer 4: 高性能语言桥接层 (C++ / nanobind)"]
        M_NB["bindings/ -> aether._core<br/>(TableGen JSON 自动生成 + Location 透传 + DLPack)"]
    end

    subgraph L3["Layer 3: 前端变换与合法化层 (C++ / MLIR Transforms)"]
        M_PASS["Frontend Pass Pipeline<br/>LegalizeRelaxedOps -> Canonicalize/CSE -> ChainOpt -> SymbolicOpt -> SafeConstFold -> ValidateDevices"]
    end

    subgraph L2["Layer 2: 宽松前端方言 (C++ / MLIR)"]
        M_R["aether_r Dialect (~28 Ops)<br/>隐式广播 / 负轴 / -1 Reshape / 多态 Matmul"]
    end

    subgraph L1["Layer 1: 核心强类型图契约层 (C++ / MLIR) ★ 前后端唯一分界线"]
        M_CORE["aether Dialect (~115 Ops) + OpInterfaces<br/>Tensor / Buffer / Chain / Opaque / ConstantExternal / Custom"]
        M_BC["Contract Layer: .aetherbc MLIR Bytecode + Version + ContentDigest + TargetSpec"]
    end

    subgraph L0["Layer 0: 纯符号形状基础设施 (C++ / MLIR, 零外部方言依赖)"]
        M_SH["aether_sh Dialect<br/>Static / Symbolic / Algebraic DimExprAttr + ShapeAttr + Shape Ops"]
    end

    subgraph VERIFY["当前闭环 (无 NPU 时)"]
        M_INT["aether.interpreter<br/>(仅消费 Layer 1 aether IR)<br/>PyTorch/NumPy 后端 + PrecisionDebugger"]
    end

    subgraph FUTURE["未来未知 NPU 中后端 (完全解耦)"]
        M_NPU["NPU Midend & Backend<br/>(仅消费 Layer 1 .aetherbc 契约)<br/>Layout / Fusion / Tiling / MemoryPlan / CodeGen"]
    end

    M_NN --> M_TEN --> M_GRP
    M_SHD --> M_TEN
    M_WGT --> M_GRP
    M_IMP --> M_GRP
    M_GRP --> M_NB
    M_NB --> M_R
    M_NB --> M_CORE
    M_R --> M_PASS
    M_PASS --> M_CORE
    M_R --> M_CORE
    M_CORE --> M_SH
    M_CORE --> M_BC
    M_BC --> M_INT
    M_BC -.->|"唯一稳定契约边界"| M_NPU
```

### 3.1 模块间依赖规则（CMake & Python 强制门禁）

| 模块层 | 允许依赖 | 严禁依赖 | 独立交付物 |
| :--- | :--- | :--- | :--- |
| **L0 `AetherSH`** | 仅 MLIR Core | `Aether`, `AetherR`, Python, Target | `libAetherSHDialect.a` |
| **L1 `Aether` + `Contract`** | `AetherSH`, MLIR Core | `AetherR`, Python, 具体硬件后端 | `libAetherDialect.a`, `libAetherContract.a` |
| **L2 `AetherR`** | `Aether`, `AetherSH`, MLIR Core | Python, Passes | `libAetherRDialect.a` |
| **L3 `Transforms`** | `AetherR`, `Aether`, `AetherSH`, `TargetSpec` | Python, 具体硬件 Kernel/Runtime | `libAetherTransforms.a`, `aether-opt` |
| **L4 `bindings` (`_core`)** | L0~L3, `nanobind` | Python 上层 SDK (`aether.nn` 等) | `_core.so` + `_core/*.pyi` |
| **L5 `aether.graph` / `tensor`** | `_core`, `dtype`, `target` | `importers`, `interpreter`（仅 Eager 通过接口注入） | 纯 Python 包 |
| **L6 `importers` / `interpreter` / `nn`** | L5 公共 API | 禁止 `importers` 与 `interpreter` 互相依赖 | 可插拔 Python 子包 |

---

## 4. 前后端契约边界：面对未知 NPU 的“四留四不留”

为了确保未来无论芯片团队最终选定脉动阵列、SIMT、向量引擎还是多 Die 架构，前端都不必推倒重来，特确立 **“四留四不留”** 边界原则：

### 必须留在前端契约里的 4 项扩展能力（Four Hooks）
1. **逻辑设备抽象（`#aether.device<"npu", 0>`）**：仅表达“算子归属哪个逻辑设备”以及“何处发生跨设备 `aether.transfer`”，不绑定物理拓扑或片上总线协议。
2. **通用类型元数据槽（`metadata: DictionaryAttr`）**：挂在 `!aether.tensor` / `!aether.buffer` 末尾的可选字典；前端默认为空 `{}`，未来中后端可无侵入附加 Layout、MemorySpace、Tiling、Quantization 注解。
3. **一等自定义算子（`aether.custom`）**：承载符号名 `symbol`、静态参数字典 `parameters`、可变输入输出以及可选 `chain`，既可用于当前 LLM 的融合大算子（如 FlashAttention/PagedAttention），也可无缝对接未来 NPU 手写微核。
4. **声明式虚拟芯片能力接口（`TargetSpec`）**：前端仅通过只读查询接口获知设备支持的 DType（如是否支持 `bf16`/`fp8`）与累加精度，绝不硬编码特定芯片参数。

### 坚决不放进前端的 4 项后端决策（Four Deferrals）
1. 坚决不写死硬件私有 Layout（如通道对齐分块、特定矩阵转置排布）；
2. 坚决不做面向硬件特性的算子融合（如 Epilogue Fusion、SRAM Tile Fusion）；
3. 坚决不做静态物理显存地址规划与 Buffer 复用（前端只表达逻辑 `buffer` 与 `chain` 语义）；
4. 坚决不绑定特定二进制可执行文件格式或驱动 Runtime API（前端产出止步于版本化 `.aetherbc`）。

---

## 5. 工程仓库结构总览

```text
AetherCompiler/                         # 分支: dev/frontend
├── CMakeLists.txt                      # 顶层 CMake + Ninja 构建入口
├── pyproject.toml                      # scikit-build-core 商业 Python 打包配置
├── LICENSE                             # Apache-2.0
├── README.md                           # 架构总览与快速入门
├── docs/frontend/                      # ★ 全套模块化设计文档 (00~05)
├── compiler/                           # ★ C++17/20 MLIR 核心 (L0~L3)
│   ├── include/aether/
│   │   ├── Dialect/{AetherSH,Aether,AetherR}/
│   │   ├── Interfaces/
│   │   ├── Transforms/
│   │   ├── Target/
│   │   └── Contract/
│   ├── lib/
│   └── tools/aether-opt/
├── bindings/                           # ★ nanobind 自动绑定层 (L4)
│   ├── tblgen/                         # mlir-tblgen JSON -> nanobind C++ & .pyi
│   └── src/
├── python/aether/                      # ★ 模块化 Python SDK (L5~L6)
│   ├── _core/
│   ├── dtype/
│   ├── target/
│   ├── graph/
│   ├── tensor/
│   ├── sharding/
│   ├── nn/
│   ├── weights/
│   ├── importers/{torch_export,onnx}/
│   └── interpreter/
├── tutorials/                          # ★ 7 章渐进式实战教程 (CI 全验证)
├── tests/                              # L1(lit) / L2(pytest) / L3(e2e LLM) / L4(bench)
└── .github/workflows/frontend-ci.yml
```
