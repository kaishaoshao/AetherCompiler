# 03. `nanobind` 自动绑定与模块化 Python SDK 设计

> **设计目标**：兼顾商业级构图性能（大模型构图 `< 1.5s`）、IDE 完整类型提示、Eager/Compile 同源开发体验以及 PyTorch/ONNX 生态接入，同时保持各子包边界清晰、高度模块化。

---

## 1. Layer 4：高性能 `nanobind` 绑定与 TableGen 自动代码生成

### 1.1 自动生成流水线（零手写样板代码）

摒弃笨重的官方 MLIR Python C-API 包装层，采用 **`mlir-tblgen --dump-json` → Python 生成器 → `nanobind` C++ + `.pyi` 类型存根**：

```text
compiler/include/aether/Dialect/*/*.td
            │
            ▼  (CMake 构建期自动调用 mlir-tblgen --dump-json)
      build/tblgen/*.json
            │
            ▼  (bindings/tblgen/gen_nanobind.py)
  ├── build/bindings/gen_aether_sh.cpp   (nanobind 直接调 C++ OpBuilder::create<OpT>)
  ├── build/bindings/gen_aether.cpp
  ├── build/bindings/gen_aether_r.cpp
  └── python/aether/_core/*.pyi          (PEP-484 类型存根，IDE 补全 & mypy 静态检查)
```

### 1.2 核心桥接能力
- **`MLIRContext` 生命周期隔离**：封装线程安全的 `Context` 管理，支持多线程并发构图不互相踩踏。
- **Python 源码位置透传（`FileLineColLoc`）**：每次构图调用自动回溯首个非 `aether/` 内部调用帧，挂入 MLIR `Operation::getLoc()`，任何 C++ Verifier 或下游报错均直接定位到用户 Python 源码行。
- **DLPack 零拷贝互操作**：直接对接 PyTorch / NumPy / SafeTensors 内存缓冲区。

---

## 2. Layer 5：显式构图（`aether.graph`）与统一张量（`aether.tensor`）

### 2.1 `aether.graph`（底层白盒构图 API）
- `Graph` 上下文管理器（基于 `contextvars.ContextVar`）：隐式维护当前 `OpBuilder`、外部权重注册表以及当前 `!aether.chain` 令牌，对用户隐藏繁琐的 Chain 传递，同时在 IR 中保留精确副作用序。
- `Dim` 代数体系：`StaticDim`、`SymbolicDim`、`AlgebraicDim`，支持自然运算符 `+`, `-`, `*`, `//`, `%`。
- `Weight` 描述符：仅在 IR 中发射 `aether.constant.external`，不触发权重内存加载。
- `ops.*`：与 `aether_r` / `aether` 一一对应的强类型构图函数，并支持 `ops.custom(...)`。

### 2.2 `aether.tensor` + `RealizationContext`（三态合一执行模型）

```mermaid
stateDiagram-v2
    [*] --> EagerContext : 默认交互调试
    [*] --> LazyContext : 大模型初始化 (延迟分配)
    [*] --> GraphCompileContext : model.compile()

    EagerContext --> Executed : 离开上下文/读取数据时调用 Interpreter
    LazyContext --> Executed : 仅在被读取或权重覆盖时触发
    GraphCompileContext --> AetherIR : 禁止中途 Realize，完整导出 aether IR / .aetherbc
```

- 同一份 `aether.nn.Module` 的 `forward()` 方法，**不改一行代码**即可在 Eager 模式下单步打印张量调试，也能通过 `model.compile(symbolic_types)` 编译为符号化 `.aetherbc`。

---

## 3. Layer 6：可插拔上层子包（严格解耦）

### 3.1 `aether.nn`（高可读神经网络模块库）
- 提供 `Module`、`@module_dataclass`、`Linear`、`Embedding`、`RMSNorm`、`LayerNorm`、`RotaryEmbedding`、`KVCache`、`Sequential`、`ModuleList`。
- 支持声明式图重写接口（供高级用户在构图后按模式替换子图）。

### 3.2 `aether.sharding`（逻辑分布式抽象，可插拔）
- 独立模块，不侵入 `aether.graph` 核心：
  - `DeviceMesh("npu", shape=(2, 4), axis_names=("dp", "tp"))`
  - `Placement`：`Replicated` / `Sharded(dim)` / `Partial(reduce_op)`
  - 根据 Op 的 Sharding 传播规则自动插入 `aether.distributed.allreduce.sum` / `allgather` / `reduce_scatter`。

### 3.3 `aether.weights`（大模型零拷贝权重管理）
- 对接 `safetensors`（优先）与 `GGUF` 的 mmap 零拷贝视图；
- 提供 `WeightRegistry`，支持按逻辑 `DeviceMesh` 切片读取权重，以及编译前检查 IR 外部权重清单与磁盘文件是否完全匹配。

### 3.4 `aether.importers`（商业生态统一导入，汇入 `aether_r`）
- **`torch_export` 导入器**：接收 `torch.export.export(model, args, dynamic_shapes=...)` 产出的 Core ATen `ExportedProgram`，将符号维度映射为 `aether_sh.sym`，将参数映射为 `aether.constant.external`，将算子统一发射到 `aether_r`，复用同一套 `LegalizeRelaxedOps` 流水线！
- **`onnx` 导入器**：解析 Opset 14~21，处理 `external_data` 大模型权重与常见 Shape 子图折叠，同样发射到 `aether_r`。
- **商业诊断能力**：导入前输出**算子支持率报告**；对暂不支持的长尾算子支持自动切分或包装为 `aether.custom`。
