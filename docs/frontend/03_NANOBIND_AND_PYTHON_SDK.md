# 03. `nanobind` 单源桥接与模块化 Python SDK 设计

> **设计目标**：实现 Modular MAX 级构图性能（28 层 `Qwen3-0.6B` 完整构图 + 导出 `.aetherbc` 仅 **0.13 秒**）、真单源 C++ MLIR-19 直连构图、源码高亮诊断报错，以及白盒/黑盒双生态统一接入。

---

## 1. Layer 4：`bindings/src/aether_core.cpp`（`nanobind` 真单源引擎）

- **100% 算子绑定完备性门禁**：`test_route_a_contract_packer_importers.py` 自动化解析 `AetherOps.td` 与 `aether_core.cpp`，强制保证每一个 Layer 1 算子均已在 `PyGraphBuilder` 暴露绑定。
- **多子图与嵌套控制流构建栈**：
  - `begin_subgraph / end_subgraph / emit_call`（`frameStack`）；
  - `begin_cond / switch_cond_else / end_cond` 与 `begin_while / switch_while_body / end_while` + `emit_yield`（`regionStack`）；
  - `emit_assume` + `simplify_constraints` + `auto_mixed_precision`。
- **不可变克隆导出（`export_artifact`）**：在 C++ 侧克隆 `ModuleOp` 后再运行 Pass/特化/内联并做字节码无损往返校验，同一已编译模型可重复导出动态版、静态特化版、L3 融合版而互不污染。
- **C++ 诊断捕获（`ScopedDiagCapture`）与零源码反序列化（`inspect_bytecode`）**：
  - `ScopedDiagCapture` 通过 `mlir::ScopedDiagnosticHandler` 捕获真实 `FileLineColLoc` 与报错正文；
  - `inspect_bytecode` 直接反序列化 `.aetherbc` 导出完整图描述符供 `aether-analyze` 消费。

---

## 2. Layer 5：显式构图、三态张量与源码高亮诊断

### 2.1 `aether.graph`（真单源直连构图）
- `Graph(..., native_direct=True)` 默认在构图期直接调用 C++ `aether._core.GraphBuilder` 发射节点（`via_direct_builder=True`，零二次翻译）；
- `capture_user_loc()` 使用纯内存 `sys._getframe(2)` 链表遍历（零磁盘 I/O），将构图耗时压降至百毫秒级；
- 支持 `with g.subgraph(...)`、`ops.call(...)`、`ops.cond(...)`、`ops.while_loop(...)` 与 `ops.assume_ge/assume_le/assume_divisible(...)`。

### 2.2 `aether.tensor.RealizationContext`（三态合一执行）
支持 `Eager`（即时逐算子执行调试）、`Lazy`（延迟构图批提交）与 `GraphCompile`（静态编译导出 `.aetherbc`）三种执行上下文无缝切换。

### 2.3 `aether.diagnostics.AetherCompileError`
自动解析 C++ `ScopedDiagCapture` 与 Python 校验报错中的 `file:line`，读取真实用户 Python 源码渲染波浪线高亮定位（`^~~~`）并附带针对性修复建议（如提示插入 `ops.transfer` 或检查 `matmul` K 维）。

---

## 3. Layer 6 & Layer 7：可插拔高层子包与商业 CLI

| 模块 / CLI | 核心能力 |
| :--- | :--- |
| **`aether.nn`** | `Module` / `CompiledModel`、`blocks.py`（`PatchEmbedding2d`/`BidirectionalMHA`/`SwiGLUMLP`）、`quant.py`（`FP8BlockLinear`/`AWQInt4Linear`） |
| **`aether.models`** | 8 套真实开源模型完整白盒实现与 SafeTensors 适配器（Qwen3/FP8/AWQ/Granite MoE/Whisper/ViT/Mamba/SmolVLM） |
| **`aether.importers`** | `torch.export`（递归 SymPy AST 复合 `SymInt` 映射 + 覆盖率分析）、36 算子 `ONNX` 导入器、**`partitioner.py`（`from_torch_export_hybrid` / `from_onnx_hybrid` 自动多段 `.aetherbc` 切图 + Host CPU Fallback）** |
| **`aether.distributed`** | `DeviceMesh`、`ColumnParallelLinear`/`RowParallelLinear`、`TensorParallelSwiGLUMLP`、`ExpertParallelGraniteMoE` |
| **`aether.weights`** | `WeightRegistry`（SafeTensors 零拷贝加载 + IR 契约 100% 校验）+ `packer.py`（`extract_weight_plan` / `apply_weight_plan`） |
| **`aether-compile` CLI** | 一键导出 `<name>.aetherbc` + `<name>.mlir` + `<name>.weights_plan.json` + `<name>.manifest.json`（支持 `--specialize`/`--opt-pipeline`/`--cache-dir`） |
| **`aether-analyze` CLI** | 零源码直接分析 `.aetherbc`，输出 FLOPs、SSA Liveness 峰值 SRAM 激活、KV/SSM 状态显存与多卡通信量 |
