# 3.2 节：`aether.graph` 与 `aether.nn`（符号维、隐式 Chain 与 `Module.compile` 分函数精讲）

## 1. 这节课做什么

构建 Modular (MAX) 风格的模块化 Python SDK（Layer 5 & Layer 6）：
- 开发者可以用自然运算符（`Dim("past") + Dim("seq")`、`x + self.o_proj(attn)`）写模型；
- `Graph` 自动完成 **符号参数收集、源码行号捕获、外部权重去内联、隐式 `!aether.chain` 串联**；
- `Module.compile(symbolic_types)` 一键把模型下降到经过验证的 Layer 1 `aether` IR。

## 2. 文件职责对照表

| 文件 | 职责 |
| :--- | :--- |
| `python/aether/dtype.py` | 叶子类型 `DType`（含字节宽）与逻辑设备 `DeviceRef`。 |
| `python/aether/graph/dim.py` | `Dim` / `StaticDim` / `SymbolicDim` / `AlgebraicDim` 及 `broadcast_shapes`。 |
| `python/aether/graph/types.py` | `TensorType`、`BufferType`、`ChainType`、`Weight`（图权分离描述符）。 |
| `python/aether/graph/graph.py` | `Graph` 上下文管理器、`capture_user_loc()` 与隐式 Chain 串联机制。 |
| `python/aether/graph/ops.py` | 发射 `aether_r` / `aether` IR 的高层算子函数集。 |
| `python/aether/nn/module.py` | `Module`、`CompiledModel`、`Embedding`、`RMSNorm`、`Linear`。 |

## 3. 分函数深度精讲

### 3.1 `AlgebraicDim.canonical(op, lhs, rhs)`（`graph/dim.py`）
- **职责**：与 C++ `ExprDimAttr::getCanonical` 保持完全镜像的代数规范化（常量折叠、交换律字典序排列、单位元/零元消除），确保 Python 侧写 `Dim("seq") + Dim("batch") == Dim("batch") + Dim("seq")` 恒为 `True`。

### 3.2 `capture_user_loc()`（`graph/graph.py`）
- **职责**：遍历 `inspect.stack()[2:]`，跳过位于 `/python/aether/` 内部的框架帧，返回**第一个属于用户业务代码的文件名与行号**。每条 `OpRecord` 均自动记录 `loc`，导出 MLIR 时自动生成 `loc("user_model.py":42:0)`。

### 3.3 `Graph.__init__()` 与 `Graph.add_weight()`（`graph/graph.py`）
- **`__init__`**：
  1. 自动扫描所有输入 `TensorType`/`BufferType` 的 `free_symbols()`，汇总为排序后的 `sym_params`（如 `["batch", "seq_len"]`）；
  2. 在图入口自动追加一个 `%in_chain: !aether.chain` 作为 `self._current_chain` 初始令牌。
- **`add_weight(weight)`**：只把 `weight.name` 与 `TensorType` 记入 `self._external_weights` 并发射 `aether.constant.external`，**不触发任何内存分配或磁盘读取**，因此 70B 大模型构图瞬间完成。

### 3.4 `Graph.emit_op(..., has_side_effect=False)`（`graph/graph.py`）
- **隐式 Chain 串联核心**：
  - 当 `has_side_effect=True`（如 KV Cache 原地写或带状态的 `aether.custom`）时，自动把 `self._current_chain` 追加到 `operands` 末尾，并在 `result_types` 末尾追加一个 `ChainType()`；
  - 发射完毕后，自动将返回的新 `ChainValue` 赋给 `self._current_chain`，只把数据结果返回给调用者。
  - **效果**：用户写 Python 模型时完全不需要手动传 `ch0, ch1, ch2`，但编译出的 IR 中却拥有 100% 严格的副作用依赖链！

### 3.5 `Module.compile(*input_types, name=None)`（`nn/module.py`）
- **职责**：打开 `with Graph(graph_name, list(input_types)) as g:`，把符号化的 `g.inputs` 喂给 `self.forward(...)`，收集返回值调用 `g.output(...)`，最后调用 `g.build_ir(run_pipeline=True)` 完成合法化、设备校验与契约检查，封装为 `CompiledModel` 返回。

## 4. 验证步骤（本机可直接跑通）

```bash
PYTHONPATH=python pytest -q tests/python/test_frontend_end_to_end.py -k "legalize or cross_device"
```
