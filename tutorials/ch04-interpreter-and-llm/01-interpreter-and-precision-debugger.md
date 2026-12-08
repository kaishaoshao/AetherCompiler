# 4.1 节：`aether.interpreter`、强契约执行校验、`PrecisionDebugger` 与 Roofline（分函数精讲）

## 1. 这节课做什么

在未知 NPU 芯片与中后端完全不存在的阶段，用 `AetherInterpreter` 直接拓扑执行 Layer 1 `aether` IR，同时充当：
1. **前端契约活体检验器**（严格拒绝任何未合法化的 `aether_r` 算子或隐式广播）；
2. **逐算子精度调试器**（记录每节点数值范围并与 Golden 比对 `Cosine Similarity` / `Max Abs Diff`）；
3. **虚拟芯片 Roofline 静态分析器**（基于 `TargetSpec` 提前输出 FLOPs 与权重访存估算）。

## 2. 文件职责对照表

| 文件 | 职责 |
| :--- | :--- |
| `python/aether/interpreter/array_ops.py` | 零第三方依赖的确定性 `RefTensor` 与严格算子参考实现。 |
| `python/aether/interpreter/engine.py` | `AetherInterpreter`、`register_custom_ref` 装饰器、`PrecisionDebugger`。 |
| `python/aether/target/spec.py` | `TargetSpec` 虚拟芯片描述与 `analyze_roofline()`。 |

## 3. 分函数深度精讲

### 3.1 `AetherInterpreter.__init__(graph_ir, weights, debugger)`（`engine.py`）
- **双门禁防护**：构造时强制检查 `graph_ir.is_legalized == True` 并调用 `graph_ir.verify_contract()`。这意味着任何绕过前端流水线、残留 `aether_r.*` 的非法图根本无法启动执行。

### 3.2 `AetherInterpreter._bind_symbols(runtime_inputs)`（`engine.py`）
- **职责**：将实际运行时输入张量的具体维度绑定到图签名中的 `SymbolicDim`。
- **关键不变量**：
  - 静态维必须与实际输入完全相等（如 `hidden == 16`）；
  - 若多个输入共享同一符号（例如 `input_ids: [batch, seq_len]` 与 `k_cache: [batch, max_seq, kv_heads, head_dim]` 共享 `"batch"`），绑定冲突时立即抛出 `Conflicting binding for symbol 'batch'` 异常！

### 3.3 `AetherInterpreter.execute(*inputs)` 与 `_dispatch(op, env, sym_bindings)`（`engine.py`）
- **`execute()`**：按拓扑序遍历 `self.graph_ir.ops`，在 `env` 字典中维护所有 SSA 值的运行期张量/Buffer/Chain，并在每个张量产出后触发 `self.debugger.on_tensor(op, out_val)`。
- **`_dispatch()`**：
  - `aether.constant.external`：按 `weight_name` 从外部 `self.weights` 字典零拷贝取值；
  - `aether.add` / `aether.mul`：调用 `ref_add` / `ref_mul`，**内部 `assert a.shape == b.shape`**，从运行时再次锁死“Layer 1 绝无隐式广播”的契约；
  - `aether.broadcast_to` / `aether.reshape`：用 `d.evaluate(sym_bindings)` 把符号目标形状实时求值为具体整数元组，再执行显式广播/重塑；
  - `aether.custom`：根据 `op.attrs["symbol"]` 查找 `@register_custom_ref` 注册表并透传 `parameters`。

### 3.4 `analyze_roofline(ir, sym_bindings, target)`（`target/spec.py`）
- 遍历优化后的 `aether` IR：累加 `aether.constant.external` 权重字节数、按 `2 * B * M * K * N` 精确计算每个 `aether.matmul` 的 FLOPs，并输出算术强度（Arithmetic Intensity），提前量化 Prefill（算力受限）与 Decode（带宽受限）的理论瓶颈。

## 4. 验证步骤

```bash
PYTHONPATH=python pytest -q tests/python/test_frontend_end_to_end.py -k "mlp_interpreter_and_roofline"
```
