# 4.1 节：`aether.interpreter`、强契约执行校验、`PrecisionDebugger` 与 Roofline（完整代码 + 难点拆解）

## 1. 这节课做什么

在未知 NPU 芯片中后端完全不存在的阶段，用 **`AetherInterpreter`** 直接拓扑执行 Layer 1 `aether` IR，并配齐 **`PrecisionDebugger`**（逐算子数值追踪）与 **`analyze_roofline`**（虚拟芯片理论算力/访存评估），让前端从第 1 个月就拥有端到端可执行、可调优、可对拍的工程闭环：

```text
Layer 1 aether IR (.aetherbc / GraphModuleIR)
  ├──▶ AetherInterpreter._bind_symbols()   (检查静态维匹配 + 共享符号零冲突)
  ├──▶ AetherInterpreter._dispatch()       (拓扑执行 + 严格无广播 assert + Buffer 原地更新)
  ├──▶ PrecisionDebugger.on_tensor()       (每算子 min/max 追踪 + CosineSim/MaxAbsDiff 对拍)
  └──▶ aether.analysis.analyze_roofline()    (按 VirtualNPU TargetSpec 估算 FLOPs 与权重字节数)
```

---

## 2. 核心代码实现（附逐行注释）

| 文件 | 职责 |
| :--- | :--- |
| `src/frontend/python/aether/interpreter/engine.py` | 实现 `AetherInterpreter`、`register_custom_ref`、`PrecisionDebugger`。 |
| `src/frontend/python/aether/interpreter/array_ops.py` | 零第三方依赖的 `RefTensor` 与严格无广播算子参考实现。 |
| `src/frontend/python/aether/analysis/spec.py` | 虚拟芯片 `TargetSpec` 能力描述与 `analyze_roofline()`。 |

### A. 强契约解释器核心：`src/frontend/python/aether/interpreter/engine.py`

```python
class AetherInterpreter:
    """拓扑执行 Layer 1 `aether` IR，充当未知 NPU 后端出现前的前端契约活体检验器。"""

    def __init__(self, graph_ir: GraphModuleIR, weights: dict[str, RefTensor], debugger=None):
        # 【双门禁保护】绝不允许绕过前端 Pass、直接把带 aether_r.* 的未合法化图喂进解释器！
        if not graph_ir.is_legalized:
            raise ValueError("AetherInterpreter only executes legalized Layer 1 aether IR")
        graph_ir.verify_contract()
        self.graph_ir = graph_ir
        self.weights = weights
        self.debugger = debugger

    def _bind_symbols(self, runtime_inputs: tuple[RefTensor, ...]) -> dict[str, int]:
        """根据实际运行期张量形状求解符号绑定表，并严格检测共享符号冲突。"""
        bindings: dict[str, int] = {}
        # 过滤掉图入口隐式注入的 !aether.chain，只对真实张量/Buffer 参数做绑定。
        non_chain_args = [
            (name, ty)
            for name, ty in zip(self.graph_ir.arg_names, self.graph_ir.arg_types)
            if not isinstance(ty, ChainType)
        ]
        if len(runtime_inputs) != len(non_chain_args):
            raise ValueError(f"Expected {len(non_chain_args)} runtime inputs, got {len(runtime_inputs)}")

        for (_, ty), arr in zip(non_chain_args, runtime_inputs):
            if len(arr.shape) != ty.rank:
                raise ValueError(f"Rank mismatch: expected {ty.rank}, got {len(arr.shape)}")
            for dim_expr, actual_dim in zip(ty.shape, arr.shape):
                if isinstance(dim_expr, StaticDim):
                    # 静态维必须精确匹配（例如 hidden=16 传成 12 立刻报错）
                    if dim_expr.value != actual_dim:
                        raise ValueError(f"Static dim mismatch: expected {dim_expr.value}, got {actual_dim}")
                elif isinstance(dim_expr, SymbolicDim):
                    # 【核心检查】若两个输入共享同名符号（如 input_ids 与 kv_cache 共享 "batch"），
                    # 两次绑定出的整数必须完全一致，否则立即报冲突错误！
                    if dim_expr.name in bindings and bindings[dim_expr.name] != actual_dim:
                        raise ValueError(
                            f"Conflicting binding for symbol '{dim_expr.name}': "
                            f"{bindings[dim_expr.name]} vs {actual_dim}"
                        )
                    bindings[dim_expr.name] = actual_dim
        return bindings

    def execute(self, *inputs: RefTensor) -> list[RefTensor]:
        sym_bindings = self._bind_symbols(inputs)
        env: dict[str, Any] = {}

        # 初始化 SSA 环境表：张量/Buffer 绑定实际对象，!aether.chain 注入初始令牌。
        in_iter = iter(inputs)
        for name, ty in zip(self.graph_ir.arg_names, self.graph_ir.arg_types):
            env[name] = "<chain_0>" if isinstance(ty, ChainType) else next(in_iter)

        # 按拓扑序逐条解释执行，每个产出张量自动上报给 PrecisionDebugger。
        for op in self.graph_ir.ops:
            outs = self._dispatch(op, env, sym_bindings)
            for res_name, out_val in zip(op.results, outs):
                env[res_name] = out_val
                if self.debugger and isinstance(out_val, RefTensor):
                    self.debugger.on_tensor(op, out_val)

        # 返回结果时自动过滤掉出口 !aether.chain，只把用户数据张量交给调用方。
        return [
            env[name]
            for name, ty in zip(self.graph_ir.output_names, self.graph_ir.output_types)
            if not isinstance(ty, ChainType)
        ]

    def _dispatch(self, op: OpRecord, env: dict[str, Any], sym_bindings: dict[str, int]) -> list[Any]:
        args = [env[a] for a in op.operands]

        if op.name == "aether.constant.external":
            wname = op.attrs["weight_name"]
            if wname not in self.weights:
                raise KeyError(f"External weight '{wname}' not found in WeightRegistry")
            return [self.weights[wname]]
        # 注意：ref_add / ref_mul 内部都有 `assert a.shape == b.shape`，
        # 运行期二次锁死“Layer 1 绝不允许隐式广播”！
        if op.name == "aether.add": return [ref_add(args[0], args[1])]
        if op.name == "aether.mul": return [ref_mul(args[0], args[1])]
        if op.name == "aether.silu": return [ref_silu(args[0])]
        if op.name == "aether.matmul": return [ref_matmul(args[0], args[1])]
        if op.name == "aether.rms_norm": return [ref_rms_norm(args[0], args[1], float(op.attrs["eps"]))]
        if op.name == "aether.softmax": return [ref_softmax(args[0], int(op.attrs["axis"]))]
        if op.name == "aether.embedding": return [ref_embedding(args[0], args[1])]
        if op.name == "aether.broadcast_to":
            # 利用当前运行的 sym_bindings 把符号目标形状求值为具体整数元组！
            target_shape = tuple(d.evaluate(sym_bindings) for d in op.result_types[0].shape)
            return [args[0].broadcast_to(target_shape)]
        if op.name == "aether.reshape":
            target_shape = tuple(d.evaluate(sym_bindings) for d in op.result_types[0].shape)
            return [args[0].reshape(target_shape)]
        if op.name == "aether.transpose":
            return [args[0].transpose(op.attrs["perm"])]
        if op.name == "aether.custom":
            sym = op.attrs["symbol"]
            if sym not in _CUSTOM_HANDLERS:
                raise KeyError(f"No reference handler registered for custom op '{sym}'")
            return _CUSTOM_HANDLERS[sym](*args, **op.attrs.get("parameters", {}))
        raise NotImplementedError(f"Unsupported op in AetherInterpreter: {op.name}")
```

### B. 虚拟芯片 Roofline 静态估算：`src/frontend/python/aether/analysis/spec.py`

```python
def analyze_roofline(ir: GraphModuleIR, sym_bindings: Mapping[str, int], target: TargetSpec = VIRTUAL_NPU_V0) -> RooflineReport:
    """芯片架构未定型前，直接扫描 Layer 1 aether IR 估算理论算力与权重访存。"""
    total_flops = 0
    total_weight_bytes = 0
    op_counts: dict[str, int] = {}

    for op in ir.ops:
        op_counts[op.name] = op_counts.get(op.name, 0) + 1
        if op.name == "aether.constant.external":
            ty = op.result_types[0]
            elems = 1
            for d in ty.shape:
                elems *= d.evaluate(sym_bindings)
            total_weight_bytes += int(elems * ty.dtype.itemsize_bytes)
        elif op.name == "aether.matmul":
            l_dims = [d.evaluate(sym_bindings) for d in op.operand_types[0].shape]
            r_dims = [d.evaluate(sym_bindings) for d in op.operand_types[1].shape]
            batch = 1
            for b in l_dims[:-2]:
                batch *= b
            m, k, n = l_dims[-2], l_dims[-1], r_dims[-1]
            # 矩阵乘 [M, K] x [K, N] 的标准浮点乘加数 = 2 * B * M * K * N
            total_flops += 2 * batch * m * k * n

    ai = (total_flops / total_weight_bytes) if total_weight_bytes > 0 else 0.0
    return RooflineReport(target.name, total_flops, total_weight_bytes, op_counts, ai)
```

---

## 3. 难点与工程注意事项

1. **为什么要在解释器里“故意”加上 `assert a.shape == b.shape` 而不是偷懒复用 NumPy/PyTorch 的隐式广播？**
   - 如果解释器允许 `ref_add` 隐式广播，那么哪天 `LegalizeRelaxedOps` 漏插了一条 `aether.broadcast_to`，单测居然还会绿灯通过——直到半年后 NPU 后端严格按同形状做 Elementwise Kernel 时才爆炸！在解释器层同步强制执行无广播断言，能把契约漏洞提前半年拦截。
2. **关于 `aether.reshape` 里的代数维度求值**：
   - `aether_r.reshape(["batch", -1, 2])` 合法化后会把 `-1` 变成 `AlgebraicDim("floordiv", mul(batch, 8), mul(batch, 2))`；执行时 `d.evaluate({"batch": 3})` 自动算出 `24 // 6 = 4`，全程不需要在 IR 里插任何运行时 shape 计算 Op！
3. **如何平滑切到 PyTorch / GPU 加速解释器？**
   - `AetherInterpreter` 的 `_dispatch` 严格面向抽象算子接口；在 Phase 2 跑 Qwen2.5-0.5B 等真实 5 亿参数模型时，只需把 `RefTensor` 替换为 `torch.Tensor` 适配后端即可秒级推理，上层 IR 与 `execute()` 调度逻辑一行不改。

---

## 4. 验证步骤

```bash
PYTHONPATH=python python3 -m pytest -v tests/python/test_frontend_end_to_end.py -k "mlp_interpreter_and_roofline"
```
