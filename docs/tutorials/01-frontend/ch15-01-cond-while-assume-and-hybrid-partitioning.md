# 第 15 章：进阶 IR——结构化控制流（`cond`/`while`）、L0 符号约束（`assume`）、自动混合精度与黑盒自动子图切分 `[已验证]`

> **本章实测门禁**：`CTest 22/22`（含本地 **Clang-19 ASan + UBSan 22/22 全绿**）· `Pytest 54/54`（含 `test_advanced_ir_cf_constraints_partition.py` 5/5）

在商业推理部署中，除了常规直通计算图外，还经常面对四类高阶挑战：**动态分支/循环（Early-Exit、投机解码、端到端自回归循环）**、**面向 NPU Tiling 的符号对齐与上下界假设**、**计算密集算子自动混合精度（BF16/FP16 + FP32 Norm/Softmax）**，以及**外部黑盒模型含少量不支持后处理算子（如 `TopK`）时的自动切图与 CPU Fallback**。本章完整拆解这四项进阶 IR 能力。

---

## 15.1 结构化控制流：`aether.cond` / `aether.while` / `aether.yield`

### 1. TableGen 区域定义与强契约校验
在 [AetherOps.td](../../src/frontend/include/aether/Dialect/Aether/AetherOps.td) 中，我们引入标准 MLIR 多 Region 控制流算子：
- `aether.cond`：接收标量 `i1/bool` 谓词张量，携带 `thenRegion` 与 `elseRegion` 两个单块区域，均以 `aether.yield` 终结；
- `aether.while`：接收初始状态列表（`Tensor` / `Buffer` / `!aether.chain`），携带 `condRegion`（yield 单个标量 `i1` 谓词）与 `bodyRegion`（yield 下一轮迭代状态）。

[AetherDialect.cpp](../../src/frontend/lib/Dialect/Aether/AetherDialect.cpp) 中的 `CondOp::verify()` 与 `WhileOp::verify()` 强制保证：
1. 谓词必须是静态元素数为 1 的 `i1/bool` 张量；
2. `then/else` 或 `body` 的 `aether.yield` 数量与类型必须与外层 Result 类型 1:1 严格一致；
3. `!aether.chain` 自动贯通分支与循环体，确保 KV Cache / State Buffer 副作用在控制流内绝不乱序。

### 2. Python 侧直连构图与双解释器执行
```python
# 条件分支：根据标量 bool 谓词在 silu / relu 间切换，自动串联 !aether.chain
(y,) = ops.cond(pred, then_fn=lambda: ops.silu(x), else_fn=lambda: ops.relu(x))

# 结构化循环：跨迭代携带 (acc, counter) 与隐式 !aether.chain
final_x, final_cnt = ops.while_loop(
    [x_in, cnt0],
    cond_fn=lambda acc, c: ops.custom("test.lt_three", [c], [pred_ty])[0],
    body_fn=lambda acc, c: [ops.add(acc, x_in), ops.custom("test.inc_one", [c], [step_ty])[0]],
)
```
以上代码通过 [graph.py](../../src/frontend/python/aether/graph/graph.py) 与 [aether_core.cpp](../../bindings/src/aether_core.cpp)（`begin_cond/switch_cond_else/end_cond`、`begin_while/switch_while_body/end_while`）直接写入原生 C++ MLIR-19 `.aetherbc`，并在 `AetherTorchInterpreter` 与零依赖纯 Python `AetherInterpreter` 中均精确执行。

---

## 15.2 L0 符号约束（`aether.assume`）与 `--aether-simplify-constraints`

为了让未来的 NPU 中后端安全地做对齐分块（Tiling）与消除边界 Mask，我们引入声明式约束算子 `aether.assume`：

```python
ops.assume_ge("batch", 1)
ops.assume_divisible("seq_len", 16)
```

配套的 C++ Pass **`SimplifyWithConstraintsPass`**（[FrontendOptPasses.cpp](../../src/frontend/lib/Transforms/FrontendOptPasses.cpp)）在编译期完成两件事：
1. **自相矛盾检测**：若同一图内同时声明 `batch >= 32` 与 `batch <= 16`（或 `eq = 10` 与 `divisible_by 16`），直接在编译期报 `contradictory aether.assume bounds` 并终止编译；
2. **约束驱动符号代数化简**：
   - 当 `seq_len % 16 == 0` 时，自动将 `mul(ceildiv(seq_len, 16), 16) → seq_len`、`mod(seq_len, 16) → 0`、`ceildiv(seq_len, 16) → floordiv(seq_len, 16)`；
   - 当 `batch >= 1` 时，自动将 `max(batch, 1) → batch`；
3. **运行期契约保护**：双解释器在执行 `aether.assume` 时实时核对输入张量实际维度，一旦违约立即抛出 `ValueError("Runtime shape violates aether.assume ...")`。

---

## 15.3 L3 连续 Reshape/Cast 折叠与自动混合精度（`--aether-auto-mixed-precision`）

- **`EliminateIdentityOpsPass` 增强**：新增 `Reshape(Reshape(x)) → Reshape(x)` 合并与无损宽化往返 `Cast` 折叠（如 `f16 → f32 → f16`、`bf16 → f32 → bf16` 直接回退原张量）；
- **`AutoMixedPrecisionPass` (`--aether-auto-mixed-precision="dtype=bf16"`)**：自动将 `f32` `aether.matmul` 降为 `bf16` / `f16` 计算并插入显式 `aether.cast` 边界，同时**严格保留 `aether.rms_norm` / `aether.layer_norm` / `aether.softmax` 在 `f32` 精度**以防数值溢出。

---

## 15.4 黑盒导入器自动子图切分与 CPU Fallback（`HybridPartitionedModel`）

真实客户的 PyTorch / ONNX 模型常夹杂少数后处理或动态稀疏算子（例如 `torch.topk`、`ONNX TopK`、`ArgMax`）。[partitioner.py](../../src/frontend/python/aether/importers/partitioner.py) 实现了全自动拓扑切图器：

```python
from aether.importers import from_torch_export_hybrid, from_onnx_hybrid

# 模型结构：Linear -> LayerNorm -> SiLU  -->  torch.topk (Fallback)  -->  Linear -> Softmax
hybrid = from_torch_export_hybrid(model, (x_ex,), dynamic_shapes={"x": {0: batch_dim}})
print(hybrid.report())
# PartitionReport(aether_subgraphs=2, fallback_nodes=1, offload_ratio=0.83+, total_bytecode_bytes=...)

# 无缝混合执行（2 个原生 .aetherbc 子图 + 1 个 Host CPU Fallback 节点）
(actual,) = hybrid.execute(x_test)  # 与原始 PyTorch 模型对拍 CosSim = 1.000000!
```

---

## 本章实测命令

```bash
ctest --test-dir build --output-on-failure  # 22/22 PASSED
TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONPATH=python:/home/kaikai/learn/models/.pydeps \
  /home/kaikai/work/venv-ta/bin/python3 -m pytest -v \
  tests/python/test_advanced_ir_cf_constraints_partition.py
```
