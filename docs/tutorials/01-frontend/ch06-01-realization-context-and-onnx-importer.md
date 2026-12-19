# 第 6 章 · 小节 01：三态执行上下文 `RealizationContext` 与 `ONNX (Opset 14-21)` 商业导入器

> **状态标记**：`[已验证]`（已通过 `tests/python/test_ab_realization_onnx_whisper.py` 全部 3 项端到端与多 Batch 动态形状数值对拍测试）
> **前置要求**：完成 [第 5 章 · 小节 02](../ch05-real-models/02-deepseek-moe-and-torch-export.md)
> **本节源码文件**：
> - `src/frontend/python/aether/graph/dim.py`（结合律常量合并与递归 `floordiv` 符号消元）
> - `src/frontend/python/aether/tensor/realization.py`（Modular MAX 风格 `Eager / Lazy / GraphCompile` 三态统一 `Tensor`）
> - `src/frontend/python/aether/importers/onnx_importer.py`（`ONNX → aether_r → aether` 导入器 + 商业覆盖率分析门禁）

---

## 本节学习目标

在前面五章里，我们已经用 `aether.nn` 和 `torch.export` 跑通了纯 LLM（Mini-Llama、真实 Qwen3-0.6B、DeepSeek-V3 MoE Block）。但是，一个**真正商业化**的 AI 编译器前端还必须解决两个核心痛点：

1. **研发调试 vs 生产编译的割裂**：
   - 算法工程师在写新算子/新模型时，希望像 PyTorch 一样**逐行 `Eager` 调试**并随时打印中间张量；
   - 加载百亿参数模型结构时，希望 **`Lazy` 延迟求值**避免初始化阶段 OOM；
   - 上线部署到 NPU 时，又必须切换为 **`GraphCompile` 全图符号追踪**，产出零 Eager 副作用的 Layer 1 `aether` IR。
   - Modular MAX 的解法是 **`RealizationContext` 三态统一执行上下文**——**同一份面向 `Tensor` 的模型代码，一字不改，在三种上下文之间无缝切换！**
2. **存量工业生态（CV / 语音 / 边缘推理）的 ONNX 资产迁移**：
   - 大量视觉与语音模型以 `.onnx` 文件形式交付。商业前端必须提供：
     - **导入前覆盖率诊断门禁**（`analyze_onnx_coverage`）：在真正编译前就报告支持率、算子直方图与未支持算子清单；
     - **完整降阶流水线**（`from_onnx`）：将 `Conv / Gemm / Gelu / LayerNormalization / Reshape / Transpose` 全部降级到统一的 Layer 1 `aether` 严格方言，且**自动保留 ONNX 的动态符号维 `dim_param`**（如 `["batch", 3, 6, 6]`）！

---

## Step 1：先补齐符号维度代数的两把关键利器（`src/frontend/python/aether/graph/dim.py`）

### 为什么 ONNX `Conv2d → Reshape([0, -1]) → Gemm` 会击穿朴素符号代数？

看一个真实 CV+MLP 网络的形状流：
1. 输入 `x` 的符号形状是 `[batch, 3, 6, 6]`；
2. 经过 `Conv2d(3 -> 4, kernel=3, padding=1)` 后，形状变成 `[batch, 4, 6, 6]`；
3. 接下来 ONNX 用 `Reshape(shape=[0, -1])` 把后三维展平为二维向量送给 `Gemm(weight=[144, 5])`：
   - ONNX 规范规定 `0` 表示“沿用输入对应维”，所以第 0 维解析为 `batch`；
   - 第 1 维是 `-1`，总元素数 $N = \text{batch} \times 4 \times 6 \times 6$，已知维乘积 $K = \text{batch}$，因此推导出的第 1 维是：
     $$\text{inferred} = \left\lfloor \frac{(((\text{batch} \times 4) \times 6) \times 6)}{\text{batch}} \right\rfloor$$
4. **致命踩坑**：如果 `AlgebraicDim.canonical` 没有做**结合律常量合并**，`total` 会一直保持左嵌套树 `mul(mul(mul(batch, 4), 6), 6)`，而不是 `mul(batch, 144)`！此时 `floordiv(total, batch)` 无法消去公因子 `batch`，紧接着下游 `Gemm` 的静态契约检查就会报错：
   ```text
   ValueError: matmul contraction dim mismatch: floordiv(mul(mul(mul(batch, 4), 6), 6), batch) vs 144
   ```

### 完整实现：`src/frontend/python/aether/graph/dim.py`（结合律合并 + 递归公因子消元）

我们在 `src/frontend/python/aether/graph/dim.py`（以及 C++ 侧 `src/frontend/lib/Dialect/AetherSH/AetherSHDialect.cpp` 同步镜像）加入两段规范化规则：

```python
# src/frontend/python/aether/graph/dim.py（核心新增部分 + 完整 canonical 逻辑）
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Optional, Union

_COMMUTATIVE_OPS = frozenset({"add", "mul", "min", "max"})


def _try_cancel_factor(expr: Dim, divisor: Dim) -> Optional[Dim]:
    """尝试在乘积表达式 `expr` 中递归消去精确因子 `divisor`。

    例如：
    - `_try_cancel_factor(mul(batch, 144), batch)` -> `StaticDim(144)`
    - `_try_cancel_factor(mul(mul(batch, seq), 144), batch)` -> `mul(seq, 144)`
    - `_try_cancel_factor(mul(batch, 12), 4)` -> `mul(batch, 3)`
    """
    # 命中精确相等：x / x = 1
    if expr == divisor:
        return StaticDim(1)
    # 两端均为静态常量且整除：直接求商
    if isinstance(expr, StaticDim) and isinstance(divisor, StaticDim):
        if divisor.value != 0 and expr.value % divisor.value == 0:
            return StaticDim(expr.value // divisor.value)
        return None
    # 沿乘法树递归向左/右子树消去因子，并重新规范化剩余乘积
    if isinstance(expr, AlgebraicDim) and expr.op == "mul":
        left_cancel = _try_cancel_factor(expr.lhs, divisor)
        if left_cancel is not None:
            return AlgebraicDim.canonical("mul", left_cancel, expr.rhs)
        right_cancel = _try_cancel_factor(expr.rhs, divisor)
        if right_cancel is not None:
            return AlgebraicDim.canonical("mul", expr.lhs, right_cancel)
    return None
```

紧接着在 `AlgebraicDim.canonical` 中增加第 4、5 步规范化：

```python
        # 4. 结合律常量合并：
        #    mul(mul(x, c1), c2) -> mul(x, c1 * c2)
        #    add(add(x, c1), c2) -> add(x, c1 + c2)
        #    并将常量因子统一推向最右侧：mul(mul(x, c1), y) -> mul(mul(x, y), c1)
        if op == "mul" and isinstance(lhs, AlgebraicDim) and lhs.op == "mul":
            if isinstance(lhs.rhs, StaticDim):
                if isinstance(rhs, StaticDim):
                    return cls.canonical("mul", lhs.lhs, StaticDim(lhs.rhs.value * rhs.value))
                return cls.canonical("mul", cls.canonical("mul", lhs.lhs, rhs), lhs.rhs)
        if op == "add" and isinstance(lhs, AlgebraicDim) and lhs.op == "add":
            if isinstance(lhs.rhs, StaticDim) and isinstance(rhs, StaticDim):
                return cls.canonical("add", lhs.lhs, StaticDim(lhs.rhs.value + rhs.value))

        # 5. 符号公因子消元：floordiv(mul(batch, 144), batch) -> 144
        if op == "floordiv":
            cancelled = _try_cancel_factor(lhs, rhs)
            if cancelled is not None:
                return cancelled
```

> **工程难点解析**：
> - `mul(mul(x, c1), y) -> mul(mul(x, y), c1)` 这一行非常精妙：当出现 `batch * 4 * seq * 6` 时，常量因子 `4` 自动冒泡到最右侧，接着遇到 `6` 直接合并成 `24`，结果恒定为 `mul(mul(batch, seq), 24)`！
> - 我们同步把完全相同的 `tryCancelFactor` 与结合律合并写进了 C++ `src/frontend/lib/Dialect/AetherSH/AetherSHDialect.cpp` 的 `ExprDimAttr::getCanonical`，保证 Python SDK 与 C++ MLIR 方言拥有**100% 一致的符号代数语义**。

---

## Step 2：实现 Modular MAX 风格三态执行上下文（`src/frontend/python/aether/tensor/realization.py`）

把下面的**完整零省略代码**写入 `src/frontend/python/aether/tensor/realization.py`：

```python
"""Modular MAX-style RealizationContext (Eager / Lazy / GraphCompile unified execution).

同一份模型代码，不改一行即可在三种上下文间无缝切换：
  1. EagerContext        : 每步算子立即在参考引擎上求值，支持交互打印调试；
  2. LazyContext         : 延迟构建微图，直到显式 .realize() 才真正分配与计算（大模型初始化不爆内存）；
  3. GraphCompileContext : 禁止中途 .realize()，全量追踪为符号化 Layer 1 `aether` IR！
"""

from __future__ import annotations

from contextvars import ContextVar
from enum import Enum
from typing import Any, Callable, Sequence

from aether.dtype import DType, DeviceRef
from aether.graph import Graph, TensorType, TensorValue, ops


class ExecutionMode(str, Enum):
    EAGER = "eager"
    LAZY = "lazy"
    GRAPH_COMPILE = "graph_compile"


class RealizationContext:
    """三态统一执行上下文基类：基于 Python ContextVar 实现协程与线程安全的动态作用域。"""

    mode: ExecutionMode

    def __init__(self) -> None:
        self._token = None

    def __enter__(self) -> RealizationContext:
        self._token = _CURRENT_REALIZATION_CTX.set(self)
        return self

    def __exit__(self, *exc: Any) -> None:
        if self._token is not None:
            _CURRENT_REALIZATION_CTX.reset(self._token)
            self._token = None


class EagerContext(RealizationContext):
    mode = ExecutionMode.EAGER


class LazyContext(RealizationContext):
    mode = ExecutionMode.LAZY


class GraphCompileContext(RealizationContext):
    mode = ExecutionMode.GRAPH_COMPILE


# 默认处于 EagerContext，保证用户交互式探索零门槛
_CURRENT_REALIZATION_CTX: ContextVar[RealizationContext] = ContextVar(
    "AETHER_REALIZATION_CTX", default=EagerContext()
)


def current_realization_context() -> RealizationContext:
    return _CURRENT_REALIZATION_CTX.get()


class Tensor:
    """统一前端张量：在 Eager/Lazy 模式下持有数据或延迟求值闭包；在 GraphCompile 模式下代理 TensorValue。"""

    def __init__(
        self,
        *,
        data: Any = None,
        graph_value: TensorValue | None = None,
        lazy_thunk: Callable[[], Any] | None = None,
        dtype: DType = DType.f32,
        device: DeviceRef | None = None,
    ):
        self._data = data
        self._graph_value = graph_value
        self._lazy_thunk = lazy_thunk
        self.dtype = dtype
        self.device = device or DeviceRef.NPU(0)

    @classmethod
    def from_torch(cls, t: Any, device: DeviceRef | None = None) -> Tensor:
        import torch

        dmap = {
            torch.float32: DType.f32,
            torch.float16: DType.f16,
            torch.bfloat16: DType.bf16,
            torch.int64: DType.i64,
        }
        return cls(data=t, dtype=dmap.get(t.dtype, DType.f32), device=device or DeviceRef.NPU(0))

    @classmethod
    def from_graph_value(cls, val: TensorValue) -> Tensor:
        return cls(graph_value=val, dtype=val.type.dtype, device=val.type.device)

    @property
    def is_realized(self) -> bool:
        """查询当前张量是否已经物化到内存（Lazy 模式下未调用 .realize() 前恒为 False）。"""
        return self._data is not None

    @property
    def shape(self) -> tuple[Any, ...]:
        if self._graph_value is not None:
            return self._graph_value.type.shape
        if self._data is not None:
            return tuple(self._data.shape)
        return tuple(self.realize().shape)

    def realize(self) -> Any:
        """强制物化张量数据；在 GraphCompileContext 中严禁调用（防止破坏符号追踪）。"""
        ctx = current_realization_context()
        if ctx.mode == ExecutionMode.GRAPH_COMPILE or self._graph_value is not None:
            raise RuntimeError(
                "Cannot call .realize() inside GraphCompileContext; "
                "symbolic tensors are compiled into Layer 1 aether IR without eager evaluation."
            )
        if self._data is None:
            assert self._lazy_thunk is not None
            self._data = self._lazy_thunk()
            self._lazy_thunk = None
        return self._data

    def _apply_unary(
        self,
        graph_fn: Callable[[TensorValue], TensorValue],
        eager_fn: Callable[[Any], Any],
    ) -> Tensor:
        ctx = current_realization_context()
        # 1. 编译态：零计算，直接向当前 Graph 发射 IR 算子
        if ctx.mode == ExecutionMode.GRAPH_COMPILE or self._graph_value is not None:
            assert self._graph_value is not None
            return Tensor.from_graph_value(graph_fn(self._graph_value))
        # 2. 延迟态：捕获闭包 thunk，绝不触发底层算子求值
        if ctx.mode == ExecutionMode.LAZY:
            return Tensor(
                lazy_thunk=lambda: eager_fn(self.realize()),
                dtype=self.dtype,
                device=self.device,
            )
        # 3. 急切态：立即执行并缓存物化结果
        return Tensor(data=eager_fn(self.realize()), dtype=self.dtype, device=self.device)

    def _apply_binary(
        self,
        other: Tensor,
        graph_fn: Callable[[TensorValue, TensorValue], TensorValue],
        eager_fn: Callable[[Any, Any], Any],
    ) -> Tensor:
        ctx = current_realization_context()
        if ctx.mode == ExecutionMode.GRAPH_COMPILE or self._graph_value is not None or other._graph_value is not None:
            assert self._graph_value is not None and other._graph_value is not None
            return Tensor.from_graph_value(graph_fn(self._graph_value, other._graph_value))
        if ctx.mode == ExecutionMode.LAZY:
            return Tensor(
                lazy_thunk=lambda: eager_fn(self.realize(), other.realize()),
                dtype=self.dtype,
                device=self.device,
            )
        return Tensor(data=eager_fn(self.realize(), other.realize()), dtype=self.dtype, device=self.device)

    def __add__(self, other: Tensor) -> Tensor:
        return self._apply_binary(other, ops.add, lambda a, b: a + b)

    def __mul__(self, other: Tensor) -> Tensor:
        return self._apply_binary(other, ops.mul, lambda a, b: a * b)

    def __matmul__(self, other: Tensor) -> Tensor:
        import torch

        return self._apply_binary(other, ops.matmul, lambda a, b: torch.matmul(a, b))

    def silu(self) -> Tensor:
        import torch.nn.functional as F

        return self._apply_unary(ops.silu, F.silu)

    def gelu(self, approximate: str = "none") -> Tensor:
        import torch.nn.functional as F

        return self._apply_unary(
            lambda v: ops.gelu(v, approximate=approximate),
            lambda a: F.gelu(a, approximate=approximate),
        )

    def relu(self) -> Tensor:
        import torch.nn.functional as F

        return self._apply_unary(ops.relu, F.relu)

    def scale(self, factor: float) -> Tensor:
        return self._apply_unary(lambda v: ops.scale(v, factor), lambda a: a * factor)


def compile_tensor_fn(
    fn: Callable[..., Tensor],
    input_types: Sequence[TensorType],
    *,
    name: str = "compiled_fn",
):
    """将面向统一 Tensor 编写的同一份函数追踪编译为标准 Layer 1 CompiledModel。"""
    from aether.nn import CompiledModel

    with GraphCompileContext():
        with Graph(name, list(input_types)) as g:
            sym_tensors = [Tensor.from_graph_value(v) for v in g.inputs]  # type: ignore[arg-type]
            out = fn(*sym_tensors)
            assert out._graph_value is not None
            g.output(out._graph_value)
    return CompiledModel(g.build_ir(run_pipeline=True))
```

### 避坑指南：`GraphCompileContext` 的安全红线

- **为什么在 `GraphCompileContext` 里调用 `.realize()` 必须立刻抛出 `RuntimeError`？**
  在编译器前端中，用户可能在模型 `forward()` 里误写了 `if x.realize().sum() > 0:` 这样的**数据依赖控制流（Data-Dependent Control Flow）**。如果静默容忍，编译出来的计算图会错误地把某一次具体输入的分支硬编码进 NPU 二进制里！强制抛错可以第一时间把隐蔽的“图断裂”问题暴露在编译期。

---

## Step 3：实现 `ONNX (Opset 14-21)` 覆盖率诊断器与导入器（`src/frontend/python/aether/importers/onnx_importer.py`）

把下面的**完整零省略代码**写入 `src/frontend/python/aether/importers/onnx_importer.py`：

```python
"""Layer 6 Importer: ONNX (Opset 14-21) -> `aether_r` -> `aether` + Coverage Analyzer."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from aether.dtype import DType, DeviceRef
from aether.graph import Graph, TensorType, Weight, ops
from aether.nn import CompiledModel

SUPPORTED_ONNX_OPS = frozenset({
    "Add",
    "Mul",
    "MatMul",
    "Gemm",
    "Relu",
    "Gelu",
    "Conv",
    "LayerNormalization",
    "Reshape",
    "Transpose",
    "Softmax",
    "Gather",
    "Constant",
})


@dataclass(frozen=True)
class OnnxCoverageReport:
    total_nodes: int
    supported_nodes: int
    coverage_ratio: float
    op_histogram: dict[str, int]
    unsupported_ops: dict[str, int]


def _load_onnx_proto(model_or_path: Any):
    import onnx

    if isinstance(model_or_path, (str, Path)):
        return onnx.load(str(model_or_path))
    return model_or_path


def analyze_onnx_coverage(model_or_path: Any) -> OnnxCoverageReport:
    """商业导入前诊断：输出 ONNX 模型的算子分布、前端支持率与未支持算子清单。"""
    model = _load_onnx_proto(model_or_path)
    hist: dict[str, int] = {}
    unsupported: dict[str, int] = {}
    supported_cnt = 0
    for node in model.graph.node:
        op_t = node.op_type
        hist[op_t] = hist.get(op_t, 0) + 1
        if op_t in SUPPORTED_ONNX_OPS:
            supported_cnt += 1
        else:
            unsupported[op_t] = unsupported.get(op_t, 0) + 1
    total = len(model.graph.node)
    ratio = (supported_cnt / total) if total > 0 else 1.0
    return OnnxCoverageReport(total, supported_cnt, ratio, hist, unsupported)


def _onnx_elem_type_to_aether(elem_type: int) -> DType:
    from onnx import TensorProto

    mapping = {
        TensorProto.FLOAT: DType.f32,
        TensorProto.FLOAT16: DType.f16,
        TensorProto.BFLOAT16: DType.bf16,
        TensorProto.INT64: DType.i64,
        TensorProto.INT32: DType.i32,
        TensorProto.INT8: DType.i8,
        TensorProto.UINT8: DType.u8,
        TensorProto.BOOL: DType.bool,
    }
    if elem_type not in mapping:
        raise TypeError(f"Unsupported ONNX TensorProto elem_type={elem_type}")
    return mapping[elem_type]


def _get_attr(node: Any, name: str, default: Any = None) -> Any:
    import onnx.helper as helper

    for attr in node.attribute:
        if attr.name == name:
            return helper.get_attribute_value(attr)
    return default


def from_onnx(
    model_or_path: Any,
    *,
    name: str | None = None,
    device: DeviceRef | None = None,
    sym_override: Mapping[str, list[int | str]] | None = None,
) -> tuple[CompiledModel, dict[str, Any]]:
    """将 ONNX (Opset 14-21) 模型统一下降到 Layer 1 `aether` IR + 外部权重字典。

    所有权重 (initializer) 自动转为 aether.constant.external（零内联），
    动态维度 (dim_param) 自动映射为 #aether_sh.sym<...>。
    """
    import numpy as np
    from onnx import numpy_helper
    import torch

    dev = device or DeviceRef.NPU(0)
    model = _load_onnx_proto(model_or_path)
    graph_proto = model.graph

    # 1. 提取全部 initializer 权重为 NumPy 数组（不把大权重写死进 IR 文本！）
    init_arrays: dict[str, np.ndarray] = {
        init.name: numpy_helper.to_array(init) for init in graph_proto.initializer
    }
    init_names = set(init_arrays.keys())

    # 2. 识别用户输入（排除 initializer）并保留 ONNX 动态符号 dim_param
    user_inputs = []
    input_types: list[TensorType] = []
    for vi in graph_proto.input:
        if vi.name in init_names:
            continue
        tt = vi.type.tensor_type
        dtype = _onnx_elem_type_to_aether(tt.elem_type)
        if sym_override and vi.name in sym_override:
            dims = list(sym_override[vi.name])
        else:
            dims = []
            for idx, d in enumerate(tt.shape.dim):
                if d.dim_param:
                    dims.append(d.dim_param)
                elif d.dim_value > 0:
                    dims.append(int(d.dim_value))
                else:
                    dims.append(f"{vi.name}_d{idx}")
        user_inputs.append(vi.name)
        input_types.append(TensorType(dtype, dims, device=dev))

    weights: dict[str, Any] = {}
    graph_name = name or (graph_proto.name or "onnx_model")

    with Graph(graph_name, input_types) as g:
        env: dict[str, Any] = dict(zip(user_inputs, g.inputs))
        const_arrays: dict[str, np.ndarray] = dict(init_arrays)

        def get_val(vname: str):
            if vname in env:
                return env[vname]
            if vname in init_arrays:
                arr = init_arrays[vname]
                t = torch.from_numpy(np.array(arr, copy=True))
                weights[vname] = t
                a_dtype = _onnx_elem_type_to_aether(
                    next(i.data_type for i in graph_proto.initializer if i.name == vname)
                )
                val = ops.constant_external(Weight(vname, a_dtype, tuple(arr.shape), device=dev))
                env[vname] = val
                return val
            raise KeyError(f"ONNX value '{vname}' not found")

        for node in graph_proto.node:
            op_t = node.op_type
            ins = list(node.input)
            outs = list(node.output)

            if op_t == "Constant":
                arr = numpy_helper.to_array(_get_attr(node, "value"))
                const_arrays[outs[0]] = arr
                t = torch.from_numpy(np.array(arr, copy=True))
                weights[outs[0]] = t
                a_dtype = DType.i64 if arr.dtype == np.int64 else DType.f32
                env[outs[0]] = ops.constant_external(Weight(outs[0], a_dtype, tuple(arr.shape), device=dev))
            elif op_t == "Add":
                env[outs[0]] = ops.add(get_val(ins[0]), get_val(ins[1]))
            elif op_t == "Mul":
                env[outs[0]] = ops.mul(get_val(ins[0]), get_val(ins[1]))
            elif op_t == "MatMul":
                env[outs[0]] = ops.matmul(get_val(ins[0]), get_val(ins[1]))
            elif op_t == "Gemm":
                # ONNX Gemm: Y = alpha * A' @ B' + beta * C（显式降级为 transpose + matmul + scale + add）
                a_val, b_val = get_val(ins[0]), get_val(ins[1])
                if int(_get_attr(node, "transA", 0)):
                    a_val = ops.transpose(a_val, [1, 0])
                if int(_get_attr(node, "transB", 0)):
                    b_val = ops.transpose(b_val, [1, 0])
                y = ops.matmul(a_val, b_val)
                alpha = float(_get_attr(node, "alpha", 1.0))
                if alpha != 1.0:
                    y = ops.scale(y, alpha)
                if len(ins) > 2 and ins[2]:
                    c_val = get_val(ins[2])
                    beta = float(_get_attr(node, "beta", 1.0))
                    if beta != 1.0:
                        c_val = ops.scale(c_val, beta)
                    y = ops.add(y, c_val)
                env[outs[0]] = y
            elif op_t == "Relu":
                env[outs[0]] = ops.relu(get_val(ins[0]))
            elif op_t == "Gelu":
                approx = _get_attr(node, "approximate", b"none")
                if isinstance(approx, bytes):
                    approx = approx.decode("utf-8")
                env[outs[0]] = ops.gelu(get_val(ins[0]), approximate=approx)
            elif op_t == "LayerNormalization":
                x_val, scale_val = get_val(ins[0]), get_val(ins[1])
                bias_val = get_val(ins[2]) if len(ins) > 2 and ins[2] else None
                eps = float(_get_attr(node, "epsilon", 1e-5))
                env[outs[0]] = ops.layer_norm(x_val, scale_val, bias_val, eps=eps)
            elif op_t == "Conv":
                x_val, w_val = get_val(ins[0]), get_val(ins[1])
                b_val = get_val(ins[2]) if len(ins) > 2 and ins[2] else None
                strides = list(_get_attr(node, "strides", [1] * (x_val.type.rank - 2)))
                pads = list(_get_attr(node, "pads", [0] * (2 * (x_val.type.rank - 2))))
                dilations = list(_get_attr(node, "dilations", [1] * (x_val.type.rank - 2)))
                groups = int(_get_attr(node, "group", 1))
                if x_val.type.rank == 3:
                    env[outs[0]] = ops.conv1d(
                        x_val, w_val, b_val,
                        stride=strides[0], padding=pads[0], dilation=dilations[0], groups=groups,
                    )
                elif x_val.type.rank == 4:
                    env[outs[0]] = ops.conv2d(
                        x_val, w_val, b_val,
                        stride=(strides[0], strides[1]),
                        padding=(pads[0], pads[1]),
                        dilation=(dilations[0], dilations[1]),
                        groups=groups,
                    )
                else:
                    raise NotImplementedError(f"ONNX Conv rank {x_val.type.rank} not supported")
            elif op_t == "Reshape":
                x_val = get_val(ins[0])
                if ins[1] not in const_arrays:
                    raise ValueError(f"ONNX Reshape requires constant shape tensor: {ins[1]}")
                raw_shape = [int(v) for v in const_arrays[ins[1]].tolist()]
                # ONNX 约定 0 表示沿用输入对应维（包括符号维！）
                resolved = [
                    x_val.type.shape[idx] if v == 0 else v for idx, v in enumerate(raw_shape)
                ]
                # 触发 Step 1 的符号公因子消元：floordiv(mul(batch, 144), batch) -> 144
                if -1 in resolved:
                    from aether.graph.dim import AlgebraicDim, Dim, StaticDim
                    neg_idx = resolved.index(-1)
                    total: Dim = StaticDim(1)
                    for d in x_val.type.shape:
                        total = AlgebraicDim.canonical("mul", total, d)
                    known: Dim = StaticDim(1)
                    for i, v in enumerate(resolved):
                        if i != neg_idx:
                            known = AlgebraicDim.canonical("mul", known, Dim.of(v))
                    inferred = AlgebraicDim.canonical("floordiv", total, known)
                    resolved[neg_idx] = inferred
                env[outs[0]] = ops.reshape(x_val, resolved)
            elif op_t == "Transpose":
                x_val = get_val(ins[0])
                perm = list(_get_attr(node, "perm", list(reversed(range(x_val.type.rank)))))
                env[outs[0]] = ops.transpose(x_val, perm)
            elif op_t == "Softmax":
                axis = int(_get_attr(node, "axis", -1))
                env[outs[0]] = ops.softmax(get_val(ins[0]), axis=axis)
            elif op_t == "Gather":
                axis = int(_get_attr(node, "axis", 0))
                if axis != 0:
                    raise NotImplementedError("ONNX Gather currently supports axis=0 (embedding)")
                env[outs[0]] = ops.embedding(get_val(ins[1]), get_val(ins[0]))
            else:
                raise NotImplementedError(f"ONNX op '{op_t}' is not yet lowered by Aether")

        g.output(*(env[o.name] for o in graph_proto.output))

    return CompiledModel(g.build_ir(run_pipeline=True)), weights
```

---

## Step 4：亲自验证（已实测输出）

运行 `tests/python/test_ab_realization_onnx_whisper.py`：

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
PYTHONPATH=python:/home/kaikai/learn/models/.pydeps \
/home/kaikai/work/venv-ta/bin/python3 -m pytest -v tests/python/test_ab_realization_onnx_whisper.py
```

实测输出：
```text
tests/python/test_ab_realization_onnx_whisper.py::test_realization_context_eager_lazy_compile_parity PASSED [ 33%]
tests/python/test_ab_realization_onnx_whisper.py::test_onnx_importer_conv2d_gemm_gelu_and_coverage PASSED [ 66%]
tests/python/test_ab_realization_onnx_whisper.py::test_real_whisper_tiny_encoder_decoder_if_downloaded PASSED [100%]
============================== 3 passed in 2.51s ===============================
```

下一节我们将用刚补齐的 `Conv1d + LayerNorm + GELU` 与双符号维度，直接加载真实的 **`openai/whisper-tiny`** 语音识别模型做 Encoder+Decoder 双图编译与精度对拍！→ [小节 02：真实跨模态语音模型 `openai/whisper-tiny`](./02-whisper-tiny-encoder-decoder.md)
