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
    """三态统一执行上下文基类。"""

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

    def _apply_unary(self, graph_fn: Callable[[TensorValue], TensorValue], eager_fn: Callable[[Any], Any]) -> Tensor:
        ctx = current_realization_context()
        if ctx.mode == ExecutionMode.GRAPH_COMPILE or self._graph_value is not None:
            assert self._graph_value is not None
            return Tensor.from_graph_value(graph_fn(self._graph_value))
        if ctx.mode == ExecutionMode.LAZY:
            return Tensor(lazy_thunk=lambda: eager_fn(self.realize()), dtype=self.dtype, device=self.device)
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
