"""Layer 6 neural network Module framework (Modular `max.nn` inspired)."""

from __future__ import annotations

from typing import Any, Sequence

from aether.dtype import DType, DeviceRef
from aether.graph import BufferType, Graph, GraphModuleIR, TensorType, TensorValue, Weight, ops


class CompiledModel:
    """前端编译产物封装：持有标准 Layer 1 `aether` IR，可导出文本/摘要或送入解释器。"""

    def __init__(self, ir: GraphModuleIR):
        if not ir.is_legalized:
            raise ValueError("CompiledModel must hold a legalized Layer 1 aether IR")
        self.ir = ir

    def dump_ir(self) -> str:
        return self.ir.dump_mlir()

    def content_digest(self) -> str:
        return self.ir.content_digest()

    def load_interpreter(self, weights: dict[str, Any]):
        from aether.interpreter import AetherInterpreter

        return AetherInterpreter(self.ir, weights=weights)


class Module:
    """所有神经网络层的基类，支持将 forward() 追踪并编译为标准 Layer 1 aether IR。"""

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.forward(*args, **kwargs)

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError

    def compile(
        self,
        *input_types: TensorType | BufferType,
        name: str | None = None,
    ) -> CompiledModel:
        graph_name = name or self.__class__.__name__.lower()
        with Graph(graph_name, list(input_types)) as g:
            out = self.forward(*g.inputs)
            if isinstance(out, (tuple, list)):
                g.output(*out)
            else:
                g.output(out)
        return CompiledModel(g.build_ir(run_pipeline=True))


class Embedding(Module):
    def __init__(
        self,
        vocab_size: int,
        hidden_size: int,
        weight_name: str,
        dtype: DType = DType.f32,
        device: DeviceRef | None = None,
    ):
        self.weight = Weight(
            name=weight_name,
            dtype=dtype,
            shape=(vocab_size, hidden_size),
            device=device or DeviceRef.NPU(0),
        )

    def forward(self, input_ids: TensorValue) -> TensorValue:
        table = ops.constant_external(self.weight)
        return ops.embedding(input_ids, table)


class RMSNorm(Module):
    def __init__(
        self,
        hidden_size: int,
        weight_name: str,
        eps: float = 1e-6,
        dtype: DType = DType.f32,
        device: DeviceRef | None = None,
    ):
        self.eps = eps
        self.weight = Weight(
            name=weight_name,
            dtype=dtype,
            shape=(hidden_size,),
            device=device or DeviceRef.NPU(0),
        )

    def forward(self, x: TensorValue) -> TensorValue:
        w = ops.constant_external(self.weight)
        return ops.rms_norm(x, w, eps=self.eps)


class Linear(Module):
    """无偏置或带偏置线性层，权重存储为 [in_features, out_features]（或外部按约定转置）。"""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        weight_name: str,
        bias_name: str | None = None,
        dtype: DType = DType.f32,
        device: DeviceRef | None = None,
    ):
        dev = device or DeviceRef.NPU(0)
        self.weight = Weight(
            name=weight_name, dtype=dtype, shape=(in_features, out_features), device=dev
        )
        self.bias = (
            Weight(name=bias_name, dtype=dtype, shape=(out_features,), device=dev)
            if bias_name
            else None
        )

    def forward(self, x: TensorValue) -> TensorValue:
        w = ops.constant_external(self.weight)
        y = ops.matmul(x, w)
        if self.bias is not None:
            b = ops.constant_external(self.bias)
            y = ops.add(y, b)
        return y
