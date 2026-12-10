"""Layer 6 neural network Module framework (with native C++ MLIR-19 `.aetherbc` export & Conv2d)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from aether.dtype import DType, DeviceRef
from aether.graph import BufferType, Graph, GraphModuleIR, TensorType, TensorValue, Weight, ops
from aether.graph.native_bridge import NativeMLIRArtifact, lower_ir_to_native_mlir


class CompiledModel:
    """前端编译产物封装：持有标准 Layer 1 `aether` IR，支持一键导出原生 C++ MLIR-19 `.aetherbc` 字节码。"""

    def __init__(self, ir: GraphModuleIR):
        if not ir.is_legalized:
            raise ValueError("CompiledModel must hold a legalized Layer 1 aether IR")
        self.ir = ir

    def dump_ir(self) -> str:
        return self.ir.dump_mlir()

    def content_digest(self) -> str:
        return self.ir.content_digest()

    def export_native_mlir(
        self,
        *,
        run_pipeline: bool = True,
        opt_pipeline: bool = False,
        specialize: Mapping[str, int] | None = None,
        inline_calls: bool = False,
        verify_roundtrip: bool = True,
        cache_dir: str | Path | None = None,
    ) -> NativeMLIRArtifact:
        """经由原生 C++ MLIR-19 (`aether._core`) 编译、验证、可选子图内联/L3 优化/特化/缓存产出 `.aetherbc`。"""
        if cache_dir is not None:
            from aether.cache import CompileCache

            return CompileCache(cache_dir).get_or_compile(
                self.ir,
                run_pipeline=run_pipeline,
                opt_pipeline=opt_pipeline,
                specialize=specialize,
                inline_calls=inline_calls,
                verify_on_hit=verify_roundtrip,
            ).artifact
        return lower_ir_to_native_mlir(
            self.ir,
            run_pipeline=run_pipeline,
            opt_pipeline=opt_pipeline,
            specialize=specialize,
            inline_calls=inline_calls,
            verify_roundtrip=verify_roundtrip,
        )

    def export_aetherbc(
        self,
        output_path: str | Path,
        *,
        opt_pipeline: bool = False,
        specialize: Mapping[str, int] | None = None,
        inline_calls: bool = False,
        cache_dir: str | Path | None = None,
    ) -> NativeMLIRArtifact:
        """将当前模型直接固化为交付给未来 NPU 中后端的 `.aetherbc` 二进制契约文件。"""
        artifact = self.export_native_mlir(
            run_pipeline=True,
            opt_pipeline=opt_pipeline,
            specialize=specialize,
            inline_calls=inline_calls,
            verify_roundtrip=True,
            cache_dir=cache_dir,
        )
        artifact.save_bytecode(output_path)
        return artifact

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


class LayerNorm(Module):
    def __init__(
        self,
        hidden_size: int,
        weight_name: str,
        bias_name: str | None = None,
        eps: float = 1e-5,
        dtype: DType = DType.f32,
        device: DeviceRef | None = None,
    ):
        dev = device or DeviceRef.NPU(0)
        self.eps = eps
        self.weight = Weight(weight_name, dtype, (hidden_size,), device=dev)
        self.bias = Weight(bias_name, dtype, (hidden_size,), device=dev) if bias_name else None

    def forward(self, x: TensorValue) -> TensorValue:
        w = ops.constant_external(self.weight)
        b = ops.constant_external(self.bias) if self.bias is not None else None
        return ops.layer_norm(x, w, b, eps=self.eps)


class Conv1d(Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        weight_name: str,
        bias_name: str | None = None,
        *,
        stride: int = 1,
        padding: int = 0,
        dilation: int = 1,
        groups: int = 1,
        dtype: DType = DType.f32,
        device: DeviceRef | None = None,
    ):
        dev = device or DeviceRef.NPU(0)
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups
        self.weight = Weight(weight_name, dtype, (out_channels, in_channels // groups, kernel_size), device=dev)
        self.bias = Weight(bias_name, dtype, (out_channels,), device=dev) if bias_name else None

    def forward(self, x: TensorValue) -> TensorValue:
        w = ops.constant_external(self.weight)
        b = ops.constant_external(self.bias) if self.bias is not None else None
        return ops.conv1d(
            x, w, b, stride=self.stride, padding=self.padding, dilation=self.dilation, groups=self.groups
        )


class Conv2d(Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int],
        weight_name: str,
        bias_name: str | None = None,
        *,
        stride: int | tuple[int, int] = 1,
        padding: int | tuple[int, int] = 0,
        dilation: int | tuple[int, int] = 1,
        groups: int = 1,
        dtype: DType = DType.f32,
        device: DeviceRef | None = None,
    ):
        dev = device or DeviceRef.NPU(0)
        kh, kw = (kernel_size, kernel_size) if isinstance(kernel_size, int) else kernel_size
        self.stride = (stride, stride) if isinstance(stride, int) else stride
        self.padding = (padding, padding) if isinstance(padding, int) else padding
        self.dilation = (dilation, dilation) if isinstance(dilation, int) else dilation
        self.groups = groups
        self.weight = Weight(weight_name, dtype, (out_channels, in_channels // groups, kh, kw), device=dev)
        self.bias = Weight(bias_name, dtype, (out_channels,), device=dev) if bias_name else None

    def forward(self, x: TensorValue) -> TensorValue:
        w = ops.constant_external(self.weight)
        b = ops.constant_external(self.bias) if self.bias is not None else None
        return ops.conv2d(
            x, w, b, stride=self.stride, padding=self.padding, dilation=self.dilation, groups=self.groups
        )


class Linear(Module):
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
