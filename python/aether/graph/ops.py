"""High-level Graph op builders emitting aether_r / aether IR (LLM + MoE + Audio + Vision + Quant)."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from aether.dtype import DType
from aether.graph.dim import AlgebraicDim, Dim, DimLike, StaticDim, broadcast_shapes
from aether.graph.graph import BufferValue, Graph, TensorValue, Value
from aether.graph.types import TensorType, Weight


def constant_external(weight: Weight) -> TensorValue:
    return Graph.current().add_weight(weight)


def add(lhs: TensorValue, rhs: TensorValue) -> TensorValue:
    out_shape = broadcast_shapes(lhs.type.shape, rhs.type.shape)
    out_ty = TensorType(lhs.type.dtype, out_shape, device=lhs.type.device)
    return Graph.current().emit_op("aether_r.add", [lhs, rhs], [out_ty])[0]  # type: ignore[return-value]


def sub(lhs: TensorValue, rhs: TensorValue) -> TensorValue:
    out_shape = broadcast_shapes(lhs.type.shape, rhs.type.shape)
    out_ty = TensorType(lhs.type.dtype, out_shape, device=lhs.type.device)
    if lhs.type.shape != out_shape:
        lhs = broadcast_to(lhs, out_shape)
    if rhs.type.shape != out_shape:
        rhs = broadcast_to(rhs, out_shape)
    return Graph.current().emit_op("aether.sub", [lhs, rhs], [out_ty])[0]  # type: ignore[return-value]


def mul(lhs: TensorValue, rhs: TensorValue) -> TensorValue:
    out_shape = broadcast_shapes(lhs.type.shape, rhs.type.shape)
    out_ty = TensorType(lhs.type.dtype, out_shape, device=lhs.type.device)
    return Graph.current().emit_op("aether_r.mul", [lhs, rhs], [out_ty])[0]  # type: ignore[return-value]


def div(lhs: TensorValue, rhs: TensorValue) -> TensorValue:
    out_shape = broadcast_shapes(lhs.type.shape, rhs.type.shape)
    out_ty = TensorType(lhs.type.dtype, out_shape, device=lhs.type.device)
    if lhs.type.shape != out_shape:
        lhs = broadcast_to(lhs, out_shape)
    if rhs.type.shape != out_shape:
        rhs = broadcast_to(rhs, out_shape)
    return Graph.current().emit_op("aether.div", [lhs, rhs], [out_ty])[0]  # type: ignore[return-value]


def scale(x: TensorValue, factor: float) -> TensorValue:
    """标量缩放算子（供 Granite MoE 的 embedding/residual/logits multiplier 及 Attention 缩放使用）。"""
    return Graph.current().emit_op(
        "aether.scale", [x], [x.type], attrs={"factor": float(factor)}
    )[0]  # type: ignore[return-value]


def silu(x: TensorValue) -> TensorValue:
    return Graph.current().emit_op("aether.silu", [x], [x.type])[0]  # type: ignore[return-value]


def relu(x: TensorValue) -> TensorValue:
    return Graph.current().emit_op("aether.relu", [x], [x.type])[0]  # type: ignore[return-value]


def gelu(x: TensorValue, approximate: str = "none") -> TensorValue:
    """GELU 激活（支持精确 erf 'none' 与 'tanh' 近似，供 Whisper / ViT / BERT 使用）。"""
    return Graph.current().emit_op(
        "aether.gelu", [x], [x.type], attrs={"approximate": approximate}
    )[0]  # type: ignore[return-value]


def matmul(lhs: TensorValue, rhs: TensorValue) -> TensorValue:
    if lhs.type.rank < 2 or rhs.type.rank < 2:
        raise ValueError("matmul requires rank >= 2 tensors")
    if lhs.type.shape[-1] != rhs.type.shape[-2]:
        raise ValueError(
            f"matmul contraction dim mismatch: {lhs.type.shape[-1]} vs {rhs.type.shape[-2]}"
        )
    batch = broadcast_shapes(lhs.type.shape[:-2], rhs.type.shape[:-2])
    out_shape = batch + (lhs.type.shape[-2], rhs.type.shape[-1])
    out_ty = TensorType(lhs.type.dtype, out_shape, device=lhs.type.device)
    return Graph.current().emit_op("aether_r.matmul", [lhs, rhs], [out_ty])[0]  # type: ignore[return-value]


def rms_norm(x: TensorValue, weight: TensorValue, eps: float = 1e-6) -> TensorValue:
    return Graph.current().emit_op(
        "aether.rms_norm", [x, weight], [x.type], attrs={"eps": float(eps)}
    )[0]  # type: ignore[return-value]


def layer_norm(
    x: TensorValue,
    weight: TensorValue,
    bias: TensorValue | None = None,
    eps: float = 1e-5,
) -> TensorValue:
    """标准 LayerNorm（最后一维归一化，供 Whisper / ViT / BERT / ONNX 使用）。"""
    operands: list[Value] = [x, weight] if bias is None else [x, weight, bias]
    return Graph.current().emit_op(
        "aether.layer_norm",
        operands,
        [x.type],
        attrs={"eps": float(eps), "has_bias": bias is not None},
    )[0]  # type: ignore[return-value]


def _conv_out_dim(in_dim: Dim, kernel: Dim, stride: int, padding: int, dilation: int) -> Dim:
    eff_k = AlgebraicDim.canonical(
        "mul", StaticDim(dilation), AlgebraicDim.canonical("sub", kernel, StaticDim(1))
    )
    num = AlgebraicDim.canonical(
        "sub",
        AlgebraicDim.canonical("add", in_dim, StaticDim(2 * padding)),
        AlgebraicDim.canonical("add", eff_k, StaticDim(1)),
    )
    return AlgebraicDim.canonical(
        "add", AlgebraicDim.canonical("floordiv", num, StaticDim(stride)), StaticDim(1)
    )


def conv1d(
    x: TensorValue,
    weight: TensorValue,
    bias: TensorValue | None = None,
    *,
    stride: int = 1,
    padding: int = 0,
    dilation: int = 1,
    groups: int = 1,
) -> TensorValue:
    """1D 卷积 [B, C_in, L] * [C_out, C_in/groups, K] -> [B, C_out, L_out]。"""
    if x.type.rank != 3 or weight.type.rank != 3:
        raise ValueError("conv1d requires rank-3 input [B, C_in, L] and weight [C_out, C_in/g, K]")
    b_dim, _, l_dim = x.type.shape
    c_out, _, k_dim = weight.type.shape
    l_out = _conv_out_dim(l_dim, k_dim, stride, padding, dilation)
    out_ty = TensorType(x.type.dtype, (b_dim, c_out, l_out), device=x.type.device)
    operands: list[Value] = [x, weight] if bias is None else [x, weight, bias]
    return Graph.current().emit_op(
        "aether.conv1d",
        operands,
        [out_ty],
        attrs={
            "stride": stride,
            "padding": padding,
            "dilation": dilation,
            "groups": groups,
            "has_bias": bias is not None,
        },
    )[0]  # type: ignore[return-value]


def conv2d(
    x: TensorValue,
    weight: TensorValue,
    bias: TensorValue | None = None,
    *,
    stride: tuple[int, int] = (1, 1),
    padding: tuple[int, int] = (0, 0),
    dilation: tuple[int, int] = (1, 1),
    groups: int = 1,
) -> TensorValue:
    """2D 卷积 [B, C_in, H, W] * [C_out, C_in/groups, KH, KW] -> [B, C_out, H_out, W_out]。"""
    if x.type.rank != 4 or weight.type.rank != 4:
        raise ValueError("conv2d requires rank-4 input [B, C, H, W] and weight [C_out, C_in/g, KH, KW]")
    b_dim, _, h_dim, w_dim = x.type.shape
    c_out, _, kh_dim, kw_dim = weight.type.shape
    h_out = _conv_out_dim(h_dim, kh_dim, stride[0], padding[0], dilation[0])
    w_out = _conv_out_dim(w_dim, kw_dim, stride[1], padding[1], dilation[1])
    out_ty = TensorType(x.type.dtype, (b_dim, c_out, h_out, w_out), device=x.type.device)
    operands: list[Value] = [x, weight] if bias is None else [x, weight, bias]
    return Graph.current().emit_op(
        "aether.conv2d",
        operands,
        [out_ty],
        attrs={
            "stride": list(stride),
            "padding": list(padding),
            "dilation": list(dilation),
            "groups": groups,
            "has_bias": bias is not None,
        },
    )[0]  # type: ignore[return-value]


def quant_dequantize(
    qweight: TensorValue,
    scales: TensorValue,
    zeros: TensorValue | None = None,
    *,
    scheme: str,
    bits: int,
    group_shape: Sequence[int],
    out_shape: Sequence[DimLike],
    out_dtype: DType = DType.f32,
) -> TensorValue:
    """硬件无关低比特量化反量化契约算子（支持 FP8 2D-Block、AWQ INT4、W8 对称/仿射量化）。"""
    out_ty = TensorType(out_dtype, tuple(Dim.of(d) for d in out_shape), device=qweight.type.device)
    operands: list[Value] = [qweight, scales] if zeros is None else [qweight, scales, zeros]
    return Graph.current().emit_op(
        "aether.quant.dequantize",
        operands,
        [out_ty],
        attrs={
            "scheme": scheme,
            "bits": int(bits),
            "group_shape": [int(g) for g in group_shape],
            "has_zeros": zeros is not None,
        },
    )[0]  # type: ignore[return-value]


def softmax(x: TensorValue, axis: int = -1) -> TensorValue:
    norm_axis = axis + x.type.rank if axis < 0 else axis
    return Graph.current().emit_op(
        "aether.softmax", [x], [x.type], attrs={"axis": norm_axis}
    )[0]  # type: ignore[return-value]


def embedding(indices: TensorValue, table: TensorValue) -> TensorValue:
    out_shape = indices.type.shape + (table.type.shape[-1],)
    out_ty = TensorType(table.type.dtype, out_shape, device=table.type.device)
    return Graph.current().emit_op("aether.embedding", [indices, table], [out_ty])[0]  # type: ignore[return-value]


def broadcast_to(x: TensorValue, shape: Sequence[DimLike]) -> TensorValue:
    dims = tuple(Dim.of(d) for d in shape)
    out_ty = TensorType(x.type.dtype, dims, device=x.type.device)
    return Graph.current().emit_op("aether.broadcast_to", [x], [out_ty])[0]  # type: ignore[return-value]


def reshape(x: TensorValue, shape: Sequence[DimLike]) -> TensorValue:
    dims = tuple(Dim.of(d) for d in shape)
    out_ty = TensorType(x.type.dtype, dims, device=x.type.device)
    return Graph.current().emit_op("aether_r.reshape", [x], [out_ty])[0]  # type: ignore[return-value]


def transpose(x: TensorValue, perm: Sequence[int]) -> TensorValue:
    norm_perm = [a + x.type.rank if a < 0 else a for a in perm]
    out_shape = tuple(x.type.shape[p] for p in norm_perm)
    out_ty = TensorType(x.type.dtype, out_shape, device=x.type.device)
    return Graph.current().emit_op(
        "aether_r.transpose", [x], [out_ty], attrs={"perm": list(perm)}
    )[0]  # type: ignore[return-value]


def concat(inputs: Sequence[TensorValue], axis: int = 0) -> TensorValue:
    """沿指定轴拼接多个同秩张量（供 ViT CLS Token 拼接与 ONNX Concat 使用）。"""
    if not inputs:
        raise ValueError("concat requires at least one tensor")
    first = inputs[0]
    rank = first.type.rank
    norm_axis = axis + rank if axis < 0 else axis
    if norm_axis < 0 or norm_axis >= rank:
        raise ValueError(f"concat axis {axis} out of range for rank {rank}")
    concat_dim: Dim = first.type.shape[norm_axis]
    for t in inputs[1:]:
        if t.type.rank != rank:
            raise ValueError("concat inputs must share the same rank")
        concat_dim = AlgebraicDim.canonical("add", concat_dim, t.type.shape[norm_axis])
    out_shape = list(first.type.shape)
    out_shape[norm_axis] = concat_dim
    out_ty = TensorType(first.type.dtype, tuple(out_shape), device=first.type.device)
    return Graph.current().emit_op(
        "aether.concat", list(inputs), [out_ty], attrs={"axis": norm_axis}
    )[0]  # type: ignore[return-value]


def slice_axis(x: TensorValue, axis: int, start: int, end: int) -> TensorValue:
    """沿单轴切片 [start, end)（供 ViT 提取 CLS Token 与 ONNX Slice 使用）。"""
    rank = x.type.rank
    norm_axis = axis + rank if axis < 0 else axis
    if norm_axis < 0 or norm_axis >= rank:
        raise ValueError(f"slice axis {axis} out of range for rank {rank}")
    if start < 0 or end <= start:
        raise ValueError(f"slice requires 0 <= start < end, got [{start}, {end})")
    out_shape = list(x.type.shape)
    out_shape[norm_axis] = StaticDim(end - start)
    out_ty = TensorType(x.type.dtype, tuple(out_shape), device=x.type.device)
    return Graph.current().emit_op(
        "aether.slice",
        [x],
        [out_ty],
        attrs={"axis": norm_axis, "start": int(start), "end": int(end)},
    )[0]  # type: ignore[return-value]


def buffer_slice_store(
    buffer: BufferValue, value: TensorValue, start_pos: TensorValue, axis: int
) -> None:
    Graph.current().emit_op(
        "aether.buffer.slice_store",
        [buffer, value, start_pos],
        [],
        attrs={"axis": axis},
        has_side_effect=True,
    )


def custom(
    symbol: str,
    values: Sequence[Value],
    out_types: Sequence[TensorType],
    parameters: Mapping[str, Any] | None = None,
    has_side_effect: bool = False,
) -> list[TensorValue]:
    res = Graph.current().emit_op(
        "aether.custom",
        values,
        out_types,
        attrs={"symbol": symbol, "parameters": dict(parameters) if parameters else {}},
        has_side_effect=has_side_effect,
    )
    return [v for v in res]  # type: ignore[return-value]


def all_reduce(inputs: Sequence[TensorValue], reduce_op: str = "sum") -> list[TensorValue]:
    """硬件无关多卡集合通信 AllReduce（每条逻辑设备 Lane 保持自身 DeviceRef）。"""
    if len(inputs) < 2:
        raise ValueError("all_reduce requires >= 2 device lanes")
    out_types = [v.type for v in inputs]
    res = Graph.current().emit_op(
        "aether.collective.all_reduce", list(inputs), out_types, attrs={"reduce_op": reduce_op}
    )
    return [v for v in res]  # type: ignore[return-value]


def all_gather(inputs: Sequence[TensorValue], axis: int = -1) -> list[TensorValue]:
    """硬件无关多卡集合通信 AllGather。"""
    if len(inputs) < 2:
        raise ValueError("all_gather requires >= 2 device lanes")
    rank = inputs[0].type.rank
    norm_axis = axis + rank if axis < 0 else axis
    total_dim: Dim = inputs[0].type.shape[norm_axis]
    for v in inputs[1:]:
        total_dim = AlgebraicDim.canonical("add", total_dim, v.type.shape[norm_axis])
    out_types = []
    for v in inputs:
        shp = list(v.type.shape)
        shp[norm_axis] = total_dim
        out_types.append(TensorType(v.type.dtype, tuple(shp), device=v.type.device))
    res = Graph.current().emit_op(
        "aether.collective.all_gather", list(inputs), out_types, attrs={"axis": norm_axis}
    )
    return [v for v in res]  # type: ignore[return-value]
