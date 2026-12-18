"""Layer 6 Importer: ONNX (Opset 14-21) -> `aether_r` -> `aether` + Coverage Analyzer.

工业级覆盖（36+ 核心算子 + 自动 shape_inference + 常量折叠）：
  - 算术/激活: Add, Sub, Mul, Div, Neg, Pow, Exp, Sqrt, Relu, Gelu, Sigmoid, Silu, Tanh, Clip, Cast
  - 矩阵/卷积/归一化: MatMul, Gemm, Conv (1D/2D), BatchNormalization(折叠), LayerNormalization, Softmax, Gather
  - 规约/形状/拼接: ReduceMean, ReduceSum, Reshape, Flatten, Unsqueeze, Squeeze, Transpose, Concat, Slice, Split
  - 元数据/穿透: Constant, Identity, Dropout, Shape
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from aether.dtype import DType, DeviceRef
from aether.graph import Graph, TensorType, Weight, ops
from aether.graph.dim import AlgebraicDim, Dim, StaticDim
from aether.nn import CompiledModel

SUPPORTED_ONNX_OPS = frozenset({
    "Add",
    "Sub",
    "Mul",
    "Div",
    "Neg",
    "Pow",
    "Exp",
    "Sqrt",
    "MatMul",
    "Gemm",
    "Relu",
    "Gelu",
    "Sigmoid",
    "Silu",
    "Tanh",
    "Clip",
    "Cast",
    "Conv",
    "BatchNormalization",
    "LayerNormalization",
    "ReduceMean",
    "ReduceSum",
    "Reshape",
    "Flatten",
    "Unsqueeze",
    "Squeeze",
    "Transpose",
    "Concat",
    "Slice",
    "Split",
    "Softmax",
    "Gather",
    "Constant",
    "Identity",
    "Dropout",
    "Shape",
    "SimplifiedLayerNormalization",
    "RMSNormalization",
    "Reciprocal",
    "Expand",
    "CastLike",
    "QuickGelu",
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


class _OnnxCtx:
    """Mutable lowering context passed to table-driven ONNX op handlers."""

    def __init__(self, env, const_arrays, shape_tuples, weights, dev, get_val, np_mod, torch_mod, numpy_helper):
        self.env = env
        self.const_arrays = const_arrays
        self.shape_tuples = shape_tuples
        self.weights = weights
        self.dev = dev
        self.get_val = get_val
        self.np = np_mod
        self.torch = torch_mod
        self.numpy_helper = numpy_helper
        self.node_idx = 0


def _onnx_constant(ctx: _OnnxCtx, node: Any, ins: list[str], outs: list[str]) -> None:
    arr = ctx.numpy_helper.to_array(_get_attr(node, "value"))
    ctx.const_arrays[outs[0]] = arr
    ctx.weights[outs[0]] = ctx.torch.from_numpy(ctx.np.array(arr, copy=True))
    dtype_map = {
        ctx.np.dtype("int64"): DType.i64,
        ctx.np.dtype("int32"): DType.i32,
        ctx.np.dtype("float16"): DType.f16,
    }
    a_dtype = dtype_map.get(arr.dtype, DType.f32)
    ctx.env[outs[0]] = ops.constant_external(Weight(outs[0], a_dtype, tuple(arr.shape), device=ctx.dev))


def _onnx_identity(ctx: _OnnxCtx, node: Any, ins: list[str], outs: list[str]) -> None:
    ctx.env[outs[0]] = ctx.get_val(ins[0])
    if ins[0] in ctx.const_arrays:
        ctx.const_arrays[outs[0]] = ctx.const_arrays[ins[0]]


def _onnx_shape(ctx: _OnnxCtx, node: Any, ins: list[str], outs: list[str]) -> None:
    x_val = ctx.get_val(ins[0])
    ctx.shape_tuples[outs[0]] = x_val.type.shape
    if all(isinstance(d, StaticDim) for d in x_val.type.shape):
        ctx.const_arrays[outs[0]] = ctx.np.array([d.value for d in x_val.type.shape], dtype=ctx.np.int64)


def _onnx_pow(ctx: _OnnxCtx, node: Any, ins: list[str], outs: list[str]) -> None:
    x_val = ctx.get_val(ins[0])
    if ins[1] not in ctx.const_arrays:
        raise NotImplementedError("ONNX Pow requires constant exponent")
    exp_v = float(ctx.np.asarray(ctx.const_arrays[ins[1]]).reshape(-1)[0])
    if abs(exp_v - 2.0) < 1e-6:
        ctx.env[outs[0]] = ops.mul(x_val, x_val)
    elif abs(exp_v - 0.5) < 1e-6:
        ctx.env[outs[0]] = ops.sqrt(x_val)
    elif abs(exp_v - 1.0) < 1e-6:
        ctx.env[outs[0]] = x_val
    else:
        raise NotImplementedError(f"ONNX Pow exponent {exp_v} not yet lowered")


def _onnx_clip(ctx: _OnnxCtx, node: Any, ins: list[str], outs: list[str]) -> None:
    x_val = ctx.get_val(ins[0])
    min_v = float(ctx.np.asarray(ctx.const_arrays[ins[1]]).reshape(-1)[0]) if len(ins) > 1 and ins[1] in ctx.const_arrays else None
    max_v = float(ctx.np.asarray(ctx.const_arrays[ins[2]]).reshape(-1)[0]) if len(ins) > 2 and ins[2] in ctx.const_arrays else None
    if min_v == 0.0 and max_v is None:
        ctx.env[outs[0]] = ops.relu(x_val)
    else:
        raise NotImplementedError(f"ONNX Clip(min={min_v}, max={max_v}) not yet lowered")


def _onnx_cast(ctx: _OnnxCtx, node: Any, ins: list[str], outs: list[str]) -> None:
    dst_dt = _onnx_elem_type_to_aether(int(_get_attr(node, "to")))
    x_val = ctx.get_val(ins[0])
    ctx.env[outs[0]] = ops.cast(x_val, dst_dt) if dst_dt != x_val.type.dtype else x_val


def _onnx_gemm(ctx: _OnnxCtx, node: Any, ins: list[str], outs: list[str]) -> None:
    a_val, b_val = ctx.get_val(ins[0]), ctx.get_val(ins[1])
    if int(_get_attr(node, "transA", 0)):
        a_val = ops.transpose(a_val, [1, 0])
    if int(_get_attr(node, "transB", 0)):
        b_val = ops.transpose(b_val, [1, 0])
    y = ops.matmul(a_val, b_val)
    alpha = float(_get_attr(node, "alpha", 1.0))
    if alpha != 1.0:
        y = ops.scale(y, alpha)
    if len(ins) > 2 and ins[2]:
        c_val = ctx.get_val(ins[2])
        beta = float(_get_attr(node, "beta", 1.0))
        if beta != 1.0:
            c_val = ops.scale(c_val, beta)
        y = ops.add(y, c_val)
    ctx.env[outs[0]] = y


def _onnx_layer_norm(ctx: _OnnxCtx, node: Any, ins: list[str], outs: list[str]) -> None:
    bias_val = ctx.get_val(ins[2]) if len(ins) > 2 and ins[2] else None
    ctx.env[outs[0]] = ops.layer_norm(
        ctx.get_val(ins[0]), ctx.get_val(ins[1]), bias_val, eps=float(_get_attr(node, "epsilon", 1e-5))
    )


def _onnx_batch_norm(ctx: _OnnxCtx, node: Any, ins: list[str], outs: list[str]) -> None:
    x_val = ctx.get_val(ins[0])
    gamma = ctx.const_arrays[ins[1]].astype(ctx.np.float32)
    beta = ctx.const_arrays[ins[2]].astype(ctx.np.float32)
    mean = ctx.const_arrays[ins[3]].astype(ctx.np.float32)
    var = ctx.const_arrays[ins[4]].astype(ctx.np.float32)
    inv_std = 1.0 / ctx.np.sqrt(var + float(_get_attr(node, "epsilon", 1e-5)))
    eff_s = (gamma * inv_std).astype(ctx.np.float32)
    eff_b = (beta - mean * eff_s).astype(ctx.np.float32)
    bcast_shape = (1, eff_s.shape[0]) + (1,) * (x_val.type.rank - 2)
    s_name, b_name = f"__bn_{ctx.node_idx}_scale", f"__bn_{ctx.node_idx}_bias"
    ctx.weights[s_name] = ctx.torch.from_numpy(eff_s.reshape(bcast_shape))
    ctx.weights[b_name] = ctx.torch.from_numpy(eff_b.reshape(bcast_shape))
    s_val = ops.constant_external(Weight(s_name, DType.f32, bcast_shape, device=ctx.dev))
    b_val = ops.constant_external(Weight(b_name, DType.f32, bcast_shape, device=ctx.dev))
    ctx.env[outs[0]] = ops.add(ops.mul(x_val, s_val), b_val)


def _onnx_conv(ctx: _OnnxCtx, node: Any, ins: list[str], outs: list[str]) -> None:
    x_val, w_val = ctx.get_val(ins[0]), ctx.get_val(ins[1])
    b_val = ctx.get_val(ins[2]) if len(ins) > 2 and ins[2] else None
    spatial = x_val.type.rank - 2
    strides = list(_get_attr(node, "strides", [1] * spatial))
    pads = list(_get_attr(node, "pads", [0] * (2 * spatial)))
    dilations = list(_get_attr(node, "dilations", [1] * spatial))
    groups = int(_get_attr(node, "group", 1))
    if x_val.type.rank == 3:
        ctx.env[outs[0]] = ops.conv1d(
            x_val, w_val, b_val, stride=strides[0], padding=pads[0], dilation=dilations[0], groups=groups
        )
    elif x_val.type.rank == 4:
        ctx.env[outs[0]] = ops.conv2d(
            x_val, w_val, b_val,
            stride=(strides[0], strides[1]), padding=(pads[0], pads[1]),
            dilation=(dilations[0], dilations[1]), groups=groups,
        )
    else:
        raise NotImplementedError(f"ONNX Conv rank {x_val.type.rank} not supported")


def _onnx_reduce(ctx: _OnnxCtx, node: Any, ins: list[str], outs: list[str], *, is_mean: bool) -> None:
    x_val = ctx.get_val(ins[0])
    keepdims = bool(int(_get_attr(node, "keepdims", 1)))
    if len(ins) > 1 and ins[1] in ctx.const_arrays:
        axes = [int(v) for v in ctx.np.asarray(ctx.const_arrays[ins[1]]).reshape(-1).tolist()]
    else:
        axes_attr = _get_attr(node, "axes", None)
        axes = [int(v) for v in axes_attr] if axes_attr is not None else list(range(x_val.type.rank))
    cur = x_val
    for ax in sorted([a + cur.type.rank if a < 0 else a for a in axes], reverse=True):
        cur = ops.reduce_mean(cur, axis=ax, keepdims=keepdims) if is_mean else ops.reduce_sum(cur, axis=ax, keepdims=keepdims)
    ctx.env[outs[0]] = cur


def _onnx_unsqueeze(ctx: _OnnxCtx, node: Any, ins: list[str], outs: list[str]) -> None:
    x_val = ctx.get_val(ins[0])
    if len(ins) > 1 and ins[1] in ctx.const_arrays:
        axes = [int(v) for v in ctx.np.asarray(ctx.const_arrays[ins[1]]).reshape(-1).tolist()]
    else:
        axes = [int(v) for v in _get_attr(node, "axes", [])]
    out_rank = x_val.type.rank + len(axes)
    shp = list(x_val.type.shape)
    for ax in sorted([a + out_rank if a < 0 else a for a in axes]):
        shp.insert(ax, StaticDim(1))
    ctx.env[outs[0]] = ops.reshape(x_val, shp)


def _onnx_squeeze(ctx: _OnnxCtx, node: Any, ins: list[str], outs: list[str]) -> None:
    x_val = ctx.get_val(ins[0])
    if len(ins) > 1 and ins[1] in ctx.const_arrays:
        axes = [int(v) for v in ctx.np.asarray(ctx.const_arrays[ins[1]]).reshape(-1).tolist()]
    else:
        axes_attr = _get_attr(node, "axes", None)
        axes = [int(v) for v in axes_attr] if axes_attr is not None else [
            i for i, d in enumerate(x_val.type.shape) if isinstance(d, StaticDim) and d.value == 1
        ]
    norm_set = {a + x_val.type.rank if a < 0 else a for a in axes}
    ctx.env[outs[0]] = ops.reshape(x_val, [d for i, d in enumerate(x_val.type.shape) if i not in norm_set])


def _onnx_flatten(ctx: _OnnxCtx, node: Any, ins: list[str], outs: list[str]) -> None:
    x_val = ctx.get_val(ins[0])
    axis = int(_get_attr(node, "axis", 1))
    if axis < 0:
        axis += x_val.type.rank
    d0: Dim = StaticDim(1)
    for d in x_val.type.shape[:axis]:
        d0 = AlgebraicDim.canonical("mul", d0, d)
    d1: Dim = StaticDim(1)
    for d in x_val.type.shape[axis:]:
        d1 = AlgebraicDim.canonical("mul", d1, d)
    ctx.env[outs[0]] = ops.reshape(x_val, [d0, d1])


def _onnx_reshape(ctx: _OnnxCtx, node: Any, ins: list[str], outs: list[str]) -> None:
    x_val = ctx.get_val(ins[0])
    if ins[1] not in ctx.const_arrays:
        raise ValueError(f"ONNX Reshape requires constant shape tensor: {ins[1]}")
    raw_shape = [int(v) for v in ctx.const_arrays[ins[1]].tolist()]
    resolved = [x_val.type.shape[idx] if v == 0 else v for idx, v in enumerate(raw_shape)]
    if -1 in resolved:
        neg_idx = resolved.index(-1)
        total: Dim = StaticDim(1)
        for d in x_val.type.shape:
            total = AlgebraicDim.canonical("mul", total, d)
        known: Dim = StaticDim(1)
        for i, v in enumerate(resolved):
            if i != neg_idx:
                known = AlgebraicDim.canonical("mul", known, Dim.of(v))
        resolved[neg_idx] = AlgebraicDim.canonical("floordiv", total, known)
    ctx.env[outs[0]] = ops.reshape(x_val, resolved)


def _onnx_slice(ctx: _OnnxCtx, node: Any, ins: list[str], outs: list[str]) -> None:
    cur = ctx.get_val(ins[0])
    starts = [int(v) for v in ctx.const_arrays[ins[1]].tolist()]
    ends = [int(v) for v in ctx.const_arrays[ins[2]].tolist()]
    axes = [int(v) for v in ctx.const_arrays[ins[3]].tolist()] if len(ins) > 3 and ins[3] else list(range(len(starts)))
    for ax, st, en in zip(axes, starts, ends):
        cur = ops.slice_axis(cur, ax, st, en)
    ctx.env[outs[0]] = cur


def _onnx_split(ctx: _OnnxCtx, node: Any, ins: list[str], outs: list[str]) -> None:
    x_val = ctx.get_val(ins[0])
    axis = int(_get_attr(node, "axis", 0))
    norm_axis = axis + x_val.type.rank if axis < 0 else axis
    if len(ins) > 1 and ins[1] in ctx.const_arrays:
        splits = [int(v) for v in ctx.np.asarray(ctx.const_arrays[ins[1]]).reshape(-1).tolist()]
    else:
        split_attr = _get_attr(node, "split", None)
        if split_attr is not None:
            splits = [int(v) for v in split_attr]
        else:
            dim = x_val.type.shape[norm_axis]
            if not isinstance(dim, StaticDim):
                raise NotImplementedError("ONNX equal Split on dynamic dim requires explicit split sizes")
            splits = [dim.value // len(outs)] * len(outs)
    offset = 0
    for out_name, sz in zip(outs, splits):
        ctx.env[out_name] = ops.slice_axis(x_val, norm_axis, offset, offset + sz)
        offset += sz


def _onnx_gather(ctx: _OnnxCtx, node: Any, ins: list[str], outs: list[str]) -> None:
    if int(_get_attr(node, "axis", 0)) != 0:
        raise NotImplementedError("ONNX Gather currently supports axis=0 (embedding)")
    ctx.env[outs[0]] = ops.embedding(ctx.get_val(ins[1]), ctx.get_val(ins[0]))


def _onnx_reciprocal(ctx: _OnnxCtx, node: Any, ins: list[str], outs: list[str]) -> None:
    x_val = ctx.get_val(ins[0])
    cn = f"_onnx_one_{len(ctx.weights)}"
    ctx.weights[cn] = ctx.np.array([1.0], dtype=ctx.np.float32)
    one = ops.constant_external(Weight(cn, x_val.type.dtype, (1,), device=ctx.dev))
    ctx.env[outs[0]] = ops.div(one, x_val)


def _onnx_expand(ctx: _OnnxCtx, node: Any, ins: list[str], outs: list[str]) -> None:
    x_val = ctx.get_val(ins[0])
    tgt = [int(v) for v in ctx.np.asarray(ctx.const_arrays[ins[1]]).reshape(-1).tolist()]
    in_s = list(x_val.type.shape)
    pad_in = [StaticDim(1)] * max(0, len(tgt) - len(in_s)) + in_s
    pad_tg = [1] * max(0, len(in_s) - len(tgt)) + tgt
    out_dims = [
        d if (not isinstance(d, StaticDim) or (t == 1 and d.value > 1)) else StaticDim(t)
        for d, t in zip(pad_in, pad_tg)
    ]
    ctx.env[outs[0]] = ops.broadcast_to(x_val, out_dims)


def _onnx_cast_like(ctx: _OnnxCtx, node: Any, ins: list[str], outs: list[str]) -> None:
    x_val, like_val = ctx.get_val(ins[0]), ctx.get_val(ins[1])
    ctx.env[outs[0]] = ops.cast(x_val, like_val.type.dtype) if x_val.type.dtype != like_val.type.dtype else x_val


def _onnx_quick_gelu(ctx: _OnnxCtx, node: Any, ins: list[str], outs: list[str]) -> None:
    x_val = ctx.get_val(ins[0])
    alpha = float(_get_attr(node, "alpha", 1.702))
    ctx.env[outs[0]] = ops.mul(x_val, ops.sigmoid(ops.scale(x_val, alpha)))


def _make_unary_onnx(fn):
    def _h(ctx: _OnnxCtx, node: Any, ins: list[str], outs: list[str]) -> None:
        ctx.env[outs[0]] = fn(ctx.get_val(ins[0]))
    return _h


def _make_binary_onnx(fn):
    def _h(ctx: _OnnxCtx, node: Any, ins: list[str], outs: list[str]) -> None:
        ctx.env[outs[0]] = fn(ctx.get_val(ins[0]), ctx.get_val(ins[1]))
    return _h


_ONNX_OP_HANDLERS: dict[str, Any] = {
    "Constant": _onnx_constant,
    "Identity": _onnx_identity,
    "Dropout": _onnx_identity,
    "Shape": _onnx_shape,
    "Add": _make_binary_onnx(ops.add),
    "Sub": _make_binary_onnx(ops.sub),
    "Mul": _make_binary_onnx(ops.mul),
    "Div": _make_binary_onnx(ops.div),
    "MatMul": _make_binary_onnx(ops.matmul),
    "Neg": _make_unary_onnx(ops.neg),
    "Exp": _make_unary_onnx(ops.exp),
    "Sqrt": _make_unary_onnx(ops.sqrt),
    "Sigmoid": _make_unary_onnx(ops.sigmoid),
    "Silu": _make_unary_onnx(ops.silu),
    "Tanh": _make_unary_onnx(ops.tanh),
    "Relu": _make_unary_onnx(ops.relu),
    "Pow": _onnx_pow,
    "Clip": _onnx_clip,
    "Cast": _onnx_cast,
    "Gemm": _onnx_gemm,
    "Gelu": lambda c, n, ins, outs: c.env.__setitem__(outs[0], ops.gelu(c.get_val(ins[0]), approximate=str(_get_attr(n, "approximate", "none")))),
    "LayerNormalization": _onnx_layer_norm,
    "BatchNormalization": _onnx_batch_norm,
    "Conv": _onnx_conv,
    "ReduceMean": lambda c, n, ins, outs: _onnx_reduce(c, n, ins, outs, is_mean=True),
    "ReduceSum": lambda c, n, ins, outs: _onnx_reduce(c, n, ins, outs, is_mean=False),
    "Unsqueeze": _onnx_unsqueeze,
    "Squeeze": _onnx_squeeze,
    "Flatten": _onnx_flatten,
    "Reshape": _onnx_reshape,
    "Transpose": lambda c, n, ins, outs: c.env.__setitem__(
        outs[0], ops.transpose(c.get_val(ins[0]), list(_get_attr(n, "perm", list(reversed(range(c.get_val(ins[0]).type.rank))))))
    ),
    "Concat": lambda c, n, ins, outs: c.env.__setitem__(outs[0], ops.concat([c.get_val(i) for i in ins], axis=int(_get_attr(n, "axis", 0)))),
    "Slice": _onnx_slice,
    "Split": _onnx_split,
    "Softmax": lambda c, n, ins, outs: c.env.__setitem__(outs[0], ops.softmax(c.get_val(ins[0]), axis=int(_get_attr(n, "axis", -1)))),
    "Gather": _onnx_gather,
    "SimplifiedLayerNormalization": lambda c, n, ins, outs: c.env.__setitem__(
        outs[0], ops.rms_norm(c.get_val(ins[0]), c.get_val(ins[1]), eps=float(_get_attr(n, "epsilon", 1e-6)))
    ),
    "RMSNormalization": lambda c, n, ins, outs: c.env.__setitem__(
        outs[0], ops.rms_norm(c.get_val(ins[0]), c.get_val(ins[1]), eps=float(_get_attr(n, "epsilon", 1e-6)))
    ),
    "Reciprocal": _onnx_reciprocal,
    "Expand": _onnx_expand,
    "CastLike": _onnx_cast_like,
    "QuickGelu": _onnx_quick_gelu,
}


def from_onnx(
    model_or_path: Any,
    *,
    name: str | None = None,
    device: DeviceRef | None = None,
    sym_override: Mapping[str, list[int | str]] | None = None,
) -> tuple[CompiledModel, dict[str, Any]]:
    """将 ONNX (Opset 14-21) 模型统一下降到 Layer 1 `aether` IR + 外部权重字典。"""
    import numpy as np
    import onnx
    from onnx import numpy_helper
    import torch

    dev = device or DeviceRef.NPU(0)
    model = _load_onnx_proto(model_or_path)
    try:
        model = onnx.shape_inference.infer_shapes(model)
    except Exception:
        pass
    graph_proto = model.graph

    init_arrays: dict[str, np.ndarray] = {
        init.name: numpy_helper.to_array(init) for init in graph_proto.initializer
    }
    init_names = set(init_arrays.keys())

    user_inputs: list[str] = []
    input_types: list[TensorType] = []
    for vi in graph_proto.input:
        if vi.name in init_names:
            continue
        tt = vi.type.tensor_type
        dtype = _onnx_elem_type_to_aether(tt.elem_type)
        if sym_override and vi.name in sym_override:
            dims = list(sym_override[vi.name])
        else:
            dims = [
                d.dim_param if d.dim_param else (int(d.dim_value) if d.dim_value > 0 else f"{vi.name}_d{idx}")
                for idx, d in enumerate(tt.shape.dim)
            ]
        user_inputs.append(vi.name)
        input_types.append(TensorType(dtype, dims, device=dev))

    weights: dict[str, Any] = {}
    graph_name = name or (graph_proto.name or "onnx_model")

    with Graph(graph_name, input_types) as g:
        env: dict[str, Any] = dict(zip(user_inputs, g.inputs))
        const_arrays: dict[str, np.ndarray] = dict(init_arrays)
        shape_tuples: dict[str, tuple[Dim, ...]] = {}

        def get_val(vname: str):
            if vname in env:
                return env[vname]
            if vname in init_arrays:
                arr = init_arrays[vname]
                weights[vname] = torch.from_numpy(np.array(arr, copy=True))
                a_dtype = _onnx_elem_type_to_aether(
                    next(i.data_type for i in graph_proto.initializer if i.name == vname)
                )
                val = ops.constant_external(Weight(vname, a_dtype, tuple(arr.shape), device=dev))
                env[vname] = val
                return val
            raise KeyError(f"ONNX value '{vname}' not found")

        ctx = _OnnxCtx(env, const_arrays, shape_tuples, weights, dev, get_val, np, torch, numpy_helper)
        for node_idx, node in enumerate(graph_proto.node):
            ctx.node_idx = node_idx
            handler = _ONNX_OP_HANDLERS.get(node.op_type)
            if handler is None:
                raise NotImplementedError(f"ONNX op '{node.op_type}' is not yet lowered by Aether")
            handler(ctx, node, list(node.input), list(node.output))

        g.output(*(env[o.name] for o in graph_proto.output))

    return CompiledModel(g.build_ir(run_pipeline=True)), weights
