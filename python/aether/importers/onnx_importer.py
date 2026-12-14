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
        shape_tuples: dict[str, tuple[Dim, ...]] = {}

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

        for node_idx, node in enumerate(graph_proto.node):
            op_t = node.op_type
            ins = list(node.input)
            outs = list(node.output)

            if op_t == "Constant":
                val_attr = _get_attr(node, "value")
                arr = numpy_helper.to_array(val_attr)
                const_arrays[outs[0]] = arr
                t = torch.from_numpy(np.array(arr, copy=True))
                weights[outs[0]] = t
                a_dtype = DType.i64 if arr.dtype == np.int64 else (
                    DType.i32 if arr.dtype == np.int32 else (
                        DType.f16 if arr.dtype == np.float16 else DType.f32
                    )
                )
                env[outs[0]] = ops.constant_external(Weight(outs[0], a_dtype, tuple(arr.shape), device=dev))
            elif op_t in ("Identity", "Dropout"):
                env[outs[0]] = get_val(ins[0])
                if ins[0] in const_arrays:
                    const_arrays[outs[0]] = const_arrays[ins[0]]
            elif op_t == "Shape":
                x_val = get_val(ins[0])
                shape_tuples[outs[0]] = x_val.type.shape
                if all(isinstance(d, StaticDim) for d in x_val.type.shape):
                    const_arrays[outs[0]] = np.array([d.value for d in x_val.type.shape], dtype=np.int64)
            elif op_t == "Add":
                env[outs[0]] = ops.add(get_val(ins[0]), get_val(ins[1]))
            elif op_t == "Sub":
                env[outs[0]] = ops.sub(get_val(ins[0]), get_val(ins[1]))
            elif op_t == "Mul":
                env[outs[0]] = ops.mul(get_val(ins[0]), get_val(ins[1]))
            elif op_t == "Div":
                env[outs[0]] = ops.div(get_val(ins[0]), get_val(ins[1]))
            elif op_t == "Neg":
                env[outs[0]] = ops.neg(get_val(ins[0]))
            elif op_t == "Exp":
                env[outs[0]] = ops.exp(get_val(ins[0]))
            elif op_t == "Sqrt":
                env[outs[0]] = ops.sqrt(get_val(ins[0]))
            elif op_t == "Sigmoid":
                env[outs[0]] = ops.sigmoid(get_val(ins[0]))
            elif op_t == "Silu":
                env[outs[0]] = ops.silu(get_val(ins[0]))
            elif op_t == "Tanh":
                env[outs[0]] = ops.tanh(get_val(ins[0]))
            elif op_t == "Pow":
                x_val = get_val(ins[0])
                if ins[1] in const_arrays:
                    exp_v = float(np.asarray(const_arrays[ins[1]]).reshape(-1)[0])
                    if abs(exp_v - 2.0) < 1e-6:
                        env[outs[0]] = ops.mul(x_val, x_val)
                    elif abs(exp_v - 0.5) < 1e-6:
                        env[outs[0]] = ops.sqrt(x_val)
                    elif abs(exp_v - 1.0) < 1e-6:
                        env[outs[0]] = x_val
                    else:
                        raise NotImplementedError(f"ONNX Pow exponent {exp_v} not yet lowered")
                else:
                    raise NotImplementedError("ONNX Pow requires constant exponent")
            elif op_t == "Clip":
                x_val = get_val(ins[0])
                min_v = float(np.asarray(const_arrays[ins[1]]).reshape(-1)[0]) if len(ins) > 1 and ins[1] in const_arrays else None
                max_v = float(np.asarray(const_arrays[ins[2]]).reshape(-1)[0]) if len(ins) > 2 and ins[2] in const_arrays else None
                if min_v == 0.0 and max_v is None:
                    env[outs[0]] = ops.relu(x_val)
                else:
                    raise NotImplementedError(f"ONNX Clip(min={min_v}, max={max_v}) not yet lowered")
            elif op_t == "Cast":
                dst_dt = _onnx_elem_type_to_aether(int(_get_attr(node, "to")))
                x_val = get_val(ins[0])
                env[outs[0]] = ops.cast(x_val, dst_dt) if dst_dt != x_val.type.dtype else x_val
            elif op_t == "MatMul":
                env[outs[0]] = ops.matmul(get_val(ins[0]), get_val(ins[1]))
            elif op_t == "Gemm":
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
                approx = str(_get_attr(node, "approximate", "none"))
                env[outs[0]] = ops.gelu(get_val(ins[0]), approximate=approx)
            elif op_t == "LayerNormalization":
                x_val, scale_val = get_val(ins[0]), get_val(ins[1])
                bias_val = get_val(ins[2]) if len(ins) > 2 and ins[2] else None
                eps = float(_get_attr(node, "epsilon", 1e-5))
                env[outs[0]] = ops.layer_norm(x_val, scale_val, bias_val, eps=eps)
            elif op_t == "BatchNormalization":
                x_val = get_val(ins[0])
                gamma = const_arrays[ins[1]].astype(np.float32)
                beta = const_arrays[ins[2]].astype(np.float32)
                mean = const_arrays[ins[3]].astype(np.float32)
                var = const_arrays[ins[4]].astype(np.float32)
                eps = float(_get_attr(node, "epsilon", 1e-5))
                inv_std = 1.0 / np.sqrt(var + eps)
                eff_s = (gamma * inv_std).astype(np.float32)
                eff_b = (beta - mean * eff_s).astype(np.float32)
                bcast_shape = (1, eff_s.shape[0]) + (1,) * (x_val.type.rank - 2)
                s_name = f"__bn_{node_idx}_scale"
                b_name = f"__bn_{node_idx}_bias"
                weights[s_name] = torch.from_numpy(eff_s.reshape(bcast_shape))
                weights[b_name] = torch.from_numpy(eff_b.reshape(bcast_shape))
                s_val = ops.constant_external(Weight(s_name, DType.f32, bcast_shape, device=dev))
                b_val = ops.constant_external(Weight(b_name, DType.f32, bcast_shape, device=dev))
                env[outs[0]] = ops.add(ops.mul(x_val, s_val), b_val)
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
            elif op_t in ("ReduceMean", "ReduceSum"):
                x_val = get_val(ins[0])
                keepdims = bool(int(_get_attr(node, "keepdims", 1)))
                if len(ins) > 1 and ins[1] in const_arrays:
                    axes = [int(v) for v in np.asarray(const_arrays[ins[1]]).reshape(-1).tolist()]
                else:
                    axes_attr = _get_attr(node, "axes", None)
                    axes = [int(v) for v in axes_attr] if axes_attr is not None else list(range(x_val.type.rank))
                cur = x_val
                norm_axes = sorted([a + cur.type.rank if a < 0 else a for a in axes], reverse=True)
                for ax in norm_axes:
                    cur = ops.reduce_mean(cur, axis=ax, keepdims=keepdims) if op_t == "ReduceMean" else ops.reduce_sum(cur, axis=ax, keepdims=keepdims)
                env[outs[0]] = cur
            elif op_t == "Unsqueeze":
                x_val = get_val(ins[0])
                if len(ins) > 1 and ins[1] in const_arrays:
                    axes = [int(v) for v in np.asarray(const_arrays[ins[1]]).reshape(-1).tolist()]
                else:
                    axes = [int(v) for v in _get_attr(node, "axes", [])]
                out_rank = x_val.type.rank + len(axes)
                norm_axes = sorted([a + out_rank if a < 0 else a for a in axes])
                shp = list(x_val.type.shape)
                for ax in norm_axes:
                    shp.insert(ax, StaticDim(1))
                env[outs[0]] = ops.reshape(x_val, shp)
            elif op_t == "Squeeze":
                x_val = get_val(ins[0])
                if len(ins) > 1 and ins[1] in const_arrays:
                    axes = [int(v) for v in np.asarray(const_arrays[ins[1]]).reshape(-1).tolist()]
                else:
                    axes_attr = _get_attr(node, "axes", None)
                    axes = [int(v) for v in axes_attr] if axes_attr is not None else [
                        i for i, d in enumerate(x_val.type.shape) if isinstance(d, StaticDim) and d.value == 1
                    ]
                norm_set = {a + x_val.type.rank if a < 0 else a for a in axes}
                shp = [d for i, d in enumerate(x_val.type.shape) if i not in norm_set]
                env[outs[0]] = ops.reshape(x_val, shp)
            elif op_t == "Flatten":
                x_val = get_val(ins[0])
                axis = int(_get_attr(node, "axis", 1))
                if axis < 0:
                    axis += x_val.type.rank
                d0: Dim = StaticDim(1)
                for d in x_val.type.shape[:axis]:
                    d0 = AlgebraicDim.canonical("mul", d0, d)
                d1: Dim = StaticDim(1)
                for d in x_val.type.shape[axis:]:
                    d1 = AlgebraicDim.canonical("mul", d1, d)
                env[outs[0]] = ops.reshape(x_val, [d0, d1])
            elif op_t == "Reshape":
                x_val = get_val(ins[0])
                if ins[1] not in const_arrays:
                    raise ValueError(f"ONNX Reshape requires constant shape tensor: {ins[1]}")
                raw_shape = [int(v) for v in const_arrays[ins[1]].tolist()]
                resolved = [
                    x_val.type.shape[idx] if v == 0 else v for idx, v in enumerate(raw_shape)
                ]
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
                env[outs[0]] = ops.reshape(x_val, resolved)
            elif op_t == "Transpose":
                x_val = get_val(ins[0])
                perm = list(_get_attr(node, "perm", list(reversed(range(x_val.type.rank)))))
                env[outs[0]] = ops.transpose(x_val, perm)
            elif op_t == "Concat":
                axis = int(_get_attr(node, "axis", 0))
                env[outs[0]] = ops.concat([get_val(i) for i in ins], axis=axis)
            elif op_t == "Slice":
                x_val = get_val(ins[0])
                starts = [int(v) for v in const_arrays[ins[1]].tolist()]
                ends = [int(v) for v in const_arrays[ins[2]].tolist()]
                axes = [int(v) for v in const_arrays[ins[3]].tolist()] if len(ins) > 3 and ins[3] else list(range(len(starts)))
                cur = x_val
                for ax, st, en in zip(axes, starts, ends):
                    cur = ops.slice_axis(cur, ax, st, en)
                env[outs[0]] = cur
            elif op_t == "Split":
                x_val = get_val(ins[0])
                axis = int(_get_attr(node, "axis", 0))
                norm_axis = axis + x_val.type.rank if axis < 0 else axis
                if len(ins) > 1 and ins[1] in const_arrays:
                    splits = [int(v) for v in np.asarray(const_arrays[ins[1]]).reshape(-1).tolist()]
                else:
                    split_attr = _get_attr(node, "split", None)
                    if split_attr is not None:
                        splits = [int(v) for v in split_attr]
                    else:
                        dim = x_val.type.shape[norm_axis]
                        if not isinstance(dim, StaticDim):
                            raise NotImplementedError("ONNX equal Split on dynamic dim requires explicit split sizes")
                        n_out = len(outs)
                        chunk = dim.value // n_out
                        splits = [chunk] * n_out
                offset = 0
                for out_name, sz in zip(outs, splits):
                    env[out_name] = ops.slice_axis(x_val, norm_axis, offset, offset + sz)
                    offset += sz
            elif op_t == "Softmax":
                axis = int(_get_attr(node, "axis", -1))
                env[outs[0]] = ops.softmax(get_val(ins[0]), axis=axis)
            elif op_t == "Gather":
                axis = int(_get_attr(node, "axis", 0))
                if axis != 0:
                    raise NotImplementedError("ONNX Gather currently supports axis=0 (embedding)")
                env[outs[0]] = ops.embedding(get_val(ins[1]), get_val(ins[0]))
            elif op_t in ("SimplifiedLayerNormalization", "RMSNormalization"):
                eps = float(_get_attr(node, "epsilon", 1e-6))
                env[outs[0]] = ops.rms_norm(get_val(ins[0]), get_val(ins[1]), eps=eps)
            elif op_t == "Reciprocal":
                x_val = get_val(ins[0])
                cn = f"_onnx_one_{len(weights)}"
                weights[cn] = np.array([1.0], dtype=np.float32)
                one = ops.constant_external(Weight(cn, x_val.type.dtype, (1,), device=dev))
                env[outs[0]] = ops.div(one, x_val)
            elif op_t == "Expand":
                x_val = get_val(ins[0])
                tgt = [int(v) for v in np.asarray(const_arrays[ins[1]]).reshape(-1).tolist()]
                # ONNX Expand broadcasts with max(in_dim, tgt_dim) semantics
                in_s = list(x_val.type.shape)
                pad_in = [StaticDim(1)] * max(0, len(tgt) - len(in_s)) + in_s
                pad_tg = [1] * max(0, len(in_s) - len(tgt)) + tgt
                out_dims = [
                    d if (not isinstance(d, StaticDim) or (t == 1 and d.value > 1)) else StaticDim(t)
                    for d, t in zip(pad_in, pad_tg)
                ]
                env[outs[0]] = ops.broadcast_to(x_val, out_dims)
            elif op_t == "CastLike":
                x_val = get_val(ins[0])
                like_val = get_val(ins[1])
                env[outs[0]] = ops.cast(x_val, like_val.type.dtype) if x_val.type.dtype != like_val.type.dtype else x_val
            elif op_t == "QuickGelu":
                alpha = float(_get_attr(node, "alpha", 1.702))
                x_val = get_val(ins[0])
                env[outs[0]] = ops.mul(x_val, ops.sigmoid(ops.scale(x_val, alpha)))
            else:
                raise NotImplementedError(f"ONNX op '{op_t}' is not yet lowered by Aether")

        g.output(*(env[o.name] for o in graph_proto.output))

    return CompiledModel(g.build_ir(run_pipeline=True)), weights
