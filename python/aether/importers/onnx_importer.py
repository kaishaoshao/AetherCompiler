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
    "Sub",
    "Mul",
    "Div",
    "MatMul",
    "Gemm",
    "Relu",
    "Gelu",
    "Conv",
    "BatchNormalization",
    "LayerNormalization",
    "Reshape",
    "Flatten",
    "Transpose",
    "Concat",
    "Slice",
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
    BatchNormalization 自动常量折叠为等效仿射 scale*x + offset，
    动态维度 (dim_param) 自动映射为 #aether_sh.sym<...>。
    """
    import numpy as np
    from onnx import numpy_helper
    import torch

    dev = device or DeviceRef.NPU(0)
    model = _load_onnx_proto(model_or_path)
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
                arr = numpy_helper.to_array(_get_attr(node, "value"))
                const_arrays[outs[0]] = arr
                t = torch.from_numpy(np.array(arr, copy=True))
                weights[outs[0]] = t
                a_dtype = DType.i64 if arr.dtype == np.int64 else DType.f32
                env[outs[0]] = ops.constant_external(Weight(outs[0], a_dtype, tuple(arr.shape), device=dev))
            elif op_t == "Add":
                env[outs[0]] = ops.add(get_val(ins[0]), get_val(ins[1]))
            elif op_t == "Sub":
                env[outs[0]] = ops.sub(get_val(ins[0]), get_val(ins[1]))
            elif op_t == "Mul":
                env[outs[0]] = ops.mul(get_val(ins[0]), get_val(ins[1]))
            elif op_t == "Div":
                env[outs[0]] = ops.div(get_val(ins[0]), get_val(ins[1]))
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
                approx = _get_attr(node, "approximate", b"none")
                if isinstance(approx, bytes):
                    approx = approx.decode("utf-8")
                env[outs[0]] = ops.gelu(get_val(ins[0]), approximate=approx)
            elif op_t == "LayerNormalization":
                x_val, scale_val = get_val(ins[0]), get_val(ins[1])
                bias_val = get_val(ins[2]) if len(ins) > 2 and ins[2] else None
                eps = float(_get_attr(node, "epsilon", 1e-5))
                env[outs[0]] = ops.layer_norm(x_val, scale_val, bias_val, eps=eps)
            elif op_t == "BatchNormalization":
                # 推理态 BatchNorm 常量折叠为仿射变换：y = x * eff_scale + eff_bias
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
            elif op_t == "Flatten":
                from aether.graph.dim import AlgebraicDim, Dim, StaticDim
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
                    from aether.graph.dim import AlgebraicDim, Dim, StaticDim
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
