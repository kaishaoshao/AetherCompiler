"""Layer 6 Importer: PyTorch `torch.export` (Core ATen FX) -> `aether_r` -> `aether`.

核心增强：
  1. 递归解析 SymPy AST（Add / Mul / FloorDiv / Mod / Integer / Symbol）精准映射为 L0 `aether_sh.expr`，
     彻底解决复合 `SymInt`（如 `2*batch`、`seq_len // 2`、`seq_len + 1`）映射失败的问题；
  2. 提供 `analyze_torch_export_coverage(exported_program)` 覆盖率与未支持算子诊断器；
  3. 覆盖 28+ 高频 Core ATen 算子（Linear/Matmul/Conv/Norm/Softmax/Math/Reduction/Cat/Slice/Embedding/Cast）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from aether.dtype import DType, DeviceRef
from aether.graph import Graph, TensorType, Weight, ops
from aether.graph.dim import AlgebraicDim, Dim, StaticDim, SymbolicDim
from aether.nn import CompiledModel

SUPPORTED_ATEN_OPS = frozenset({
    "aten.linear.default",
    "aten.mm.default",
    "aten.bmm.default",
    "aten.matmul.default",
    "aten.addmm.default",
    "aten.add.Tensor",
    "aten.add.Scalar",
    "aten.sub.Tensor",
    "aten.mul.Tensor",
    "aten.mul.Scalar",
    "aten.div.Tensor",
    "aten.div.Scalar",
    "aten.silu.default",
    "aten.relu.default",
    "aten.gelu.default",
    "aten.sigmoid.default",
    "aten.tanh.default",
    "aten.exp.default",
    "aten.sqrt.default",
    "aten.neg.default",
    "aten.layer_norm.default",
    "aten.native_layer_norm.default",
    "aten.mean.dim",
    "aten.sum.dim_IntList",
    "aten.cat.default",
    "aten.slice.Tensor",
    "aten.unsqueeze.default",
    "aten.squeeze.dim",
    "aten.reshape.default",
    "aten.view.default",
    "aten.permute.default",
    "aten.transpose.int",
    "aten._softmax.default",
    "aten.softmax.int",
    "aten.embedding.default",
    "aten.conv2d.default",
    "aten.convolution.default",
    "aten._to_copy.default",
    "aten.rms_norm.default",
    "aten.rsqrt.default",
    "aten.pow.Tensor_Scalar",
    "aten.expand.default",
    "aten.broadcast_to.default",
    "aten.split.Tensor",
    "aten.chunk.default",
    "aten.clone.default",
    "aten.contiguous.default",
    "aten.alias.default",
})


@dataclass(frozen=True)
class TorchExportCoverageReport:
    total_nodes: int
    supported_nodes: int
    coverage_ratio: float
    op_histogram: dict[str, int]
    unsupported_ops: dict[str, int]


def analyze_torch_export_coverage(exported_program: Any) -> TorchExportCoverageReport:
    """导入前静态诊断：统计 ExportedProgram 的 Core ATen 算子分布与覆盖率（自动忽略纯 SymInt 元数据计算）。"""
    import torch

    hist: dict[str, int] = {}
    unsupported: dict[str, int] = {}
    supported_cnt = 0
    total = 0
    for node in exported_program.graph.nodes:
        if node.op != "call_function":
            continue
        tname = str(node.target)
        if tname in ("_operator.getitem", "<built-in function getitem>", "aten.sym_size.int", "aten.sym_numel.default"):
            continue
        if "val" in node.meta and isinstance(node.meta["val"], (int, torch.SymInt)):
            continue
        total += 1
        hist[tname] = hist.get(tname, 0) + 1
        if tname in SUPPORTED_ATEN_OPS:
            supported_cnt += 1
        else:
            unsupported[tname] = unsupported.get(tname, 0) + 1
    ratio = (supported_cnt / total) if total > 0 else 1.0
    return TorchExportCoverageReport(total, supported_cnt, ratio, hist, unsupported)


def _torch_dtype_to_aether(tdtype: Any) -> DType:
    import torch

    mapping = {
        torch.float32: DType.f32,
        torch.float16: DType.f16,
        torch.bfloat16: DType.bf16,
        torch.int64: DType.i64,
        torch.int32: DType.i32,
        torch.int8: DType.i8,
        torch.uint8: DType.u8,
        torch.bool: DType.bool,
    }
    if tdtype not in mapping:
        raise TypeError(f"Unsupported torch dtype for Aether import: {tdtype}")
    return mapping[tdtype]


def _sympy_to_dim(expr: Any) -> Dim:
    """将 PyTorch SymInt 背后的 SymPy AST 递归精准翻译为 Aether L0 Dim（含 AlgebraicDim）。"""
    import sympy

    if isinstance(expr, int):
        return StaticDim(int(expr))
    if isinstance(expr, sympy.Integer):
        return StaticDim(int(expr))
    if isinstance(expr, sympy.Symbol):
        return SymbolicDim(str(expr))

    cls_name = type(expr).__name__
    if cls_name == "FloorDiv" or (hasattr(expr, "func") and getattr(expr.func, "__name__", "") == "FloorDiv"):
        return AlgebraicDim.canonical("floordiv", _sympy_to_dim(expr.args[0]), _sympy_to_dim(expr.args[1]))
    if isinstance(expr, sympy.Mod):
        return AlgebraicDim.canonical("mod", _sympy_to_dim(expr.args[0]), _sympy_to_dim(expr.args[1]))
    if isinstance(expr, sympy.Min):
        acc = _sympy_to_dim(expr.args[0])
        for a in expr.args[1:]:
            acc = AlgebraicDim.canonical("min", acc, _sympy_to_dim(a))
        return acc
    if isinstance(expr, sympy.Max):
        acc = _sympy_to_dim(expr.args[0])
        for a in expr.args[1:]:
            acc = AlgebraicDim.canonical("max", acc, _sympy_to_dim(a))
        return acc
    if isinstance(expr, sympy.Add):
        pos_terms: list[Dim] = []
        neg_terms: list[Dim] = []
        for arg in expr.args:
            if isinstance(arg, sympy.Integer) and int(arg) < 0:
                neg_terms.append(StaticDim(-int(arg)))
            elif isinstance(arg, sympy.Mul) and isinstance(arg.args[0], sympy.Integer) and int(arg.args[0]) == -1:
                rest = sympy.Mul(*arg.args[1:])
                neg_terms.append(_sympy_to_dim(rest))
            else:
                pos_terms.append(_sympy_to_dim(arg))
        if not pos_terms:
            raise ValueError(f"Unsupported purely negative symbolic dimension: {expr}")
        acc = pos_terms[0]
        for t in pos_terms[1:]:
            acc = AlgebraicDim.canonical("add", acc, t)
        for t in neg_terms:
            acc = AlgebraicDim.canonical("sub", acc, t)
        return acc
    if isinstance(expr, sympy.Mul):
        num_terms: list[Dim] = []
        den_terms: list[Dim] = []
        for arg in expr.args:
            if isinstance(arg, sympy.Rational) and not isinstance(arg, sympy.Integer):
                if int(arg.p) != 1:
                    num_terms.append(StaticDim(int(arg.p)))
                den_terms.append(StaticDim(int(arg.q)))
            elif isinstance(arg, sympy.Pow) and arg.args[1] == -1:
                den_terms.append(_sympy_to_dim(arg.args[0]))
            else:
                num_terms.append(_sympy_to_dim(arg))
        acc = num_terms[0] if num_terms else StaticDim(1)
        for t in num_terms[1:]:
            acc = AlgebraicDim.canonical("mul", acc, t)
        for t in den_terms:
            acc = AlgebraicDim.canonical("floordiv", acc, t)
        return acc

    raise ValueError(f"Unsupported symbolic dimension AST in torch.export: {expr!r} (type={type(expr)})")


def _fx_dim_to_aether(s: Any) -> Dim:
    if isinstance(s, int):
        return StaticDim(int(s))
    node = getattr(s, "node", None)
    if node is not None and hasattr(node, "expr"):
        return _sympy_to_dim(node.expr)
    if hasattr(s, "args") and hasattr(s, "func"):
        return _sympy_to_dim(s)
    return SymbolicDim(str(s))


def _fx_shape_to_dims(shape: Sequence[Any]) -> list[Dim]:
    return [_fx_dim_to_aether(s) for s in shape]


def _resolve_fx_dim_arg(arg: Any, env: dict[Any, Any]) -> Dim:
    if isinstance(arg, int):
        return StaticDim(int(arg))
    if hasattr(arg, "meta") and "val" in arg.meta:
        return _fx_dim_to_aether(arg.meta["val"])
    return _fx_dim_to_aether(arg)


def from_torch_export(
    module: Any,
    example_args: tuple[Any, ...],
    *,
    dynamic_shapes: Any = None,
    name: str | None = None,
    device: DeviceRef | None = None,
) -> tuple[CompiledModel, dict[str, Any]]:
    """通过 torch.export 将任意 PyTorch nn.Module 统一下降到 Layer 1 `aether` IR。"""
    import torch

    dev = device or DeviceRef.NPU(0)
    ep = torch.export.export(module, example_args, dynamic_shapes=dynamic_shapes)
    graph_sig = ep.graph_signature
    state_dict = ep.state_dict

    param_and_buf_inputs: dict[str, str] = {}
    param_and_buf_inputs.update(graph_sig.inputs_to_parameters)
    param_and_buf_inputs.update(graph_sig.inputs_to_buffers)

    user_input_nodes = []
    input_types: list[TensorType] = []
    for node in ep.graph.nodes:
        if node.op != "placeholder":
            continue
        if node.name in param_and_buf_inputs:
            continue
        val_meta = node.meta["val"]
        user_input_nodes.append(node)
        input_types.append(
            TensorType(
                _torch_dtype_to_aether(val_meta.dtype),
                _fx_shape_to_dims(val_meta.shape),
                device=dev,
            )
        )

    weights: dict[str, Any] = {}
    graph_name = name or module.__class__.__name__.lower()

    with Graph(graph_name, input_types) as g:
        env: dict[Any, Any] = {}
        user_in_iter = iter(g.inputs)

        for node in ep.graph.nodes:
            if node.op == "placeholder":
                if node.name in param_and_buf_inputs:
                    wname = param_and_buf_inputs[node.name]
                    wt = state_dict[wname].detach()
                    weights[wname] = wt
                    env[node] = ops.constant_external(
                        Weight(wname, _torch_dtype_to_aether(wt.dtype), tuple(wt.shape), device=dev)
                    )
                else:
                    env[node] = next(user_in_iter)
                continue

            if node.op == "output":
                outs = node.args[0]
                if not isinstance(outs, (tuple, list)):
                    outs = (outs,)
                g.output(*(env[o] for o in outs))
                continue

            if node.op != "call_function":
                raise NotImplementedError(f"Unsupported FX node op: {node.op}")

            target_name = str(node.target)
            a = node.args
            kw = node.kwargs

            # 跳过纯 SymInt 元数据计算节点（如 aten.sym_size / operator.mul on SymInt）
            if target_name in ("aten.sym_size.int", "aten.sym_numel.default") or (
                "val" in node.meta and isinstance(node.meta["val"], (int, torch.SymInt))
            ):
                continue

            if target_name in ("_operator.getitem", "<built-in function getitem>"):
                env[node] = env[a[0]][int(a[1])]
                continue

            if target_name == "aten.linear.default":
                x, w = env[a[0]], env[a[1]]
                y = ops.matmul(x, ops.transpose(w, [1, 0]))
                if len(a) > 2 and a[2] is not None:
                    y = ops.add(y, env[a[2]])
                env[node] = y
            elif target_name == "aten.addmm.default":
                bias, x, w = env[a[0]], env[a[1]], env[a[2]]
                y = ops.matmul(x, w)
                env[node] = ops.add(y, bias)
            elif target_name in ("aten.mm.default", "aten.bmm.default", "aten.matmul.default"):
                env[node] = ops.matmul(env[a[0]], env[a[1]])
            elif target_name in ("aten.add.Tensor", "aten.add.Scalar"):
                def _to_tv(arg_v, ref_dt):
                    if isinstance(arg_v, (int, float)):
                        cn = f"_const_scalar_{len(weights)}"
                        weights[cn] = torch.tensor([float(arg_v)], dtype=torch.float32)
                        return ops.constant_external(Weight(cn, ref_dt, (1,), device=dev))
                    return env[arg_v]
                ref_dt = env[a[0]].type.dtype if not isinstance(a[0], (int, float)) else env[a[1]].type.dtype
                env[node] = ops.add(_to_tv(a[0], ref_dt), _to_tv(a[1], ref_dt))
            elif target_name in ("aten.sub.Tensor", "aten.sub.Scalar"):
                def _to_tv_sub(arg_v, ref_dt):
                    if isinstance(arg_v, (int, float)):
                        cn = f"_const_scalar_{len(weights)}"
                        weights[cn] = torch.tensor([float(arg_v)], dtype=torch.float32)
                        return ops.constant_external(Weight(cn, ref_dt, (1,), device=dev))
                    return env[arg_v]
                ref_dt = env[a[0]].type.dtype if not isinstance(a[0], (int, float)) else env[a[1]].type.dtype
                env[node] = ops.sub(_to_tv_sub(a[0], ref_dt), _to_tv_sub(a[1], ref_dt))
            elif target_name in ("aten.mul.Tensor", "aten.mul.Scalar"):
                if isinstance(a[1], (int, float)):
                    env[node] = ops.scale(env[a[0]], float(a[1]))
                elif isinstance(a[0], (int, float)):
                    env[node] = ops.scale(env[a[1]], float(a[0]))
                else:
                    env[node] = ops.mul(env[a[0]], env[a[1]])
            elif target_name in ("aten.div.Tensor", "aten.div.Scalar"):
                if isinstance(a[1], (int, float)):
                    env[node] = ops.scale(env[a[0]], 1.0 / float(a[1]))
                elif isinstance(a[0], (int, float)):
                    rhs = env[a[1]]
                    cn = f"_const_scalar_{len(weights)}"
                    weights[cn] = torch.tensor([float(a[0])], dtype=torch.float32)
                    c = ops.constant_external(Weight(cn, rhs.type.dtype, (1,), device=dev))
                    env[node] = ops.div(c, rhs)
                else:
                    env[node] = ops.div(env[a[0]], env[a[1]])
            elif target_name == "aten.silu.default":
                env[node] = ops.silu(env[a[0]])
            elif target_name == "aten.relu.default":
                env[node] = ops.relu(env[a[0]])
            elif target_name == "aten.gelu.default":
                approx = str(kw.get("approximate", "none"))
                env[node] = ops.gelu(env[a[0]], approximate=approx)
            elif target_name == "aten.sigmoid.default":
                env[node] = ops.sigmoid(env[a[0]])
            elif target_name == "aten.tanh.default":
                env[node] = ops.tanh(env[a[0]])
            elif target_name == "aten.exp.default":
                env[node] = ops.exp(env[a[0]])
            elif target_name == "aten.sqrt.default":
                env[node] = ops.sqrt(env[a[0]])
            elif target_name == "aten.neg.default":
                env[node] = ops.neg(env[a[0]])
            elif target_name in ("aten.layer_norm.default", "aten.native_layer_norm.default"):
                x = env[a[0]]
                w = env[a[2]] if len(a) > 2 and a[2] is not None else None
                b = env[a[3]] if len(a) > 3 and a[3] is not None else None
                eps = float(a[4]) if len(a) > 4 else 1e-5
                if w is None:
                    raise NotImplementedError("layer_norm without affine weight not yet lowered")
                res = ops.layer_norm(x, w, b, eps=eps)
                env[node] = (res,) if target_name == "aten.native_layer_norm.default" else res
            elif target_name == "aten.mean.dim":
                x = env[a[0]]
                dims_arg = list(a[1]) if isinstance(a[1], (list, tuple)) else [int(a[1])]
                keepdim = bool(a[2]) if len(a) > 2 else False
                cur = x
                for ax in sorted([int(d) if int(d) >= 0 else int(d) + cur.type.rank for d in dims_arg], reverse=True):
                    cur = ops.reduce_mean(cur, axis=ax, keepdims=keepdim)
                env[node] = cur
            elif target_name == "aten.sum.dim_IntList":
                x = env[a[0]]
                dims_arg = list(a[1]) if isinstance(a[1], (list, tuple)) else [int(a[1])]
                keepdim = bool(a[2]) if len(a) > 2 else False
                cur = x
                for ax in sorted([int(d) if int(d) >= 0 else int(d) + cur.type.rank for d in dims_arg], reverse=True):
                    cur = ops.reduce_sum(cur, axis=ax, keepdims=keepdim)
                env[node] = cur
            elif target_name == "aten.cat.default":
                tensors = [env[t] for t in a[0]]
                axis = int(a[1]) if len(a) > 1 else 0
                env[node] = ops.concat(tensors, axis=axis)
            elif target_name == "aten.slice.Tensor":
                x = env[a[0]]
                axis = int(a[1]) if len(a) > 1 else 0
                start = int(a[2]) if len(a) > 2 and a[2] is not None else 0
                end_raw = a[3] if len(a) > 3 else None
                rank = x.type.rank
                norm_axis = axis + rank if axis < 0 else axis
                if end_raw is None or (isinstance(end_raw, int) and end_raw > 2**60):
                    dim = x.type.shape[norm_axis]
                    if not isinstance(dim, StaticDim):
                        raise NotImplementedError("Dynamic open-ended slice end not yet supported")
                    end = dim.value
                else:
                    end = int(end_raw)
                env[node] = ops.slice_axis(x, norm_axis, start, end)
            elif target_name == "aten.unsqueeze.default":
                x = env[a[0]]
                dim = int(a[1])
                rank = x.type.rank
                norm = dim + rank + 1 if dim < 0 else dim
                shp = list(x.type.shape)
                shp.insert(norm, StaticDim(1))
                env[node] = ops.reshape(x, shp)
            elif target_name == "aten.squeeze.dim":
                x = env[a[0]]
                dim = int(a[1])
                rank = x.type.rank
                norm = dim + rank if dim < 0 else dim
                shp = [d for i, d in enumerate(x.type.shape) if i != norm]
                env[node] = ops.reshape(x, shp)
            elif target_name in ("aten.reshape.default", "aten.view.default"):
                x = env[a[0]]
                if "val" in node.meta:
                    dims = _fx_shape_to_dims(node.meta["val"].shape)
                else:
                    dims = [_resolve_fx_dim_arg(d, env) for d in a[1]]
                env[node] = ops.reshape(x, dims)
            elif target_name == "aten.permute.default":
                env[node] = ops.transpose(env[a[0]], [int(p) for p in a[1]])
            elif target_name == "aten.transpose.int":
                x = env[a[0]]
                rank = x.type.rank
                d0 = int(a[1]) + rank if int(a[1]) < 0 else int(a[1])
                d1 = int(a[2]) + rank if int(a[2]) < 0 else int(a[2])
                perm = list(range(rank))
                perm[d0], perm[d1] = perm[d1], perm[d0]
                env[node] = ops.transpose(x, perm)
            elif target_name in ("aten._softmax.default", "aten.softmax.int"):
                env[node] = ops.softmax(env[a[0]], axis=int(a[1]))
            elif target_name == "aten.embedding.default":
                env[node] = ops.embedding(env[a[1]], env[a[0]])
            elif target_name == "aten.conv2d.default":
                x, w = env[a[0]], env[a[1]]
                b = env[a[2]] if len(a) > 2 and a[2] is not None else None
                stride = tuple(a[3]) if len(a) > 3 else (1, 1)
                padding = tuple(a[4]) if len(a) > 4 else (0, 0)
                dilation = tuple(a[5]) if len(a) > 5 else (1, 1)
                groups = int(a[6]) if len(a) > 6 else 1
                env[node] = ops.conv2d(x, w, b, stride=stride, padding=padding, dilation=dilation, groups=groups)
            elif target_name == "aten.convolution.default":
                x, w = env[a[0]], env[a[1]]
                b = env[a[2]] if len(a) > 2 and a[2] is not None else None
                stride = tuple(a[3])
                padding = tuple(a[4])
                dilation = tuple(a[5])
                groups = int(a[8])
                if x.type.rank == 4:
                    env[node] = ops.conv2d(x, w, b, stride=stride, padding=padding, dilation=dilation, groups=groups)
                elif x.type.rank == 3:
                    env[node] = ops.conv1d(x, w, b, stride=stride[0], padding=padding[0], dilation=dilation[0], groups=groups)
                else:
                    raise NotImplementedError(f"aten.convolution rank {x.type.rank} not supported")
            elif target_name == "aten._to_copy.default":
                x = env[a[0]]
                dst_dt = _torch_dtype_to_aether(kw["dtype"]) if "dtype" in kw and kw["dtype"] is not None else x.type.dtype
                env[node] = ops.cast(x, dst_dt) if dst_dt != x.type.dtype else x
            elif target_name in ("aten.clone.default", "aten.contiguous.default", "aten.alias.default"):
                env[node] = env[a[0]]
            elif target_name == "aten.rms_norm.default":
                x = env[a[0]]
                w = env[a[2]] if len(a) > 2 and a[2] is not None else None
                eps = float(a[3]) if len(a) > 3 and a[3] is not None else 1e-6
                if w is None:
                    last_d = x.type.shape[-1]
                    if not isinstance(last_d, StaticDim):
                        raise NotImplementedError("rms_norm without weight requires static last dim")
                    wn = f"_const_rmsnorm_ones_{len(weights)}"
                    weights[wn] = torch.ones((last_d.value,), dtype=torch.float32)
                    w = ops.constant_external(Weight(wn, x.type.dtype, (last_d.value,), device=dev))
                env[node] = ops.rms_norm(x, w, eps=eps)
            elif target_name == "aten.rsqrt.default":
                x = env[a[0]]
                cn = f"_const_one_{len(weights)}"
                weights[cn] = torch.tensor([1.0], dtype=torch.float32)
                one = ops.constant_external(Weight(cn, x.type.dtype, (1,), device=dev))
                env[node] = ops.div(one, ops.sqrt(x))
            elif target_name == "aten.pow.Tensor_Scalar":
                x = env[a[0]]
                exp_v = float(a[1])
                if abs(exp_v - 2.0) < 1e-6:
                    env[node] = ops.mul(x, x)
                elif abs(exp_v - 0.5) < 1e-6:
                    env[node] = ops.sqrt(x)
                elif abs(exp_v + 0.5) < 1e-6:
                    cn = f"_const_one_{len(weights)}"
                    weights[cn] = torch.tensor([1.0], dtype=torch.float32)
                    one = ops.constant_external(Weight(cn, x.type.dtype, (1,), device=dev))
                    env[node] = ops.div(one, ops.sqrt(x))
                elif abs(exp_v - 1.0) < 1e-6:
                    env[node] = x
                else:
                    raise NotImplementedError(f"aten.pow.Tensor_Scalar exponent {exp_v} not supported")
            elif target_name in ("aten.expand.default", "aten.broadcast_to.default"):
                x = env[a[0]]
                raw_dims = list(a[1])
                in_off = len(raw_dims) - x.type.rank
                target_dims = []
                for idx_d, d_arg in enumerate(raw_dims):
                    if isinstance(d_arg, int) and d_arg == -1:
                        target_dims.append(x.type.shape[idx_d - in_off])
                    else:
                        target_dims.append(_resolve_fx_dim_arg(d_arg, env))
                env[node] = ops.broadcast_to(x, target_dims)
            elif target_name in ("aten.split.Tensor", "aten.chunk.default"):
                x = env[a[0]]
                axis = int(a[2]) if len(a) > 2 else 0
                norm_ax = axis + x.type.rank if axis < 0 else axis
                dim_obj = x.type.shape[norm_ax]
                if not isinstance(dim_obj, StaticDim):
                    raise NotImplementedError(f"{target_name} on dynamic dim is not yet supported")
                total_len = dim_obj.value
                if target_name == "aten.chunk.default":
                    chunks = int(a[1])
                    step = (total_len + chunks - 1) // chunks
                    sizes = [min(step, total_len - i * step) for i in range(chunks) if i * step < total_len]
                else:
                    spec = a[1]
                    if isinstance(spec, int):
                        sizes = [min(spec, total_len - off) for off in range(0, total_len, spec)]
                    else:
                        sizes = [int(s) for s in spec]
                pieces = []
                off = 0
                for sz in sizes:
                    pieces.append(ops.slice_axis(x, norm_ax, off, off + sz))
                    off += sz
                env[node] = tuple(pieces)
            else:
                raise NotImplementedError(
                    f"ATen op '{target_name}' is not yet lowered by Aether torch_export importer"
                )

    compiled = CompiledModel(g.build_ir(run_pipeline=True))
    return compiled, weights
