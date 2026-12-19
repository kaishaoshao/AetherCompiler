"""Layer 6 Zero-Dependency Reference Graph Interpreter & PrecisionDebugger (strictly consumes Layer 1 aether IR).

已同步全部 Route A + Route C Layer 1 算子（含 math/reduction/cast/concat/slice/layer_norm/
multi-device collectives 与递归 `aether.call`），即使在无 PyTorch 的轻量环境下也可直接做精确数值对拍！
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable

from aether.graph.dim import AlgebraicDim, Dim, StaticDim, SymbolicDim
from aether.graph.ir import GraphModuleIR, OpRecord
from aether.graph.types import BufferType, ChainType, TensorType
from aether.interpreter.array_ops import (
    RefTensor,
    cosine_similarity,
    max_abs_diff,
    ref_add,
    ref_embedding,
    ref_matmul,
    ref_mul,
    ref_rms_norm,
    ref_silu,
    ref_softmax,
)

_CUSTOM_HANDLERS: dict[str, Callable[..., list[Any]]] = {}


def register_custom_ref(symbol: str):
    """注册 aether.custom 的参考实现（芯片未出时用于数值对拍）。"""

    def decorator(fn: Callable[..., list[Any]]) -> Callable[..., list[Any]]:
        _CUSTOM_HANDLERS[symbol] = fn
        return fn

    return decorator


@dataclass
class OpTraceEntry:
    op_name: str
    loc: tuple[str, int]
    shape: tuple[int, ...]
    min_val: float
    max_val: float


class PrecisionDebugger:
    """逐算子精度与数值健康记录器。"""

    def __init__(self) -> None:
        self.records: list[OpTraceEntry] = []

    def on_tensor(self, op: OpRecord, tensor: RefTensor) -> None:
        self.records.append(
            OpTraceEntry(
                op_name=op.name,
                loc=op.loc,
                shape=tensor.shape,
                min_val=min(tensor.data) if tensor.data else 0.0,
                max_val=max(tensor.data) if tensor.data else 0.0,
            )
        )

    @staticmethod
    def compare(actual: RefTensor, golden: RefTensor) -> tuple[float, float]:
        return cosine_similarity(actual, golden), max_abs_diff(actual, golden)


def _unravel(flat_idx: int, shape: tuple[int, ...]) -> list[int]:
    coords = [0] * len(shape)
    rem = flat_idx
    for i in range(len(shape) - 1, -1, -1):
        coords[i] = rem % shape[i]
        rem //= shape[i]
    return coords


def _ravel(coords: list[int], shape: tuple[int, ...]) -> int:
    idx = 0
    stride = 1
    for i in range(len(shape) - 1, -1, -1):
        idx += coords[i] * stride
        stride *= shape[i]
    return idx


def _ref_reduce(x: RefTensor, axis: int, keepdims: bool, is_mean: bool) -> RefTensor:
    rank = len(x.shape)
    ax = axis + rank if axis < 0 else axis
    out_shape_list = [
        1 if (i == ax and keepdims) else d
        for i, d in enumerate(x.shape)
        if i != ax or keepdims
    ]
    out_shape = tuple(out_shape_list)
    out_size = math.prod(out_shape) if out_shape else 1
    acc = [0.0] * out_size
    ax_len = x.shape[ax]
    for flat_i, val in enumerate(x.data):
        coords = _unravel(flat_i, x.shape)
        out_coords = [0 if (i == ax and keepdims) else coords[i] for i in range(rank) if i != ax or keepdims]
        acc[_ravel(out_coords, out_shape)] += val
    if is_mean and ax_len > 0:
        acc = [v / ax_len for v in acc]
    return RefTensor(acc, out_shape)


def _ref_concat(tensors: list[RefTensor], axis: int) -> RefTensor:
    rank = len(tensors[0].shape)
    ax = axis + rank if axis < 0 else axis
    out_shape = list(tensors[0].shape)
    out_shape[ax] = sum(t.shape[ax] for t in tensors)
    out_shape_t = tuple(out_shape)
    out_data = [0.0] * math.prod(out_shape_t)
    offset = 0
    for t in tensors:
        for flat_i, val in enumerate(t.data):
            coords = _unravel(flat_i, t.shape)
            coords[ax] += offset
            out_data[_ravel(coords, out_shape_t)] = val
        offset += t.shape[ax]
    return RefTensor(out_data, out_shape_t)


def _ref_slice(x: RefTensor, axis: int, start: int, end: int) -> RefTensor:
    rank = len(x.shape)
    ax = axis + rank if axis < 0 else axis
    out_shape = list(x.shape)
    out_shape[ax] = end - start
    out_shape_t = tuple(out_shape)
    out_data = [0.0] * math.prod(out_shape_t)
    for flat_i in range(len(out_data)):
        coords = _unravel(flat_i, out_shape_t)
        src_coords = list(coords)
        src_coords[ax] += start
        out_data[flat_i] = x.data[_ravel(src_coords, x.shape)]
    return RefTensor(out_data, out_shape_t)


def _ref_layer_norm(x: RefTensor, w: RefTensor, b: RefTensor | None, eps: float) -> RefTensor:
    last = x.shape[-1]
    outer = len(x.data) // last
    out = [0.0] * len(x.data)
    for o in range(outer):
        base = o * last
        row = x.data[base : base + last]
        mean = sum(row) / last
        var = sum((v - mean) ** 2 for v in row) / last
        inv = 1.0 / math.sqrt(var + eps)
        for j in range(last):
            val = (row[j] - mean) * inv * w.data[j]
            if b is not None:
                val += b.data[j]
            out[base + j] = val
    return RefTensor(out, x.shape)


class AetherInterpreter:
    """拓扑执行 Layer 1 `aether` IR，并严格验证无隐式广播、符号一致与 Chain 保序。"""

    def __init__(
        self,
        graph_ir: GraphModuleIR,
        weights: dict[str, RefTensor],
        debugger: PrecisionDebugger | None = None,
    ):
        if not graph_ir.is_legalized:
            raise ValueError("AetherInterpreter only executes legalized Layer 1 aether IR")
        graph_ir.verify_contract()
        self.graph_ir = graph_ir
        self.weights = weights
        self.debugger = debugger

    def _bind_symbols(self, runtime_inputs: tuple[RefTensor, ...]) -> dict[str, int]:
        bindings: dict[str, int] = {}
        non_chain_args = [
            (name, ty)
            for name, ty in zip(self.graph_ir.arg_names, self.graph_ir.arg_types)
            if not isinstance(ty, ChainType)
        ]
        if len(runtime_inputs) != len(non_chain_args):
            raise ValueError(
                f"Expected {len(non_chain_args)} runtime inputs, got {len(runtime_inputs)}"
            )

        def _bind_dim(d: Dim, val: int) -> None:
            if isinstance(d, StaticDim):
                if d.value != val:
                    raise ValueError(f"Static dim mismatch: expected {d.value}, got {val}")
            elif isinstance(d, SymbolicDim):
                if d.name in bindings and bindings[d.name] != val:
                    raise ValueError(
                        f"Conflicting binding for symbol '{d.name}': {bindings[d.name]} vs {val}"
                    )
                bindings[d.name] = val
            elif isinstance(d, AlgebraicDim):
                if d.op == "mul" and isinstance(d.rhs, StaticDim) and d.rhs.value != 0:
                    if val % d.rhs.value != 0:
                        raise ValueError(f"Runtime dim {val} not divisible by {d.rhs.value} for {d}")
                    _bind_dim(d.lhs, val // d.rhs.value)
                elif d.op == "add" and isinstance(d.rhs, StaticDim):
                    _bind_dim(d.lhs, val - d.rhs.value)
                elif d.op == "sub" and isinstance(d.rhs, StaticDim):
                    _bind_dim(d.lhs, val + d.rhs.value)

        for (_, ty), arr in zip(non_chain_args, runtime_inputs):
            assert isinstance(ty, (TensorType, BufferType))
            if len(arr.shape) != ty.rank:
                raise ValueError(f"Rank mismatch: expected {ty.rank}, got {len(arr.shape)}")
            for dim_expr, actual_dim in zip(ty.shape, arr.shape):
                _bind_dim(dim_expr, int(actual_dim))
        return bindings

    def execute(self, *inputs: RefTensor) -> list[RefTensor]:
        sym_bindings = self._bind_symbols(inputs)
        env: dict[str, Any] = {}

        in_iter = iter(inputs)
        for name, ty in zip(self.graph_ir.arg_names, self.graph_ir.arg_types):
            if isinstance(ty, ChainType):
                env[name] = "<chain_0>"
            else:
                env[name] = next(in_iter)

        for op in self.graph_ir.ops:
            outs = self._dispatch(op, env, sym_bindings)
            for res_name, out_val in zip(op.results, outs):
                env[res_name] = out_val
                if self.debugger and isinstance(out_val, RefTensor):
                    self.debugger.on_tensor(op, out_val)

        return [
            env[name]
            for name, ty in zip(self.graph_ir.output_names, self.graph_ir.output_types)
            if not isinstance(ty, ChainType)
        ]

    def _dispatch(
        self, op: OpRecord, env: dict[str, Any], sym_bindings: dict[str, int]
    ) -> list[Any]:
        handler = _INTERP_OP_HANDLERS.get(op.name)
        if handler is None:
            raise NotImplementedError(f"Unsupported op in AetherInterpreter: {op.name}")
        args = [env[a] for a in op.operands]
        return handler(self, op, args, env, sym_bindings)


def _exec_const_external(interp: AetherInterpreter, op: OpRecord, args, env, sym):
    wname = op.attrs["weight_name"]
    if wname not in interp.weights:
        raise KeyError(f"External weight '{wname}' not found in WeightRegistry")
    return [interp.weights[wname]]


def _exec_gelu(interp, op, args, env, sym):
    approx = str(op.attrs.get("approximate", "none"))
    if approx == "tanh":
        c = math.sqrt(2.0 / math.pi)
        data = [0.5 * v * (1.0 + math.tanh(c * (v + 0.044715 * v * v * v))) for v in args[0].data]
    else:
        data = [0.5 * v * (1.0 + math.erf(v / math.sqrt(2.0))) for v in args[0].data]
    return [RefTensor(data, args[0].shape)]


def _exec_cast(interp, op, args, env, sym):
    res_ty = op.result_types[0]
    assert isinstance(res_ty, TensorType)
    if res_ty.dtype.value in ("i64", "i32", "i8", "u8"):
        return [RefTensor([float(int(v)) for v in args[0].data], args[0].shape)]
    if res_ty.dtype.value == "bool":
        return [RefTensor([1.0 if v != 0.0 else 0.0 for v in args[0].data], args[0].shape)]
    return [RefTensor(list(args[0].data), args[0].shape)]


def _exec_grouped_matmul(interp, op, args, env, sym):
    lhs, rhs, offsets = args[0], args[1], args[2]
    m_tot, k_dim = lhs.shape
    n_exp, k_rhs, n_dim = rhs.shape
    assert k_dim == k_rhs and offsets.shape == (n_exp + 1,)
    offs = [int(round(v)) for v in offsets.data]
    assert offs[0] == 0 and offs[-1] == m_tot
    out_data = [0.0] * (m_tot * n_dim)
    for e in range(n_exp):
        s, t = offs[e], offs[e + 1]
        for row in range(s, t):
            l_base = row * k_dim
            for col in range(n_dim):
                r_base = e * k_dim * n_dim + col
                out_data[row * n_dim + col] = sum(
                    lhs.data[l_base + kk] * rhs.data[r_base + kk * n_dim] for kk in range(k_dim)
                )
    return [RefTensor(out_data, (m_tot, n_dim))]


def _exec_dequantize(interp, op, args, env, sym):
    qw, sc = args[0], args[1]
    scheme = str(op.attrs["scheme"])
    gs = [int(x) for x in op.attrs.get("group_shape", [1, 32])]
    if scheme in ("fp8_block", "fp8_ue8m0"):
        bh, bw = gs[0], gs[1]
        out_f, in_f = qw.shape
        sc_h, sc_w = sc.shape
        out_data = []
        for r in range(out_f):
            sr = min(r // bh, sc_h - 1)
            for c in range(in_f):
                sv = sc.data[sr * sc_w + min(c // bw, sc_w - 1)]
                if scheme == "fp8_ue8m0":
                    sv = 2.0 ** (float(sv) - 127.0)
                out_data.append(float(qw.data[r * in_f + c]) * float(sv))
        return [RefTensor(out_data, (out_f, in_f))]
    if scheme == "mxfp4":
        lut = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]
        gk = gs[-1]
        out_f, packed_w = qw.shape
        in_f = int(op.result_types[0].shape[1].value)
        packed = (packed_w * 2 == in_f)
        sc_w = sc.shape[1]
        out_data = []
        for r in range(out_f):
            if packed:
                row_vals = []
                for b_idx in range(packed_w):
                    bv = int(qw.data[r * packed_w + b_idx]) & 0xFF
                    row_vals.extend((lut[bv & 0x0F], lut[(bv >> 4) & 0x0F]))
            else:
                row_vals = [lut[int(qw.data[r * in_f + c]) & 0x0F] for c in range(in_f)]
            for c in range(in_f):
                sv = 2.0 ** (float(sc.data[r * sc_w + min(c // gk, sc_w - 1)]) - 127.0)
                out_data.append(row_vals[c] * sv)
        return [RefTensor(out_data, (out_f, in_f))]
    raise NotImplementedError(f"AetherInterpreter quant.dequantize scheme '{scheme}' not implemented")


def _exec_shape_op(op_kind: str):
    def _h(interp, op, args, env, sym):
        res_ty = op.result_types[0]
        assert isinstance(res_ty, TensorType)
        target_shape = tuple(d.evaluate(sym) for d in res_ty.shape)
        return [args[0].broadcast_to(target_shape) if op_kind == "broadcast" else args[0].reshape(target_shape)]
    return _h


def _exec_all_reduce(interp, op, args, env, sym):
    rop = str(op.attrs.get("reduce_op", "sum"))
    n = len(args)
    length = len(args[0].data)
    if rop == "sum":
        red = [sum(args[k].data[i] for k in range(n)) for i in range(length)]
    elif rop == "mean":
        red = [sum(args[k].data[i] for k in range(n)) / n for i in range(length)]
    elif rop == "max":
        red = [max(args[k].data[i] for k in range(n)) for i in range(length)]
    else:
        raise ValueError(f"Unsupported all_reduce op: {rop}")
    return [RefTensor(list(red), args[0].shape) for _ in args]


def _exec_all_to_all(interp, op, args, env, sym):
    n_lanes = len(args)
    s_ax, c_ax = int(op.attrs["split_axis"]), int(op.attrs["concat_axis"])
    chunk_len = args[0].shape[s_ax] // n_lanes
    per_src = [
        [_ref_slice(t, s_ax, i * chunk_len, (i + 1) * chunk_len) for i in range(n_lanes)]
        for t in args
    ]
    return [_ref_concat([per_src[src][dst] for src in range(n_lanes)], c_ax) for dst in range(n_lanes)]


_ASSUME_PREDS = {
    "ge": lambda v, r: v >= r,
    "le": lambda v, r: v <= r,
    "gt": lambda v, r: v > r,
    "lt": lambda v, r: v < r,
    "eq": lambda v, r: v == r,
    "divisible_by": lambda v, r: v % r == 0,
}


def _exec_assume(interp, op, args, env, sym):
    s_name, pred, rhs = str(op.attrs["symbol"]), str(op.attrs["predicate"]), int(op.attrs["rhs"])
    if s_name in sym:
        val = int(sym[s_name])
        fn = _ASSUME_PREDS.get(pred)
        if fn is None or not fn(val, rhs):
            raise ValueError(f"Runtime shape violates aether.assume: {s_name}={val} failed '{pred} {rhs}'")
    return []


def _exec_cond(interp: AetherInterpreter, op, args, env, sym):
    cond_bool = bool(env[op.operands[0]].data[0] != 0.0)
    branch_ops = op.attrs["then_ops"] if cond_bool else op.attrs["else_ops"]
    yield_names = op.attrs["then_yields"] if cond_bool else op.attrs["else_yields"]
    local_env = dict(env)
    for bop in branch_ops:
        for rn, bv in zip(bop.results, interp._dispatch(bop, local_env, sym)):
            local_env[rn] = bv
    return [local_env[y] for y in yield_names]


def _exec_while(interp: AetherInterpreter, op, args, env, sym):
    state_vals = [env[o] for o in op.operands]
    for _ in range(100000):
        c_env = dict(env)
        c_env.update(zip(op.attrs["cond_arg_names"], state_vals))
        for cop in op.attrs["cond_ops"]:
            for rn, cv in zip(cop.results, interp._dispatch(cop, c_env, sym)):
                c_env[rn] = cv
        if not bool(c_env[op.attrs["cond_yield"]].data[0] != 0.0):
            return state_vals
        b_env = dict(env)
        b_env.update(zip(op.attrs["body_arg_names"], state_vals))
        for bop in op.attrs["body_ops"]:
            for rn, bv in zip(bop.results, interp._dispatch(bop, b_env, sym)):
                b_env[rn] = bv
        state_vals = [b_env[y] for y in op.attrs["body_yields"]]
    raise RuntimeError("aether.while exceeded max safety iteration limit (100000)")


def _exec_call(interp: AetherInterpreter, op, args, env, sym):
    sub_ir = interp.graph_ir.subgraphs[str(op.attrs["callee"])]
    tensor_args = [val for val, ty in zip(args, op.operand_types) if not isinstance(ty, ChainType)]
    sub_outs = AetherInterpreter(sub_ir, weights=interp.weights, debugger=interp.debugger).execute(*tensor_args)
    has_chain_out = any(isinstance(t, ChainType) for t in op.result_types)
    return list(sub_outs) + (["<chain>"] if has_chain_out else [])


def _exec_paged_kv_write(interp, op, args, env, sym):
    key, val, k_cache, v_cache, slot_mapping = args[:5]
    num_toks, n_kv, hd = key.shape
    blk_sz = k_cache.shape[1]
    stride_slot = n_kv * hd
    for t in range(num_toks):
        slot = int(round(slot_mapping.data[t]))
        if slot < 0:
            continue
        dst_base = slot * stride_slot
        src_base = t * stride_slot
        for j in range(stride_slot):
            k_cache.data[dst_base + j] = key.data[src_base + j]
            v_cache.data[dst_base + j] = val.data[src_base + j]
    return ["<chain>"]


def _exec_paged_attention(interp, op, args, env, sym):
    q, k_cache, v_cache, bt, ctx_lens, cu_q = args[:6]
    scale = float(op.attrs["scale"])
    causal = bool(op.attrs.get("causal", True))
    num_toks, n_heads, hd = q.shape
    _, blk_sz, n_kv, _ = k_cache.shape
    max_blks, rep = bt.shape[1], n_heads // n_kv
    out_data = [0.0] * (num_toks * n_heads * hd)
    for s_idx in range(ctx_lens.shape[0]):
        q_s, q_e = int(round(cu_q.data[s_idx])), int(round(cu_q.data[s_idx + 1]))
        q_len, c_len = q_e - q_s, int(round(ctx_lens.data[s_idx]))
        for qi in range(q_len):
            tok_pos = q_s + qi
            max_k = (c_len - q_len + qi + 1) if causal else c_len
            for h_i in range(n_heads):
                kv_h = h_i // rep
                q_base = (tok_pos * n_heads + h_i) * hd
                scores = []
                for ki in range(max_k):
                    b_id = int(round(bt.data[s_idx * max_blks + (ki // blk_sz)]))
                    k_base = ((b_id * blk_sz + (ki % blk_sz)) * n_kv + kv_h) * hd
                    scores.append(sum(q.data[q_base + d] * k_cache.data[k_base + d] for d in range(hd)) * scale)
                m_s = max(scores)
                exps = [math.exp(sv - m_s) for sv in scores]
                inv_sum = 1.0 / sum(exps)
                for ki in range(max_k):
                    w = exps[ki] * inv_sum
                    b_id = int(round(bt.data[s_idx * max_blks + (ki // blk_sz)]))
                    v_base = ((b_id * blk_sz + (ki % blk_sz)) * n_kv + kv_h) * hd
                    for d in range(hd):
                        out_data[q_base + d] += w * v_cache.data[v_base + d]
    return [RefTensor(out_data, (num_toks, n_heads, hd)), "<chain>"]


def _exec_custom(interp, op, args, env, sym):
    sym_name = op.attrs["symbol"]
    if sym_name not in _CUSTOM_HANDLERS:
        raise KeyError(f"No reference handler registered for custom op '{sym_name}'")
    return _CUSTOM_HANDLERS[sym_name](*args, **op.attrs.get("parameters", {}))


def _ewise_bin(fn):
    def _h(interp, op, args, env, sym):
        assert args[0].shape == args[1].shape
        return [RefTensor([fn(a, b) for a, b in zip(args[0].data, args[1].data)], args[0].shape)]
    return _h


def _ewise_un(fn):
    def _h(interp, op, args, env, sym):
        return [RefTensor([fn(v) for v in args[0].data], args[0].shape)]
    return _h


_INTERP_OP_HANDLERS: dict[str, Any] = {
    "aether.constant.external": _exec_const_external,
    "aether.add": lambda i, op, a, e, s: [ref_add(a[0], a[1])],
    "aether.sub": _ewise_bin(lambda x, y: x - y),
    "aether.mul": lambda i, op, a, e, s: [ref_mul(a[0], a[1])],
    "aether.div": _ewise_bin(lambda x, y: x / y),
    "aether.scale": lambda i, op, a, e, s: [RefTensor([v * float(op.attrs["factor"]) for v in a[0].data], a[0].shape)],
    "aether.silu": lambda i, op, a, e, s: [ref_silu(a[0])],
    "aether.relu": _ewise_un(lambda v: max(0.0, v)),
    "aether.gelu": _exec_gelu,
    "aether.sigmoid": _ewise_un(lambda v: 1.0 / (1.0 + math.exp(-v))),
    "aether.tanh": _ewise_un(math.tanh),
    "aether.exp": _ewise_un(math.exp),
    "aether.sqrt": _ewise_un(math.sqrt),
    "aether.neg": _ewise_un(lambda v: -v),
    "aether.cast": _exec_cast,
    "aether.reduce_mean": lambda i, op, a, e, s: [_ref_reduce(a[0], int(op.attrs["axis"]), bool(op.attrs.get("keepdims", True)), True)],
    "aether.reduce_sum": lambda i, op, a, e, s: [_ref_reduce(a[0], int(op.attrs["axis"]), bool(op.attrs.get("keepdims", True)), False)],
    "aether.matmul": lambda i, op, a, e, s: [ref_matmul(a[0], a[1])],
    "aether.grouped_matmul": _exec_grouped_matmul,
    "aether.quant.dequantize": _exec_dequantize,
    "aether.rms_norm": lambda i, op, a, e, s: [ref_rms_norm(a[0], a[1], float(op.attrs["eps"]))],
    "aether.layer_norm": lambda i, op, a, e, s: [_ref_layer_norm(a[0], a[1], a[2] if op.attrs.get("has_bias", False) else None, float(op.attrs["eps"]))],
    "aether.softmax": lambda i, op, a, e, s: [ref_softmax(a[0], int(op.attrs["axis"]))],
    "aether.embedding": lambda i, op, a, e, s: [ref_embedding(a[0], a[1])],
    "aether.broadcast_to": _exec_shape_op("broadcast"),
    "aether.reshape": _exec_shape_op("reshape"),
    "aether.transpose": lambda i, op, a, e, s: [a[0].transpose(op.attrs["perm"])],
    "aether.concat": lambda i, op, a, e, s: [_ref_concat(a, int(op.attrs["axis"]))],
    "aether.slice": lambda i, op, a, e, s: [_ref_slice(a[0], int(op.attrs["axis"]), int(op.attrs["start"]), int(op.attrs["end"]))],
    "aether.transfer": lambda i, op, a, e, s: [RefTensor(list(a[0].data), a[0].shape)],
    "aether.collective.all_reduce": _exec_all_reduce,
    "aether.collective.all_gather": lambda i, op, a, e, s: [
        RefTensor(list(g.data), g.shape) for g in [_ref_concat(a, int(op.attrs["axis"]))] for _ in a
    ],
    "aether.collective.all_to_all": _exec_all_to_all,
    "aether.assume": _exec_assume,
    "aether.cond": _exec_cond,
    "aether.while": _exec_while,
    "aether.call": _exec_call,
    "aether.paged_kv_write": _exec_paged_kv_write,
    "aether.paged_attention": _exec_paged_attention,
    "aether.custom": _exec_custom,
}
