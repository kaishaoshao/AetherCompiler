"""High-level Graph op builders emitting aether_r / aether IR (LLM + MoE + Audio + Vision + Quant)."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from aether.dtype import DType
from aether.graph.dim import AlgebraicDim, Dim, DimLike, StaticDim, broadcast_shapes
from aether.graph.graph import BufferValue, Graph, TensorValue, Value
from aether.graph.ir import TypeLike
from aether.graph.types import ChainType, TensorType, Weight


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


def grouped_matmul(
    lhs: TensorValue,
    rhs: TensorValue,
    expert_offsets: TensorValue,
) -> TensorValue:
    """3D 融合专家 MoE 分组矩阵乘：`lhs[M, K] x rhs[E, K, N]`（按 CSR `expert_offsets[E+1]` 切分）。

    直接契合 Qwen4 / DeepSeek-V4 / Kimi-K3.1 将 E 个专家打包为单个 3D Tensor 的工业格式：
      - `expert_offsets` 长度为 `E + 1`，单调非减，满足 `offsets[0] == 0, offsets[E] == M`；
      - 第 `e` 个专家处理 `lhs[offsets[e] : offsets[e+1], :] @ rhs[e, :, :]`。
    """
    if lhs.type.rank != 2:
        raise ValueError(f"grouped_matmul requires rank-2 lhs [M, K], got {lhs.type.shape}")
    if rhs.type.rank != 3:
        raise ValueError(f"grouped_matmul requires rank-3 rhs [E, K, N], got {rhs.type.shape}")
    if expert_offsets.type.rank != 1:
        raise ValueError(
            f"grouped_matmul requires rank-1 expert_offsets [E+1], got {expert_offsets.type.shape}"
        )
    if expert_offsets.type.dtype not in (DType.i32, DType.i64):
        raise ValueError(
            f"grouped_matmul expert_offsets must be i32 or i64, got {expert_offsets.type.dtype}"
        )
    if lhs.type.dtype != rhs.type.dtype:
        raise ValueError(
            f"grouped_matmul requires matching lhs/rhs dtypes, got {lhs.type.dtype} vs {rhs.type.dtype}"
        )
    if lhs.type.shape[1] != rhs.type.shape[1]:
        raise ValueError(
            f"grouped_matmul K dim mismatch: {lhs.type.shape[1]} vs {rhs.type.shape[1]}"
        )
    if isinstance(rhs.type.shape[0], StaticDim) and isinstance(
        expert_offsets.type.shape[0], StaticDim
    ):
        if expert_offsets.type.shape[0].value != rhs.type.shape[0].value + 1:
            raise ValueError(
                f"grouped_matmul expert_offsets length must equal E+1 ({rhs.type.shape[0].value + 1}), "
                f"got {expert_offsets.type.shape[0].value}"
            )
    out_ty = TensorType(lhs.type.dtype, (lhs.type.shape[0], rhs.type.shape[2]), device=lhs.type.device)
    return Graph.current().emit_op(
        "aether.grouped_matmul", [lhs, rhs, expert_offsets], [out_ty]
    )[0]  # type: ignore[return-value]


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


def paged_kv_write(
    key: TensorValue,
    value: TensorValue,
    k_cache: BufferValue,
    v_cache: BufferValue,
    slot_mapping: TensorValue,
) -> None:
    """将 Ragged 连续批处理 K/V (`[num_tokens, n_kv, head_dim]`) 按 `slot_mapping` 散射写入分页 KV Block 池。"""
    if key.type.rank != 3 or value.type.rank != 3:
        raise ValueError("paged_kv_write requires rank-3 key/value [num_tokens, n_kv, head_dim]")
    if k_cache.type.rank != 4 or v_cache.type.rank != 4:
        raise ValueError("paged_kv_write requires rank-4 k_cache/v_cache [num_blocks, block_size, n_kv, head_dim]")
    if slot_mapping.type.rank != 1 or slot_mapping.type.dtype not in (DType.i32, DType.i64):
        raise ValueError("paged_kv_write requires rank-1 i32/i64 slot_mapping [num_tokens]")
    Graph.current().emit_op(
        "aether.paged_kv_write",
        [key, value, k_cache, v_cache, slot_mapping],
        [],
        has_side_effect=True,
    )


def paged_attention(
    query: TensorValue,
    k_cache: BufferValue,
    v_cache: BufferValue,
    block_tables: TensorValue,
    context_lens: TensorValue,
    cu_seqlens_q: TensorValue,
    *,
    scale: float | None = None,
    causal: bool = True,
) -> TensorValue:
    """连续批处理（混合 Prefill + Decode）统一分页注意力契约。

    Operands:
      - `query`       : `[num_tokens, n_heads, head_dim]`
      - `k_cache/v_cache`: `[num_blocks, block_size, n_kv, head_dim]` (`BufferValue`)
      - `block_tables`: `[num_seqs, max_blocks_per_seq]` (`i32`/`i64`)
      - `context_lens`: `[num_seqs]` (`i32`/`i64`)
      - `cu_seqlens_q`: `[num_seqs + 1]` (`i32`/`i64` CSR 前缀和)
    """
    if query.type.rank != 3:
        raise ValueError("paged_attention requires rank-3 query [num_tokens, n_heads, head_dim]")
    if k_cache.type.rank != 4 or v_cache.type.rank != 4:
        raise ValueError("paged_attention requires rank-4 k_cache/v_cache")
    if scale is None:
        hd = query.type.shape[2]
        if not isinstance(hd, StaticDim):
            raise ValueError("paged_attention requires explicit scale when head_dim is symbolic")
        scale = float(hd.value) ** -0.5
    return Graph.current().emit_op(
        "aether.paged_attention",
        [query, k_cache, v_cache, block_tables, context_lens, cu_seqlens_q],
        [query.type],
        attrs={"scale": float(scale), "causal": bool(causal)},
        has_side_effect=True,
    )[0]  # type: ignore[return-value]


def assume(symbol: str | Dim, predicate: str, rhs: int) -> None:
    """声明 L0 符号维度约束（支持 ge / le / gt / lt / eq / divisible_by）。"""
    sym_name = str(symbol)
    if predicate not in ("ge", "le", "gt", "lt", "eq", "divisible_by"):
        raise ValueError(f"Unsupported aether.assume predicate: {predicate}")
    if predicate == "divisible_by" and int(rhs) <= 0:
        raise ValueError(f"divisible_by requires positive divisor, got {rhs}")
    Graph.current().emit_assume(sym_name, predicate, int(rhs))


def assume_ge(symbol: str | Dim, min_val: int) -> None:
    assume(symbol, "ge", min_val)


def assume_le(symbol: str | Dim, max_val: int) -> None:
    assume(symbol, "le", max_val)


def assume_divisible(symbol: str | Dim, divisor: int) -> None:
    assume(symbol, "divisible_by", divisor)


def cond(pred: TensorValue, then_fn: Any, else_fn: Any) -> list[Value]:
    """结构化条件分支 `aether.cond`（支持任意嵌套算子与 !aether.chain 副作用串联）。"""
    if pred.type.dtype != DType.bool:
        raise TypeError(f"aether.cond predicate must have DType.bool, got {pred.type.dtype}")
    return Graph.current().emit_cond(pred, then_fn, else_fn)


def while_loop(inits: Sequence[Value], cond_fn: Any, body_fn: Any) -> list[Value]:
    """结构化循环 `aether.while`（跨迭代携带 Tensor / Buffer / !aether.chain 状态）。"""
    return Graph.current().emit_while(inits, cond_fn, body_fn)


def call(
    callee: str,
    operands: Sequence[Value],
    out_types: Sequence[TensorType] | None = None,
) -> list[TensorValue]:
    """调用同模块中通过 `with g.subgraph(callee, ...)` 定义的模块化子图（自动串联 !aether.chain）。"""
    g = Graph.current()
    if out_types is None:
        if callee not in g._subgraphs:
            raise KeyError(f"Subgraph '@{callee}' not defined in current Graph")
        sub_ir = g._subgraphs[callee]
        # 剔除子图尾部隐式 !aether.chain 输出，由 emit_op(has_side_effect=True) 自动接管
        inferred = [t for t in sub_ir.output_types if not isinstance(t, ChainType)]
        res_types: Sequence[TypeLike] = inferred
    else:
        res_types = list(out_types)
    res = g.emit_op(
        "aether.call",
        operands,
        res_types,
        attrs={"callee": callee},
        has_side_effect=True,
    )
    return [v for v in res]  # type: ignore[return-value]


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


def sigmoid(x: TensorValue) -> TensorValue:
    return Graph.current().emit_op("aether.sigmoid", [x], [x.type])[0]  # type: ignore[return-value]


def tanh(x: TensorValue) -> TensorValue:
    return Graph.current().emit_op("aether.tanh", [x], [x.type])[0]  # type: ignore[return-value]


def exp(x: TensorValue) -> TensorValue:
    return Graph.current().emit_op("aether.exp", [x], [x.type])[0]  # type: ignore[return-value]


def sqrt(x: TensorValue) -> TensorValue:
    return Graph.current().emit_op("aether.sqrt", [x], [x.type])[0]  # type: ignore[return-value]


def neg(x: TensorValue) -> TensorValue:
    return Graph.current().emit_op("aether.neg", [x], [x.type])[0]  # type: ignore[return-value]


def _reduce_shape(x: TensorValue, axis: int, keepdims: bool) -> tuple[int, TensorType]:
    rank = x.type.rank
    norm_axis = axis + rank if axis < 0 else axis
    if norm_axis < 0 or norm_axis >= rank:
        raise ValueError(f"reduce axis {axis} out of range for rank {rank}")
    out_dims: list[Dim] = []
    for i, d in enumerate(x.type.shape):
        if i == norm_axis:
            if keepdims:
                out_dims.append(StaticDim(1))
        else:
            out_dims.append(d)
    return norm_axis, TensorType(x.type.dtype, tuple(out_dims), device=x.type.device)


def reduce_mean(x: TensorValue, axis: int = -1, keepdims: bool = True) -> TensorValue:
    norm_axis, out_ty = _reduce_shape(x, axis, keepdims)
    return Graph.current().emit_op(
        "aether.reduce_mean", [x], [out_ty], attrs={"axis": norm_axis, "keepdims": bool(keepdims)}
    )[0]  # type: ignore[return-value]


def reduce_sum(x: TensorValue, axis: int = -1, keepdims: bool = True) -> TensorValue:
    norm_axis, out_ty = _reduce_shape(x, axis, keepdims)
    return Graph.current().emit_op(
        "aether.reduce_sum", [x], [out_ty], attrs={"axis": norm_axis, "keepdims": bool(keepdims)}
    )[0]  # type: ignore[return-value]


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


def all_to_all(
    inputs: Sequence[TensorValue], split_axis: int = 0, concat_axis: int = 0
) -> list[TensorValue]:
    """硬件无关多卡集合通信 AllToAll（Expert Parallel MoE Token Dispatch / Combine）。"""
    n_lanes = len(inputs)
    if n_lanes < 2:
        raise ValueError("all_to_all requires >= 2 device lanes")
    rank = inputs[0].type.rank
    norm_split = split_axis + rank if split_axis < 0 else split_axis
    norm_concat = concat_axis + rank if concat_axis < 0 else concat_axis
    out_types = []
    for v in inputs:
        shp = list(v.type.shape)
        if norm_split != norm_concat:
            shp[norm_split] = AlgebraicDim.canonical("floordiv", shp[norm_split], StaticDim(n_lanes))
            shp[norm_concat] = AlgebraicDim.canonical("mul", shp[norm_concat], StaticDim(n_lanes))
        out_types.append(TensorType(v.type.dtype, tuple(shp), device=v.type.device))
    res = Graph.current().emit_op(
        "aether.collective.all_to_all",
        list(inputs),
        out_types,
        attrs={"split_axis": norm_split, "concat_axis": norm_concat},
    )
    return [v for v in res]  # type: ignore[return-value]


def cast(x: TensorValue, dtype: DType) -> TensorValue:
    out_ty = TensorType(dtype, x.type.shape, device=x.type.device)
    return Graph.current().emit_op("aether.cast", [x], [out_ty])[0]  # type: ignore[return-value]
