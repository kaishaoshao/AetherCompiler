"""High-performance PyTorch Execution Backend for Layer 1 `aether` IR (LLM + MoE + Audio/Vision + Quant)."""

from __future__ import annotations

from typing import Any, Callable, Mapping

from aether.graph.dim import AlgebraicDim, Dim, StaticDim, SymbolicDim
from aether.graph.ir import GraphModuleIR, OpRecord
from aether.graph.types import BufferType, ChainType, TensorType

_TORCH_CUSTOM_HANDLERS: dict[str, Callable[..., list[Any]]] = {}


def register_torch_custom_ref(symbol: str):
    """注册基于 PyTorch 的 aether.custom 参考内核。"""

    def decorator(fn: Callable[..., list[Any]]) -> Callable[..., list[Any]]:
        _TORCH_CUSTOM_HANDLERS[symbol] = fn
        return fn

    return decorator


def torch_compare(actual: Any, golden: Any) -> tuple[float, float]:
    """在 float64 规约精度下计算 Cosine Similarity 与 Max Abs Diff（避免大词表 fp32 舍入误差）。"""
    import torch
    import torch.nn.functional as F

    a = actual.detach().double().reshape(-1)
    g = golden.detach().double().reshape(-1)
    cos = F.cosine_similarity(a, g, dim=0).item()
    diff = (a - g).abs().max().item()
    return float(cos), float(diff)


def dequantize_reference(
    qweight: Any,
    scales: Any,
    zeros: Any | None,
    *,
    scheme: str,
    bits: int,
    group_shape: list[int],
    out_dtype: Any = None,
) -> Any:
    """硬件无关低比特量化契约 `aether.quant.dequantize` 的精确 PyTorch 参考实现。

    支持：
      - `fp8_block`      : Qwen3-FP8 / DeepSeek-V3 官方 2D 块量化 FP8 E4M3FN (`weight * repeat_2d(scale_inv)`)
      - `fp8_ue8m0`      : DeepSeek-V4 / V4.1 官方 2D 块量化 FP8 E4M3FN + OCP UE8M0 (`F8_E8M0` / `u8` 2^(e-127))
      - `mxfp4`          : OCP Microscaling MXFP4 (`fp4_e2m1fn` 打包于 `u8` + `fp8_e8m0fnu` 按 group_k=32 缩放)
      - `awq_int4`       : AutoAWQ / Qwen2.5-AWQ 官方 GEMM INT4 打包格式 (`[0, 2, 4, 6, 1, 3, 5, 7]` 交织解包)
      - `symmetric_int8` : W8 对称按通道/分组量化 (`qweight.float() * scales`)
      - `affine_int4`    : 通用非对称分组 INT4 量化 (`(qweight - zeros) * scales`)
    """
    import torch

    target_dt = out_dtype or torch.float32

    def _decode_ue8m0_scales(sc_tensor: torch.Tensor) -> torch.Tensor:
        if sc_tensor.dtype == torch.uint8:
            return torch.pow(2.0, sc_tensor.float() - 127.0)
        # PyTorch 2.14+ 原生 torch.float8_e8m0fnu 调用 .float() 即精确解码为 2^(e - 127)
        return sc_tensor.float()

    if scheme in ("fp8_block", "fp8_ue8m0"):
        # qweight: [out, in] float8_e4m3fn; scales: [ceil(out/bh), ceil(in/bw)]
        bh, bw = int(group_shape[0]), int(group_shape[1])
        out_f, in_f = qweight.shape
        sc_f32 = _decode_ue8m0_scales(scales) if scheme == "fp8_ue8m0" else scales.float()
        sc = sc_f32.repeat_interleave(bh, dim=0).repeat_interleave(bw, dim=1)
        sc = sc[:out_f, :in_f]
        return (qweight.float() * sc).to(target_dt)

    if scheme == "mxfp4":
        # OCP MXFP4 E2M1FN 4-bit 浮点查找表：低 4 位为偶元素，高 4 位为奇元素
        lut = torch.tensor(
            [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
            device=qweight.device,
            dtype=torch.float32,
        )
        if qweight.dtype == torch.uint8:
            lo = (qweight & 0x0F).long()
            hi = ((qweight >> 4) & 0x0F).long()
            nibbles = torch.stack([lo, hi], dim=-1).reshape(*qweight.shape[:-1], qweight.shape[-1] * 2)
            vals = lut[nibbles]
        elif qweight.dtype in (torch.int8, torch.int16, torch.int32, torch.int64):
            vals = lut[(qweight.long() & 0x0F)]
        else:
            vals = qweight.float()

        sc_f32 = _decode_ue8m0_scales(scales)
        group_k = int(group_shape[-1]) if group_shape else 32
        sc_full = sc_f32.repeat_interleave(group_k, dim=-1)[..., : vals.shape[-1]]
        if len(group_shape) >= 2 and int(group_shape[-2]) > 1:
            sc_full = sc_full.repeat_interleave(int(group_shape[-2]), dim=-2)[..., : vals.shape[-2], :]
        return (vals * sc_full).to(target_dt)

    if scheme == "awq_int4":
        # AutoAWQ GEMM pack order: 8 个 4-bit 打包进 1 个 int32，位序为 [0, 2, 4, 6, 1, 3, 5, 7]
        # qweight: [in_f, out_f // 8] int32, qzeros: [in_f // g, out_f // 8] int32, scales: [in_f // g, out_f]
        assert zeros is not None, "awq_int4 requires qzeros"
        g = int(group_shape[0])
        shifts = torch.tensor([0, 16, 4, 20, 8, 24, 12, 28], device=qweight.device, dtype=torch.int32)
        qw_unpacked = ((qweight.unsqueeze(-1) >> shifts) & 0xF).reshape(qweight.shape[0], -1)
        qz_unpacked = ((zeros.unsqueeze(-1) >> shifts) & 0xF).reshape(zeros.shape[0], -1)
        qz_full = qz_unpacked.repeat_interleave(g, dim=0)[: qweight.shape[0]]
        sc_full = scales.float().repeat_interleave(g, dim=0)[: qweight.shape[0]]
        return ((qw_unpacked.float() - qz_full.float()) * sc_full).to(target_dt)

    if scheme == "symmetric_int8":
        sc = scales.float()
        if sc.ndim == 1:
            sc = sc.unsqueeze(-1)
        elif sc.shape != qweight.shape:
            g = int(group_shape[0])
            sc = sc.repeat_interleave(g, dim=-1)[..., : qweight.shape[-1]]
        return (qweight.float() * sc).to(target_dt)

    if scheme == "affine_int4":
        g = int(group_shape[0])
        sc = scales.float().repeat_interleave(g, dim=-1)[..., : qweight.shape[-1]]
        zf = zeros.float().repeat_interleave(g, dim=-1)[..., : qweight.shape[-1]] if zeros is not None else 0.0
        return ((qweight.float() - zf) * sc).to(target_dt)

    raise NotImplementedError(f"Unsupported quantization scheme: {scheme}")


class AetherTorchInterpreter:
    """直接拓扑解释执行 Layer 1 `aether` IR 的 PyTorch 高性能参考后端。"""

    def __init__(
        self,
        graph_ir: GraphModuleIR,
        weights: Mapping[str, Any],
        device: str = "cpu",
        trace_hook: Callable[[OpRecord, Any], None] | None = None,
    ):
        if not graph_ir.is_legalized:
            raise ValueError("AetherTorchInterpreter only executes legalized Layer 1 aether IR")
        graph_ir.verify_contract()
        self.graph_ir = graph_ir
        self.weights = weights
        self.device = device
        self.trace_hook = trace_hook

    def _bind_symbols(self, runtime_inputs: tuple[Any, ...]) -> dict[str, int]:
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
        for (_, ty), arr in zip(non_chain_args, runtime_inputs):
            assert isinstance(ty, (TensorType, BufferType))
            if arr.ndim != ty.rank:
                raise ValueError(f"Rank mismatch: expected {ty.rank}, got {arr.ndim}")
            def _bind_dim(d: Dim, val: int) -> None:
                if isinstance(d, StaticDim):
                    if d.value != val:
                        raise ValueError(f"Static dim mismatch: expected {d.value}, got {val}")
                elif isinstance(d, SymbolicDim):
                    if d.name in bindings and bindings[d.name] != val:
                        raise ValueError(
                            f"Conflicting binding for symbol '{d.name}': {bindings[d.name]} vs {val}"
                        )
                    bindings[d.name] = int(val)
                elif isinstance(d, AlgebraicDim):
                    if d.op == "mul" and isinstance(d.rhs, StaticDim) and d.rhs.value != 0:
                        if val % d.rhs.value != 0:
                            raise ValueError(f"Runtime dim {val} not divisible by {d.rhs.value} for {d}")
                        _bind_dim(d.lhs, val // d.rhs.value)
                    elif d.op == "add" and isinstance(d.rhs, StaticDim):
                        _bind_dim(d.lhs, val - d.rhs.value)
                    elif d.op == "sub" and isinstance(d.rhs, StaticDim):
                        _bind_dim(d.lhs, val + d.rhs.value)

            for dim_expr, actual_dim in zip(ty.shape, arr.shape):
                _bind_dim(dim_expr, int(actual_dim))
        return bindings

    def execute(self, *inputs: Any) -> list[Any]:
        import torch

        sym_bindings = self._bind_symbols(inputs)
        env: dict[str, Any] = {}

        in_iter = iter(inputs)
        for name, ty in zip(self.graph_ir.arg_names, self.graph_ir.arg_types):
            env[name] = "<chain_0>" if isinstance(ty, ChainType) else next(in_iter)

        with torch.no_grad():
            for op in self.graph_ir.ops:
                outs = self._dispatch(op, env, sym_bindings)
                for res_name, out_val in zip(op.results, outs):
                    env[res_name] = out_val
                    if self.trace_hook is not None and isinstance(out_val, torch.Tensor):
                        self.trace_hook(op, out_val)

        return [
            env[name]
            for name, ty in zip(self.graph_ir.output_names, self.graph_ir.output_types)
            if not isinstance(ty, ChainType)
        ]

    def _dispatch(
        self, op: OpRecord, env: dict[str, Any], sym_bindings: dict[str, int]
    ) -> list[Any]:
        handler = getattr(self, _TORCH_OP_METHODS.get(op.name, ""), None)
        if handler is None:
            raise NotImplementedError(f"Unsupported op in AetherTorchInterpreter: {op.name}")
        return handler(op, [env[a] for a in op.operands], env, sym_bindings)

    def _op_constant_external(self, op: OpRecord, args: list[Any], env: dict[str, Any], sym_bindings: dict[str, int]) -> list[Any]:
        import torch
        import torch.nn.functional as F  # noqa: F401

        wname = op.attrs["weight_name"]
        if wname not in self.weights:
            raise KeyError(f"External weight '{wname}' not found")
        w = self.weights[wname]
        return [w if str(w.device) == self.device else w.to(self.device)]

    def _op_add(self, op: OpRecord, args: list[Any], env: dict[str, Any], sym_bindings: dict[str, int]) -> list[Any]:
        import torch
        import torch.nn.functional as F  # noqa: F401

        assert args[0].shape == args[1].shape, (
            f"Strict aether.add shape mismatch: {tuple(args[0].shape)} vs {tuple(args[1].shape)}"
        )
        return [args[0] + args[1]]

    def _op_sub(self, op: OpRecord, args: list[Any], env: dict[str, Any], sym_bindings: dict[str, int]) -> list[Any]:
        import torch
        import torch.nn.functional as F  # noqa: F401

        assert args[0].shape == args[1].shape
        return [args[0] - args[1]]

    def _op_mul(self, op: OpRecord, args: list[Any], env: dict[str, Any], sym_bindings: dict[str, int]) -> list[Any]:
        import torch
        import torch.nn.functional as F  # noqa: F401

        assert args[0].shape == args[1].shape, (
            f"Strict aether.mul shape mismatch: {tuple(args[0].shape)} vs {tuple(args[1].shape)}"
        )
        return [args[0] * args[1]]

    def _op_div(self, op: OpRecord, args: list[Any], env: dict[str, Any], sym_bindings: dict[str, int]) -> list[Any]:
        import torch
        import torch.nn.functional as F  # noqa: F401

        assert args[0].shape == args[1].shape
        return [args[0] / args[1]]

    def _op_scale(self, op: OpRecord, args: list[Any], env: dict[str, Any], sym_bindings: dict[str, int]) -> list[Any]:
        import torch
        import torch.nn.functional as F  # noqa: F401

        return [args[0] * float(op.attrs["factor"])]

    def _op_silu(self, op: OpRecord, args: list[Any], env: dict[str, Any], sym_bindings: dict[str, int]) -> list[Any]:
        import torch
        import torch.nn.functional as F  # noqa: F401

        return [F.silu(args[0])]

    def _op_relu(self, op: OpRecord, args: list[Any], env: dict[str, Any], sym_bindings: dict[str, int]) -> list[Any]:
        import torch
        import torch.nn.functional as F  # noqa: F401

        return [F.relu(args[0])]

    def _op_gelu(self, op: OpRecord, args: list[Any], env: dict[str, Any], sym_bindings: dict[str, int]) -> list[Any]:
        import torch
        import torch.nn.functional as F  # noqa: F401

        return [F.gelu(args[0], approximate=str(op.attrs.get("approximate", "none")))]

    def _op_sigmoid(self, op: OpRecord, args: list[Any], env: dict[str, Any], sym_bindings: dict[str, int]) -> list[Any]:
        import torch
        import torch.nn.functional as F  # noqa: F401

        return [torch.sigmoid(args[0])]

    def _op_tanh(self, op: OpRecord, args: list[Any], env: dict[str, Any], sym_bindings: dict[str, int]) -> list[Any]:
        import torch
        import torch.nn.functional as F  # noqa: F401

        return [torch.tanh(args[0])]

    def _op_exp(self, op: OpRecord, args: list[Any], env: dict[str, Any], sym_bindings: dict[str, int]) -> list[Any]:
        import torch
        import torch.nn.functional as F  # noqa: F401

        return [torch.exp(args[0])]

    def _op_sqrt(self, op: OpRecord, args: list[Any], env: dict[str, Any], sym_bindings: dict[str, int]) -> list[Any]:
        import torch
        import torch.nn.functional as F  # noqa: F401

        return [torch.sqrt(args[0])]

    def _op_neg(self, op: OpRecord, args: list[Any], env: dict[str, Any], sym_bindings: dict[str, int]) -> list[Any]:
        import torch
        import torch.nn.functional as F  # noqa: F401

        return [-args[0]]

    def _op_reduce_mean(self, op: OpRecord, args: list[Any], env: dict[str, Any], sym_bindings: dict[str, int]) -> list[Any]:
        import torch
        import torch.nn.functional as F  # noqa: F401

        return [args[0].mean(dim=int(op.attrs["axis"]), keepdim=bool(op.attrs.get("keepdims", True)))]

    def _op_reduce_sum(self, op: OpRecord, args: list[Any], env: dict[str, Any], sym_bindings: dict[str, int]) -> list[Any]:
        import torch
        import torch.nn.functional as F  # noqa: F401

        return [args[0].sum(dim=int(op.attrs["axis"]), keepdim=bool(op.attrs.get("keepdims", True)))]

    def _op_cast(self, op: OpRecord, args: list[Any], env: dict[str, Any], sym_bindings: dict[str, int]) -> list[Any]:
        import torch
        import torch.nn.functional as F  # noqa: F401

        res_ty = op.result_types[0]
        assert isinstance(res_ty, TensorType)
        cast_map = {
            "f32": torch.float32,
            "f16": torch.float16,
            "bf16": torch.bfloat16,
            "i64": torch.int64,
            "i32": torch.int32,
            "i8": torch.int8,
            "u8": torch.uint8,
            "bool": torch.bool,
        }
        return [args[0].to(cast_map[res_ty.dtype.value])]

    def _op_matmul(self, op: OpRecord, args: list[Any], env: dict[str, Any], sym_bindings: dict[str, int]) -> list[Any]:
        import torch
        import torch.nn.functional as F  # noqa: F401

        assert args[0].ndim == args[1].ndim and args[0].shape[:-2] == args[1].shape[:-2], (
            f"Strict aether.matmul batch mismatch: {tuple(args[0].shape)} vs {tuple(args[1].shape)}"
        )
        return [torch.matmul(args[0], args[1])]

    def _op_grouped_matmul(self, op: OpRecord, args: list[Any], env: dict[str, Any], sym_bindings: dict[str, int]) -> list[Any]:
        import torch
        import torch.nn.functional as F  # noqa: F401

        lhs, rhs, offsets = args[0], args[1], args[2]
        assert lhs.ndim == 2 and rhs.ndim == 3 and offsets.ndim == 1
        m_tot, k_dim = lhs.shape
        n_exp, k_rhs, n_dim = rhs.shape
        assert k_dim == k_rhs and offsets.shape[0] == n_exp + 1
        offs = [int(v) for v in offsets.detach().cpu().tolist()]
        assert offs[0] == 0 and offs[-1] == m_tot, (
            f"Invalid expert_offsets bounds: first={offs[0]}, last={offs[-1]}, M={m_tot}"
        )
        out = torch.empty((m_tot, n_dim), dtype=lhs.dtype, device=lhs.device)
        for e in range(n_exp):
            s, t = offs[e], offs[e + 1]
            assert t >= s, f"expert_offsets must be non-decreasing at expert {e}: {s} -> {t}"
            if t > s:
                out[s:t] = torch.matmul(lhs[s:t], rhs[e])
        return [out]

    def _op_rms_norm(self, op: OpRecord, args: list[Any], env: dict[str, Any], sym_bindings: dict[str, int]) -> list[Any]:
        import torch
        import torch.nn.functional as F  # noqa: F401

        x, w = args[0], args[1]
        eps = float(op.attrs["eps"])
        xf = x.float()
        var = xf.pow(2).mean(dim=-1, keepdim=True)
        out = (xf * torch.rsqrt(var + eps)).to(x.dtype) * w
        return [out]

    def _op_layer_norm(self, op: OpRecord, args: list[Any], env: dict[str, Any], sym_bindings: dict[str, int]) -> list[Any]:
        import torch
        import torch.nn.functional as F  # noqa: F401

        x, w = args[0], args[1]
        b = args[2] if op.attrs.get("has_bias", False) else None
        eps = float(op.attrs["eps"])
        out = F.layer_norm(
            x.float(),
            (x.shape[-1],),
            weight=w.float(),
            bias=b.float() if b is not None else None,
            eps=eps,
        ).to(x.dtype)
        return [out]

    def _op_conv1d(self, op: OpRecord, args: list[Any], env: dict[str, Any], sym_bindings: dict[str, int]) -> list[Any]:
        import torch
        import torch.nn.functional as F  # noqa: F401

        x, w = args[0], args[1]
        b = args[2] if op.attrs.get("has_bias", False) else None
        out = F.conv1d(
            x,
            w,
            bias=b,
            stride=int(op.attrs["stride"]),
            padding=int(op.attrs["padding"]),
            dilation=int(op.attrs["dilation"]),
            groups=int(op.attrs["groups"]),
        )
        return [out]

    def _op_conv2d(self, op: OpRecord, args: list[Any], env: dict[str, Any], sym_bindings: dict[str, int]) -> list[Any]:
        import torch
        import torch.nn.functional as F  # noqa: F401

        x, w = args[0], args[1]
        b = args[2] if op.attrs.get("has_bias", False) else None
        out = F.conv2d(
            x,
            w,
            bias=b,
            stride=tuple(op.attrs["stride"]),
            padding=tuple(op.attrs["padding"]),
            dilation=tuple(op.attrs["dilation"]),
            groups=int(op.attrs["groups"]),
        )
        return [out]

    def _op_quant_dequantize(self, op: OpRecord, args: list[Any], env: dict[str, Any], sym_bindings: dict[str, int]) -> list[Any]:
        import torch
        import torch.nn.functional as F  # noqa: F401

        qw, sc = args[0], args[1]
        zeros = args[2] if op.attrs.get("has_zeros", False) else None
        res_ty = op.result_types[0]
        assert isinstance(res_ty, TensorType)
        dt_map = {
            "f32": torch.float32,
            "f16": torch.float16,
            "bf16": torch.bfloat16,
        }
        out = dequantize_reference(
            qw,
            sc,
            zeros,
            scheme=str(op.attrs["scheme"]),
            bits=int(op.attrs["bits"]),
            group_shape=list(op.attrs["group_shape"]),
            out_dtype=dt_map.get(res_ty.dtype.value, torch.float32),
        )
        return [out]

    def _op_softmax(self, op: OpRecord, args: list[Any], env: dict[str, Any], sym_bindings: dict[str, int]) -> list[Any]:
        import torch
        import torch.nn.functional as F  # noqa: F401

        return [F.softmax(args[0].float(), dim=int(op.attrs["axis"])).to(args[0].dtype)]

    def _op_embedding(self, op: OpRecord, args: list[Any], env: dict[str, Any], sym_bindings: dict[str, int]) -> list[Any]:
        import torch
        import torch.nn.functional as F  # noqa: F401

        return [F.embedding(args[0], args[1])]

    def _op_broadcast_to(self, op: OpRecord, args: list[Any], env: dict[str, Any], sym_bindings: dict[str, int]) -> list[Any]:
        import torch
        import torch.nn.functional as F  # noqa: F401

        res_ty = op.result_types[0]
        assert isinstance(res_ty, TensorType)
        target_shape = tuple(d.evaluate(sym_bindings) for d in res_ty.shape)
        return [args[0].expand(target_shape)]

    def _op_reshape(self, op: OpRecord, args: list[Any], env: dict[str, Any], sym_bindings: dict[str, int]) -> list[Any]:
        import torch
        import torch.nn.functional as F  # noqa: F401

        res_ty = op.result_types[0]
        assert isinstance(res_ty, TensorType)
        target_shape = tuple(d.evaluate(sym_bindings) for d in res_ty.shape)
        return [args[0].reshape(target_shape)]

    def _op_transpose(self, op: OpRecord, args: list[Any], env: dict[str, Any], sym_bindings: dict[str, int]) -> list[Any]:
        import torch
        import torch.nn.functional as F  # noqa: F401

        return [args[0].permute(*op.attrs["perm"]).contiguous()]

    def _op_concat(self, op: OpRecord, args: list[Any], env: dict[str, Any], sym_bindings: dict[str, int]) -> list[Any]:
        import torch
        import torch.nn.functional as F  # noqa: F401

        return [torch.cat(args, dim=int(op.attrs["axis"]))]

    def _op_slice(self, op: OpRecord, args: list[Any], env: dict[str, Any], sym_bindings: dict[str, int]) -> list[Any]:
        import torch
        import torch.nn.functional as F  # noqa: F401

        axis = int(op.attrs["axis"])
        start = int(op.attrs["start"])
        end = int(op.attrs["end"])
        return [args[0].narrow(axis, start, end - start)]

    def _op_collective_all_reduce(self, op: OpRecord, args: list[Any], env: dict[str, Any], sym_bindings: dict[str, int]) -> list[Any]:
        import torch
        import torch.nn.functional as F  # noqa: F401

        rop = str(op.attrs.get("reduce_op", "sum"))
        stacked = torch.stack(args, dim=0)
        if rop == "sum":
            reduced = stacked.sum(dim=0)
        elif rop == "mean":
            reduced = stacked.mean(dim=0)
        elif rop == "max":
            reduced = stacked.max(dim=0).values
        else:
            raise ValueError(f"Unsupported all_reduce op: {rop}")
        return [reduced.clone() for _ in args]

    def _op_collective_all_gather(self, op: OpRecord, args: list[Any], env: dict[str, Any], sym_bindings: dict[str, int]) -> list[Any]:
        import torch
        import torch.nn.functional as F  # noqa: F401

        gathered = torch.cat(args, dim=int(op.attrs["axis"]))
        return [gathered.clone() for _ in args]

    def _op_collective_all_to_all(self, op: OpRecord, args: list[Any], env: dict[str, Any], sym_bindings: dict[str, int]) -> list[Any]:
        import torch
        import torch.nn.functional as F  # noqa: F401

        n_lanes = len(args)
        s_ax = int(op.attrs["split_axis"])
        c_ax = int(op.attrs["concat_axis"])
        chunks_per_src = [torch.chunk(t, n_lanes, dim=s_ax) for t in args]
        return [
            torch.cat([chunks_per_src[src][dst] for src in range(n_lanes)], dim=c_ax).contiguous()
            for dst in range(n_lanes)
        ]

    def _op_assume(self, op: OpRecord, args: list[Any], env: dict[str, Any], sym_bindings: dict[str, int]) -> list[Any]:
        import torch
        import torch.nn.functional as F  # noqa: F401

        sym = str(op.attrs["symbol"])
        pred = str(op.attrs["predicate"])
        rhs = int(op.attrs["rhs"])
        if sym in sym_bindings:
            val = int(sym_bindings[sym])
            ok = (
                (pred == "ge" and val >= rhs)
                or (pred == "le" and val <= rhs)
                or (pred == "gt" and val > rhs)
                or (pred == "lt" and val < rhs)
                or (pred == "eq" and val == rhs)
                or (pred == "divisible_by" and val % rhs == 0)
            )
            if not ok:
                raise ValueError(
                    f"Runtime shape violates aether.assume: {sym}={val} failed '{pred} {rhs}'"
                )
        return []

    def _op_cond(self, op: OpRecord, args: list[Any], env: dict[str, Any], sym_bindings: dict[str, int]) -> list[Any]:
        import torch
        import torch.nn.functional as F  # noqa: F401

        pred_t = env[op.operands[0]]
        cond_bool = bool(pred_t.item())
        branch_ops = op.attrs["then_ops"] if cond_bool else op.attrs["else_ops"]
        yield_names = op.attrs["then_yields"] if cond_bool else op.attrs["else_yields"]
        local_env = dict(env)
        for bop in branch_ops:
            bouts = self._dispatch(bop, local_env, sym_bindings)
            for rn, bv in zip(bop.results, bouts):
                local_env[rn] = bv
        return [local_env[y] for y in yield_names]

    def _op_while(self, op: OpRecord, args: list[Any], env: dict[str, Any], sym_bindings: dict[str, int]) -> list[Any]:
        import torch
        import torch.nn.functional as F  # noqa: F401

        state_vals = [env[o] for o in op.operands]
        for _iter in range(100000):
            c_env = dict(env)
            for an, av in zip(op.attrs["cond_arg_names"], state_vals):
                c_env[an] = av
            for cop in op.attrs["cond_ops"]:
                couts = self._dispatch(cop, c_env, sym_bindings)
                for rn, cv in zip(cop.results, couts):
                    c_env[rn] = cv
            if not bool(c_env[op.attrs["cond_yield"]].item()):
                return state_vals
            b_env = dict(env)
            for an, av in zip(op.attrs["body_arg_names"], state_vals):
                b_env[an] = av
            for bop in op.attrs["body_ops"]:
                bouts = self._dispatch(bop, b_env, sym_bindings)
                for rn, bv in zip(bop.results, bouts):
                    b_env[rn] = bv
            state_vals = [b_env[y] for y in op.attrs["body_yields"]]
        raise RuntimeError("aether.while exceeded max safety iteration limit (100000)")

    def _op_call(self, op: OpRecord, args: list[Any], env: dict[str, Any], sym_bindings: dict[str, int]) -> list[Any]:
        import torch
        import torch.nn.functional as F  # noqa: F401

        callee = str(op.attrs["callee"])
        sub_ir = self.graph_ir.subgraphs[callee]
        # 剔除尾部隐式 !aether.chain 操作数后递归执行子图，再补回 chain 令牌
        tensor_args = [
            val for val, ty in zip(args, op.operand_types) if not isinstance(ty, ChainType)
        ]
        sub_interp = AetherTorchInterpreter(sub_ir, weights=self.weights, device=self.device)
        sub_outs = sub_interp.execute(*tensor_args)
        has_chain_out = any(isinstance(t, ChainType) for t in op.result_types)
        return list(sub_outs) + (["<chain>"] if has_chain_out else [])

    def _op_paged_kv_write(self, op: OpRecord, args: list[Any], env: dict[str, Any], sym_bindings: dict[str, int]) -> list[Any]:
        import torch
        import torch.nn.functional as F  # noqa: F401

        key, val, k_cache, v_cache, slot_mapping = args[0], args[1], args[2], args[3], args[4]
        block_size = int(k_cache.shape[1])
        slots = slot_mapping.long()
        valid = slots >= 0
        if bool(valid.any().item()):
            v_slots = slots[valid]
            blk_ids = torch.div(v_slots, block_size, rounding_mode="floor")
            blk_offs = torch.remainder(v_slots, block_size)
            k_cache[blk_ids, blk_offs] = key[valid]
            v_cache[blk_ids, blk_offs] = val[valid]
        return ["<chain>"]

    def _op_paged_attention(self, op: OpRecord, args: list[Any], env: dict[str, Any], sym_bindings: dict[str, int]) -> list[Any]:
        import torch
        import torch.nn.functional as F  # noqa: F401

        query, k_cache, v_cache, block_tables, context_lens, cu_seqlens_q = (
            args[0], args[1], args[2], args[3], args[4], args[5]
        )
        scale = float(op.attrs["scale"])
        causal = bool(op.attrs.get("causal", True))
        num_tokens, n_heads, head_dim = query.shape
        block_size = int(k_cache.shape[1])
        n_kv = int(k_cache.shape[2])
        rep = n_heads // n_kv

        out = torch.empty_like(query)
        cu_list = [int(v) for v in cu_seqlens_q.detach().cpu().tolist()]
        ctx_list = [int(v) for v in context_lens.detach().cpu().tolist()]
        for s_idx, ctx_len in enumerate(ctx_list):
            q_start, q_end = cu_list[s_idx], cu_list[s_idx + 1]
            q_len = q_end - q_start
            if q_len == 0:
                continue
            n_blks = (ctx_len + block_size - 1) // block_size
            blks = block_tables[s_idx, :n_blks].long()
            k_seq = k_cache[blks].reshape(n_blks * block_size, n_kv, head_dim)[:ctx_len]
            v_seq = v_cache[blks].reshape(n_blks * block_size, n_kv, head_dim)[:ctx_len]
            if rep > 1:
                k_seq = k_seq.repeat_interleave(rep, dim=1)
                v_seq = v_seq.repeat_interleave(rep, dim=1)
            qt = query[q_start:q_end].transpose(0, 1).float()
            kt = k_seq.transpose(0, 1).float()
            vt = v_seq.transpose(0, 1).float()
            scores = torch.matmul(qt, kt.transpose(-2, -1)) * scale
            if causal and q_len > 1:
                q_abs = torch.arange(ctx_len - q_len, ctx_len, device=query.device)[:, None]
                k_abs = torch.arange(0, ctx_len, device=query.device)[None, :]
                scores = scores.masked_fill((k_abs > q_abs)[None, :, :], float("-inf"))
            probs = F.softmax(scores, dim=-1)
            out[q_start:q_end] = torch.matmul(probs, vt).transpose(0, 1).to(query.dtype)
        return [out, "<chain>"]

    def _op_custom(self, op: OpRecord, args: list[Any], env: dict[str, Any], sym_bindings: dict[str, int]) -> list[Any]:
        import torch
        import torch.nn.functional as F  # noqa: F401

        sym = op.attrs["symbol"]
        if sym not in _TORCH_CUSTOM_HANDLERS:
            raise KeyError(f"No PyTorch custom handler registered for '{sym}'")
        return _TORCH_CUSTOM_HANDLERS[sym](*args, **op.attrs.get("parameters", {}))


_TORCH_OP_METHODS: dict[str, str] = {
    "aether.constant.external": "_op_constant_external",
    "aether.add": "_op_add",
    "aether.sub": "_op_sub",
    "aether.mul": "_op_mul",
    "aether.div": "_op_div",
    "aether.scale": "_op_scale",
    "aether.silu": "_op_silu",
    "aether.relu": "_op_relu",
    "aether.gelu": "_op_gelu",
    "aether.sigmoid": "_op_sigmoid",
    "aether.tanh": "_op_tanh",
    "aether.exp": "_op_exp",
    "aether.sqrt": "_op_sqrt",
    "aether.neg": "_op_neg",
    "aether.reduce_mean": "_op_reduce_mean",
    "aether.reduce_sum": "_op_reduce_sum",
    "aether.cast": "_op_cast",
    "aether.matmul": "_op_matmul",
    "aether.grouped_matmul": "_op_grouped_matmul",
    "aether.rms_norm": "_op_rms_norm",
    "aether.layer_norm": "_op_layer_norm",
    "aether.conv1d": "_op_conv1d",
    "aether.conv2d": "_op_conv2d",
    "aether.quant.dequantize": "_op_quant_dequantize",
    "aether.softmax": "_op_softmax",
    "aether.embedding": "_op_embedding",
    "aether.broadcast_to": "_op_broadcast_to",
    "aether.reshape": "_op_reshape",
    "aether.transpose": "_op_transpose",
    "aether.concat": "_op_concat",
    "aether.slice": "_op_slice",
    "aether.collective.all_reduce": "_op_collective_all_reduce",
    "aether.collective.all_gather": "_op_collective_all_gather",
    "aether.collective.all_to_all": "_op_collective_all_to_all",
    "aether.assume": "_op_assume",
    "aether.cond": "_op_cond",
    "aether.while": "_op_while",
    "aether.call": "_op_call",
    "aether.paged_kv_write": "_op_paged_kv_write",
    "aether.paged_attention": "_op_paged_attention",
    "aether.custom": "_op_custom",
}
