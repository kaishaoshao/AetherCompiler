"""High-performance PyTorch Execution Backend for Layer 1 `aether` IR (LLM + MoE + Audio/CV)."""

from __future__ import annotations

from typing import Any, Callable, Mapping

from aether.graph.dim import StaticDim, SymbolicDim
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
            for dim_expr, actual_dim in zip(ty.shape, arr.shape):
                if isinstance(dim_expr, StaticDim):
                    if dim_expr.value != actual_dim:
                        raise ValueError(
                            f"Static dim mismatch: expected {dim_expr.value}, got {actual_dim}"
                        )
                elif isinstance(dim_expr, SymbolicDim):
                    if dim_expr.name in bindings and bindings[dim_expr.name] != actual_dim:
                        raise ValueError(
                            f"Conflicting binding for symbol '{dim_expr.name}': "
                            f"{bindings[dim_expr.name]} vs {actual_dim}"
                        )
                    bindings[dim_expr.name] = int(actual_dim)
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
        import torch
        import torch.nn.functional as F

        args = [env[a] for a in op.operands]

        if op.name == "aether.constant.external":
            wname = op.attrs["weight_name"]
            if wname not in self.weights:
                raise KeyError(f"External weight '{wname}' not found")
            w = self.weights[wname]
            return [w if str(w.device) == self.device else w.to(self.device)]

        if op.name == "aether.add":
            assert args[0].shape == args[1].shape, (
                f"Strict aether.add shape mismatch: {tuple(args[0].shape)} vs {tuple(args[1].shape)}"
            )
            return [args[0] + args[1]]

        if op.name == "aether.mul":
            assert args[0].shape == args[1].shape, (
                f"Strict aether.mul shape mismatch: {tuple(args[0].shape)} vs {tuple(args[1].shape)}"
            )
            return [args[0] * args[1]]

        if op.name == "aether.scale":
            return [args[0] * float(op.attrs["factor"])]

        if op.name == "aether.silu":
            return [F.silu(args[0])]

        if op.name == "aether.relu":
            return [F.relu(args[0])]

        if op.name == "aether.gelu":
            return [F.gelu(args[0], approximate=str(op.attrs.get("approximate", "none")))]

        if op.name == "aether.matmul":
            assert args[0].ndim == args[1].ndim and args[0].shape[:-2] == args[1].shape[:-2], (
                f"Strict aether.matmul batch mismatch: {tuple(args[0].shape)} vs {tuple(args[1].shape)}"
            )
            return [torch.matmul(args[0], args[1])]

        if op.name == "aether.rms_norm":
            x, w = args[0], args[1]
            eps = float(op.attrs["eps"])
            xf = x.float()
            var = xf.pow(2).mean(dim=-1, keepdim=True)
            out = (xf * torch.rsqrt(var + eps)).to(x.dtype) * w
            return [out]

        if op.name == "aether.layer_norm":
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

        if op.name == "aether.conv1d":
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

        if op.name == "aether.conv2d":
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

        if op.name == "aether.softmax":
            return [F.softmax(args[0].float(), dim=int(op.attrs["axis"])).to(args[0].dtype)]

        if op.name == "aether.embedding":
            return [F.embedding(args[0], args[1])]

        if op.name == "aether.broadcast_to":
            res_ty = op.result_types[0]
            assert isinstance(res_ty, TensorType)
            target_shape = tuple(d.evaluate(sym_bindings) for d in res_ty.shape)
            return [args[0].expand(target_shape)]

        if op.name == "aether.reshape":
            res_ty = op.result_types[0]
            assert isinstance(res_ty, TensorType)
            target_shape = tuple(d.evaluate(sym_bindings) for d in res_ty.shape)
            return [args[0].reshape(target_shape)]

        if op.name == "aether.transpose":
            return [args[0].permute(*op.attrs["perm"]).contiguous()]

        if op.name == "aether.custom":
            sym = op.attrs["symbol"]
            if sym not in _TORCH_CUSTOM_HANDLERS:
                raise KeyError(f"No PyTorch custom handler registered for '{sym}'")
            return _TORCH_CUSTOM_HANDLERS[sym](*args, **op.attrs.get("parameters", {}))

        raise NotImplementedError(f"Unsupported op in AetherTorchInterpreter: {op.name}")
