"""Layer 6 MO Graph Interpreter & PrecisionDebugger (strictly consumes Layer 1 aether IR)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from aether.graph.dim import StaticDim, SymbolicDim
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
        for (_, ty), arr in zip(non_chain_args, runtime_inputs):
            assert isinstance(ty, (TensorType, BufferType))
            if len(arr.shape) != ty.rank:
                raise ValueError(f"Rank mismatch: expected {ty.rank}, got {len(arr.shape)}")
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
                    bindings[dim_expr.name] = actual_dim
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
        args = [env[a] for a in op.operands]

        if op.name == "aether.constant.external":
            wname = op.attrs["weight_name"]
            if wname not in self.weights:
                raise KeyError(f"External weight '{wname}' not found in WeightRegistry")
            return [self.weights[wname]]
        if op.name == "aether.add":
            return [ref_add(args[0], args[1])]
        if op.name == "aether.mul":
            return [ref_mul(args[0], args[1])]
        if op.name == "aether.silu":
            return [ref_silu(args[0])]
        if op.name == "aether.matmul":
            return [ref_matmul(args[0], args[1])]
        if op.name == "aether.rms_norm":
            return [ref_rms_norm(args[0], args[1], float(op.attrs["eps"]))]
        if op.name == "aether.softmax":
            return [ref_softmax(args[0], int(op.attrs["axis"]))]
        if op.name == "aether.embedding":
            return [ref_embedding(args[0], args[1])]
        if op.name == "aether.broadcast_to":
            res_ty = op.result_types[0]
            assert isinstance(res_ty, TensorType)
            target_shape = tuple(d.evaluate(sym_bindings) for d in res_ty.shape)
            return [args[0].broadcast_to(target_shape)]
        if op.name == "aether.reshape":
            res_ty = op.result_types[0]
            assert isinstance(res_ty, TensorType)
            target_shape = tuple(d.evaluate(sym_bindings) for d in res_ty.shape)
            return [args[0].reshape(target_shape)]
        if op.name == "aether.transpose":
            return [args[0].transpose(op.attrs["perm"])]
        if op.name == "aether.custom":
            sym = op.attrs["symbol"]
            if sym not in _CUSTOM_HANDLERS:
                raise KeyError(f"No reference handler registered for custom op '{sym}'")
            params = op.attrs.get("parameters", {})
            return _CUSTOM_HANDLERS[sym](*args, **params)
        raise NotImplementedError(f"Unsupported op in AetherInterpreter: {op.name}")
