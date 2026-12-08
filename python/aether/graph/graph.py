"""Explicit Modular-style Graph builder with ContextVar, source Location, and implicit Chain."""

from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass
import inspect
from typing import Any, Sequence

from aether.graph.ir import GraphModuleIR, OpRecord, TypeLike
from aether.graph.types import BufferType, ChainType, TensorType, Weight

CURRENT_GRAPH: ContextVar[Graph] = ContextVar("CURRENT_GRAPH")


@dataclass
class Value:
    name: str
    type: TypeLike
    graph: Graph


class TensorValue(Value):
    type: TensorType

    def __add__(self, other: TensorValue) -> TensorValue:
        from aether.graph import ops
        return ops.add(self, other)

    def __mul__(self, other: TensorValue) -> TensorValue:
        from aether.graph import ops
        return ops.mul(self, other)

    def __matmul__(self, other: TensorValue) -> TensorValue:
        from aether.graph import ops
        return ops.matmul(self, other)


class BufferValue(Value):
    type: BufferType


class ChainValue(Value):
    type: ChainType


def capture_user_loc() -> tuple[str, int]:
    """回溯调用栈，捕获第一个不属于 aether/ 内部模块的用户 Python 文件与行号。"""
    for frame in inspect.stack()[2:]:
        norm = frame.filename.replace("\\", "/")
        if "/python/aether/" not in norm and not norm.endswith("/aether/graph/ops.py"):
            return frame.filename, frame.lineno
    return "<unknown>", 0


class Graph:
    """Modular 风格显式构图上下文：自动维护 SSA 编号、外部权重注册表与隐式副作用 Chain。"""

    def __init__(self, name: str, input_types: Sequence[TensorType | BufferType]):
        self.name = name
        self._val_counter = 0
        self._token = None
        self._ops: list[OpRecord] = []
        self._external_weights: dict[str, TensorType] = {}

        # 自动收集所有输入类型中的命名符号维
        sym_set: set[str] = set()
        for t in input_types:
            sym_set |= t.free_symbols()
        self.sym_params = sorted(sym_set)

        self.arg_names: list[str] = []
        self.arg_types: list[TypeLike] = []
        self.inputs: list[Value] = []

        for idx, ty in enumerate(input_types):
            arg_name = f"%arg{idx}"
            self.arg_names.append(arg_name)
            self.arg_types.append(ty)
            if isinstance(ty, TensorType):
                self.inputs.append(TensorValue(arg_name, ty, self))
            else:
                self.inputs.append(BufferValue(arg_name, ty, self))

        # 入口隐式创建一条 !aether.chain，保护所有有副作用算子的执行顺序
        self.arg_names.append("%in_chain")
        self.arg_types.append(ChainType())
        self._current_chain = ChainValue("%in_chain", ChainType(), self)

        self._outputs: list[Value] = []

    def __enter__(self) -> Graph:
        self._token = CURRENT_GRAPH.set(self)
        return self

    def __exit__(self, *exc: Any) -> None:
        if self._token is not None:
            CURRENT_GRAPH.reset(self._token)
            self._token = None

    @staticmethod
    def current() -> Graph:
        return CURRENT_GRAPH.get()

    def _next_ssa(self, prefix: str = "v") -> str:
        self._val_counter += 1
        return f"%{prefix}{self._val_counter}"

    def add_weight(self, weight: Weight) -> TensorValue:
        """在图中发射 aether.constant.external，不加载或复制权重数据。"""
        ty = weight.tensor_type()
        self._external_weights[weight.name] = ty
        res_name = self._next_ssa("w")
        self._ops.append(
            OpRecord(
                name="aether.constant.external",
                operands=[],
                operand_types=[],
                results=[res_name],
                result_types=[ty],
                attrs={"weight_name": weight.name},
                loc=capture_user_loc(),
            )
        )
        return TensorValue(res_name, ty, self)

    def emit_op(
        self,
        name: str,
        operands: Sequence[Value],
        result_types: Sequence[TypeLike],
        attrs: dict[str, Any] | None = None,
        has_side_effect: bool = False,
    ) -> list[Value]:
        """发射一个 Op；若 has_side_effect=True 则自动串联并更新当前 !aether.chain。"""
        op_operands = list(operands)
        op_res_types = list(result_types)
        if has_side_effect:
            op_operands.append(self._current_chain)
            op_res_types.append(ChainType())

        res_names = [
            self._next_ssa("ch" if isinstance(rt, ChainType) else "v")
            for rt in op_res_types
        ]
        self._ops.append(
            OpRecord(
                name=name,
                operands=[v.name for v in op_operands],
                operand_types=[v.type for v in op_operands],
                results=res_names,
                result_types=op_res_types,
                attrs=dict(attrs) if attrs else {},
                loc=capture_user_loc(),
            )
        )

        wrapped: list[Value] = []
        for rname, rty in zip(res_names, op_res_types):
            if isinstance(rty, TensorType):
                wrapped.append(TensorValue(rname, rty, self))
            elif isinstance(rty, BufferType):
                wrapped.append(BufferValue(rname, rty, self))
            else:
                wrapped.append(ChainValue(rname, rty, self))

        if has_side_effect:
            self._current_chain = wrapped[-1]  # type: ignore[assignment]
            return wrapped[:-1]
        return wrapped

    def output(self, *values: Value) -> None:
        self._outputs = list(values)

    def build_ir(self, run_pipeline: bool = True) -> GraphModuleIR:
        """导出完整 GraphModuleIR；默认自动运行前端合法化与校验流水线。"""
        out_vals = list(self._outputs) + [self._current_chain]
        ir = GraphModuleIR(
            name=self.name,
            sym_params=self.sym_params,
            arg_names=self.arg_names,
            arg_types=self.arg_types,
            ops=list(self._ops),
            output_names=[v.name for v in out_vals],
            output_types=[v.type for v in out_vals],
            external_weights=dict(self._external_weights),
            is_legalized=False,
        )
        return ir.run_frontend_pipeline() if run_pipeline else ir
