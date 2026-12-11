"""Explicit Modular-style Graph builder with Direct C++ MLIR-19 Single-Source Emission & Subgraph Modularity."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import sys
from typing import Any, Iterator, Sequence

from aether.graph.ir import GraphModuleIR, OpRecord, TypeLike
from aether.graph.native_bridge import (
    _dims_to_cpp,
    _dtype_to_cpp,
    emit_op_to_native_builder,
    try_load_native_core,
)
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
    """零磁盘 I/O 回溯 CPython 帧链表，捕获第一个不属于 aether/ 内部模块的用户 Python 文件与行号。"""
    frame = sys._getframe(2)
    while frame is not None:
        fname = frame.f_code.co_filename
        norm = fname.replace("\\", "/")
        if "/python/aether/" not in norm and not norm.endswith("/aether/graph/ops.py"):
            return fname, frame.f_lineno
        frame = frame.f_back
    return "<unknown>", 0


@dataclass
class _GraphFrameState:
    name: str
    val_counter: int
    ops: list[OpRecord]
    sym_params: list[str]
    arg_names: list[str]
    arg_types: list[TypeLike]
    inputs: list[Value]
    current_chain: ChainValue
    outputs: list[Value]
    native_val_map: dict[str, int]


class Graph:
    """Modular 风格显式构图上下文：
    - 当 `aether._core` 已编译安装且 `native_direct=True`（默认）时，实时直连 C++ MLIR-19 `OpBuilder` 构图（真单源）；
    - 支持 `with g.subgraph("block", [...]) as sg:` 模块化定义可复用子图并由 `ops.call(...)` 调用；
    - 自动维护 SSA 编号、外部权重注册表与隐式副作用 `!aether.chain`。
    """

    def __init__(
        self,
        name: str,
        input_types: Sequence[TensorType | BufferType],
        *,
        native_direct: bool = True,
    ):
        self.name = name
        self._val_counter = 0
        self._token = None
        self._ops: list[OpRecord] = []
        self._external_weights: dict[str, TensorType] = {}
        self._subgraphs: dict[str, GraphModuleIR] = {}
        self._frame_stack: list[_GraphFrameState] = []

        sym_set: set[str] = set()
        for t in input_types:
            sym_set |= t.free_symbols()
        self.sym_params = sorted(sym_set)

        self._native_ctx: Any = None
        self._native_gb: Any = None
        self._native_val_map: dict[str, int] = {}
        self._native_finalized = False

        if native_direct:
            core = try_load_native_core()
            if core is not None:
                self._native_ctx = core.Context()
                self._native_gb = core.GraphBuilder(self._native_ctx, name, self.sym_params)

        self.arg_names: list[str] = []
        self.arg_types: list[TypeLike] = []
        self.inputs: list[Value] = []
        self._current_chain: ChainValue
        self._outputs: list[Value] = []
        self._init_frame_inputs(input_types)

    def _init_frame_inputs(self, input_types: Sequence[TensorType | BufferType]) -> None:
        self.arg_names = []
        self.arg_types = []
        self.inputs = []
        self._native_val_map = {}

        for idx, ty in enumerate(input_types):
            arg_name = f"%arg{idx}"
            self.arg_names.append(arg_name)
            self.arg_types.append(ty)
            if isinstance(ty, TensorType):
                self.inputs.append(TensorValue(arg_name, ty, self))
                if self._native_gb is not None:
                    self._native_val_map[arg_name] = self._native_gb.add_input_tensor(
                        _dims_to_cpp(ty), _dtype_to_cpp(ty.dtype), ty.device.kind, ty.device.id, "<arg>", 0
                    )
            else:
                self.inputs.append(BufferValue(arg_name, ty, self))
                if self._native_gb is not None:
                    self._native_val_map[arg_name] = self._native_gb.add_input_buffer(
                        _dims_to_cpp(ty), _dtype_to_cpp(ty.dtype), ty.device.kind, ty.device.id, "<arg>", 0
                    )

        self.arg_names.append("%in_chain")
        self.arg_types.append(ChainType())
        self._current_chain = ChainValue("%in_chain", ChainType(), self)
        if self._native_gb is not None:
            self._native_val_map["%in_chain"] = self._native_gb.add_input_chain("<arg>", 0)
        self._outputs = []

    @property
    def is_native_direct(self) -> bool:
        return self._native_gb is not None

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

    @contextmanager
    def subgraph(
        self, sub_name: str, input_types: Sequence[TensorType | BufferType]
    ) -> Iterator[Graph]:
        """在当前模块中定义一个模块化可复用子图 `aether.graph @<sub_name>`。

        退出上下文时自动终结子图输出、回切到主图并在 `self._subgraphs[sub_name]` 注册签名，
        后续可通过 `ops.call(sub_name, [...])` 任意次复用，避免深层网络 IR 线性膨胀。
        """
        if sub_name in self._subgraphs or sub_name == self.name:
            raise ValueError(f"Duplicate subgraph symbol name: '{sub_name}'")

        saved = _GraphFrameState(
            name=self.name,
            val_counter=self._val_counter,
            ops=self._ops,
            sym_params=self.sym_params,
            arg_names=self.arg_names,
            arg_types=self.arg_types,
            inputs=self.inputs,
            current_chain=self._current_chain,
            outputs=self._outputs,
            native_val_map=self._native_val_map,
        )
        self._frame_stack.append(saved)

        sym_set: set[str] = set()
        for t in input_types:
            sym_set |= t.free_symbols()
        sub_syms = sorted(sym_set)

        self.name = sub_name
        self._val_counter = 0
        self._ops = []
        self.sym_params = sub_syms
        if self._native_gb is not None:
            self._native_gb.begin_subgraph(sub_name, sub_syms)
        self._init_frame_inputs(input_types)

        try:
            yield self
        finally:
            out_vals = list(self._outputs) + [self._current_chain]
            sub_ir = GraphModuleIR(
                name=sub_name,
                sym_params=list(self.sym_params),
                arg_names=list(self.arg_names),
                arg_types=list(self.arg_types),
                ops=list(self._ops),
                output_names=[v.name for v in out_vals],
                output_types=[v.type for v in out_vals],
                external_weights=dict(self._external_weights),
                is_legalized=False,
            )
            if self._native_gb is not None:
                self._native_gb.end_subgraph(
                    [self._native_val_map[v.name] for v in out_vals], "<output>", 0
                )

            parent = self._frame_stack.pop()
            self.name = parent.name
            self._val_counter = parent.val_counter
            self._ops = parent.ops
            self.sym_params = parent.sym_params
            self.arg_names = parent.arg_names
            self.arg_types = parent.arg_types
            self.inputs = parent.inputs
            self._current_chain = parent.current_chain
            self._outputs = parent.outputs
            self._native_val_map = parent.native_val_map
            self._subgraphs[sub_name] = sub_ir

    def add_weight(self, weight: Weight) -> TensorValue:
        """在图中发射 aether.constant.external，不加载或复制权重数据。"""
        ty = weight.tensor_type()
        self._external_weights[weight.name] = ty
        res_name = self._next_ssa("w")
        loc = capture_user_loc()
        attrs = {"weight_name": weight.name}
        self._ops.append(
            OpRecord(
                name="aether.constant.external",
                operands=[],
                operand_types=[],
                results=[res_name],
                result_types=[ty],
                attrs=attrs,
                loc=loc,
            )
        )
        if self._native_gb is not None:
            res_ids = emit_op_to_native_builder(
                self._native_gb, "aether.constant.external", [], [ty], attrs, loc
            )
            self._native_val_map[res_name] = res_ids[0]
        return TensorValue(res_name, ty, self)

    def emit_op(
        self,
        name: str,
        operands: Sequence[Value],
        result_types: Sequence[TypeLike],
        attrs: dict[str, Any] | None = None,
        has_side_effect: bool = False,
    ) -> list[Value]:
        """发射一个 Op；若开启直连模式则同步直写 C++ MLIR-19 OpBuilder，且自动串联 !aether.chain。"""
        op_operands = list(operands)
        op_res_types = list(result_types)
        if has_side_effect:
            op_operands.append(self._current_chain)
            op_res_types.append(ChainType())

        res_names = [
            self._next_ssa("ch" if isinstance(rt, ChainType) else "v")
            for rt in op_res_types
        ]
        loc = capture_user_loc()
        op_attrs = dict(attrs) if attrs else {}
        self._ops.append(
            OpRecord(
                name=name,
                operands=[v.name for v in op_operands],
                operand_types=[v.type for v in op_operands],
                results=res_names,
                result_types=op_res_types,
                attrs=op_attrs,
                loc=loc,
            )
        )

        if self._native_gb is not None:
            in_ids = [self._native_val_map[v.name] for v in op_operands]
            res_ids = emit_op_to_native_builder(
                self._native_gb, name, in_ids, op_res_types, op_attrs, loc
            )
            for rname, rid in zip(res_names, res_ids):
                self._native_val_map[rname] = rid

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
        """导出完整 GraphModuleIR；若启用 C++ 直连单源模式，直接挂载已构好的原生 C++ MLIR-19 Module。"""
        out_vals = list(self._outputs) + [self._current_chain]
        native_session = None
        if self._native_gb is not None:
            if not self._native_finalized:
                self._native_gb.finalize_outputs(
                    [self._native_val_map[v.name] for v in out_vals], "<output>", 0
                )
                self._native_finalized = True
            native_session = (self._native_ctx, self._native_gb)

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
            subgraphs=dict(self._subgraphs),
            _native_session=native_session,
        )
        return ir.run_frontend_pipeline() if run_pipeline else ir
