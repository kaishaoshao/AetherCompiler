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

    def emit_assume(self, symbol: str, predicate: str, rhs: int) -> None:
        """发射 L0 符号维度约束 `aether.assume`（同步直写 C++ MLIR-19 并供解释器运行时校验）。"""
        loc = capture_user_loc()
        attrs = {"symbol": str(symbol), "predicate": str(predicate), "rhs": int(rhs)}
        self._ops.append(
            OpRecord(
                name="aether.assume",
                operands=[],
                operand_types=[],
                results=[],
                result_types=[],
                attrs=attrs,
                loc=loc,
            )
        )
        if self._native_gb is not None:
            self._native_gb.emit_assume(str(symbol), str(predicate), int(rhs), loc[0], loc[1])

    def emit_cond(self, pred: TensorValue, then_fn: Any, else_fn: Any) -> list[Value]:
        """构建结构化条件分支 `aether.cond`（支持 !aether.chain 串联与原生 C++ Region 直写）。"""
        from aether.graph.native_bridge import _type_to_out_spec

        loc = capture_user_loc()
        entry_chain = self._current_chain
        parent_ops = self._ops

        # 1. 先在隔离局部 Ops 列表上追踪 then / else 分支，推断准确返回类型
        # 注意：若直连 C++，先仅在 Python 侧收集结构，或者我们两段式追踪以预先获知 CondOp 结果类型：
        saved_native_gb = self._native_gb
        saved_native_map = dict(self._native_val_map)

        def _trace_branch(fn: Any) -> tuple[list[OpRecord], list[Value], ChainValue]:
            branch_ops: list[OpRecord] = []
            self._ops = branch_ops
            self._current_chain = entry_chain
            self._native_gb = None  # 第一遍纯轻量类型/Op 收集，确保预先知道 CondOp 精确输出类型
            raw = fn()
            vals = list(raw) if isinstance(raw, (tuple, list)) else [raw]
            return branch_ops, vals, self._current_chain

        try:
            then_ops, then_vals, then_chain = _trace_branch(then_fn)
            else_ops, else_vals, else_chain = _trace_branch(else_fn)
        finally:
            self._ops = parent_ops
            self._native_gb = saved_native_gb
            self._native_val_map = saved_native_map

        if len(then_vals) != len(else_vals):
            raise ValueError(f"aether.cond branch output count mismatch: {len(then_vals)} vs {len(else_vals)}")
        for i, (tv, ev) in enumerate(zip(then_vals, else_vals)):
            if tv.type != ev.type:
                raise ValueError(f"aether.cond branch output {i} type mismatch: {tv.type} vs {ev.type}")

        res_types: list[TypeLike] = [v.type for v in then_vals] + [ChainType()]
        res_names = [self._next_ssa("ch" if isinstance(rt, ChainType) else "v") for rt in res_types]
        then_yield_names = [v.name for v in then_vals] + [then_chain.name]
        else_yield_names = [v.name for v in else_vals] + [else_chain.name]

        cond_attrs = {
            "then_ops": then_ops,
            "then_yields": then_yield_names,
            "else_ops": else_ops,
            "else_yields": else_yield_names,
        }
        self._ops.append(
            OpRecord(
                name="aether.cond",
                operands=[pred.name, entry_chain.name],
                operand_types=[pred.type, ChainType()],
                results=res_names,
                result_types=res_types,
                attrs=cond_attrs,
                loc=loc,
            )
        )

        # 2. 直写 C++ MLIR-19 CondOp 双 Region
        if self._native_gb is not None:
            out_specs = [_type_to_out_spec(rt) for rt in res_types]
            self._native_gb.begin_cond(self._native_val_map[pred.name], out_specs, loc[0], loc[1])
            then_map = dict(self._native_val_map)
            for bop in then_ops:
                rids = emit_op_to_native_builder(
                    self._native_gb, bop.name, [then_map[o] for o in bop.operands], bop.result_types, bop.attrs, bop.loc
                )
                for rn, rid in zip(bop.results, rids):
                    then_map[rn] = rid
            self._native_gb.emit_yield([then_map[y] for y in then_yield_names], loc[0], loc[1])

            self._native_gb.switch_cond_else()
            else_map = dict(self._native_val_map)
            for bop in else_ops:
                rids = emit_op_to_native_builder(
                    self._native_gb, bop.name, [else_map[o] for o in bop.operands], bop.result_types, bop.attrs, bop.loc
                )
                for rn, rid in zip(bop.results, rids):
                    else_map[rn] = rid
            self._native_gb.emit_yield([else_map[y] for y in else_yield_names], loc[0], loc[1])

            cond_res_ids = self._native_gb.end_cond()
            for rname, rid in zip(res_names, cond_res_ids):
                self._native_val_map[rname] = rid

        wrapped: list[Value] = []
        for rname, rty in zip(res_names, res_types):
            if isinstance(rty, TensorType):
                wrapped.append(TensorValue(rname, rty, self))
            elif isinstance(rty, BufferType):
                wrapped.append(BufferValue(rname, rty, self))
            else:
                wrapped.append(ChainValue(rname, rty, self))

        self._current_chain = wrapped[-1]  # type: ignore[assignment]
        return wrapped[:-1]

    def emit_while(self, inits: Sequence[Value], cond_fn: Any, body_fn: Any) -> list[Value]:
        """构建结构化循环 `aether.while`（自动携带全部张量/Buffer 状态与 !aether.chain）。"""
        loc = capture_user_loc()
        entry_chain = self._current_chain
        parent_ops = self._ops
        saved_native_gb = self._native_gb

        init_vals = list(inits) + [entry_chain]
        init_types: list[TypeLike] = [v.type for v in init_vals]

        def _make_block_args(prefix: str) -> list[Value]:
            args: list[Value] = []
            for ty in init_types:
                nm = self._next_ssa(prefix)
                if isinstance(ty, TensorType):
                    args.append(TensorValue(nm, ty, self))
                elif isinstance(ty, BufferType):
                    args.append(BufferValue(nm, ty, self))
                else:
                    args.append(ChainValue(nm, ty, self))
            return args

        cond_args = _make_block_args("wc")
        body_args = _make_block_args("wb")

        cond_ops: list[OpRecord] = []
        body_ops: list[OpRecord] = []
        try:
            self._native_gb = None
            self._ops = cond_ops
            self._current_chain = cond_args[-1]  # type: ignore[assignment]
            pred_val = cond_fn(*cond_args[:-1])
            if not isinstance(pred_val, TensorValue):
                raise TypeError("aether.while cond_fn must return a scalar bool TensorValue")

            self._ops = body_ops
            self._current_chain = body_args[-1]  # type: ignore[assignment]
            raw_body = body_fn(*body_args[:-1])
            body_out_vals = list(raw_body) if isinstance(raw_body, (tuple, list)) else [raw_body]
            body_out_chain = self._current_chain
        finally:
            self._ops = parent_ops
            self._native_gb = saved_native_gb

        if len(body_out_vals) != len(inits):
            raise ValueError(f"aether.while body output count mismatch: expected {len(inits)}, got {len(body_out_vals)}")
        for i, (iv, bv) in enumerate(zip(inits, body_out_vals)):
            if iv.type != bv.type:
                raise ValueError(f"aether.while state {i} type mismatch: {iv.type} vs {bv.type}")

        res_names = [self._next_ssa("ch" if isinstance(rt, ChainType) else "v") for rt in init_types]
        body_yield_names = [v.name for v in body_out_vals] + [body_out_chain.name]

        while_attrs = {
            "cond_arg_names": [a.name for a in cond_args],
            "cond_arg_types": list(init_types),
            "cond_ops": cond_ops,
            "cond_yield": pred_val.name,
            "body_arg_names": [a.name for a in body_args],
            "body_arg_types": list(init_types),
            "body_ops": body_ops,
            "body_yields": body_yield_names,
        }
        self._ops.append(
            OpRecord(
                name="aether.while",
                operands=[v.name for v in init_vals],
                operand_types=list(init_types),
                results=res_names,
                result_types=list(init_types),
                attrs=while_attrs,
                loc=loc,
            )
        )

        # 直写 C++ MLIR-19 WhileOp 双 Region
        if self._native_gb is not None:
            init_ids = [self._native_val_map[v.name] for v in init_vals]
            cond_arg_ids = self._native_gb.begin_while(init_ids, loc[0], loc[1])
            cond_map = dict(self._native_val_map)
            for aname, aid in zip(while_attrs["cond_arg_names"], cond_arg_ids):
                cond_map[aname] = aid
            for cop in cond_ops:
                rids = emit_op_to_native_builder(
                    self._native_gb, cop.name, [cond_map[o] for o in cop.operands], cop.result_types, cop.attrs, cop.loc
                )
                for rn, rid in zip(cop.results, rids):
                    cond_map[rn] = rid
            self._native_gb.emit_yield([cond_map[pred_val.name]], loc[0], loc[1])

            body_arg_ids = self._native_gb.switch_while_body()
            body_map = dict(self._native_val_map)
            for aname, aid in zip(while_attrs["body_arg_names"], body_arg_ids):
                body_map[aname] = aid
            for bop in body_ops:
                rids = emit_op_to_native_builder(
                    self._native_gb, bop.name, [body_map[o] for o in bop.operands], bop.result_types, bop.attrs, bop.loc
                )
                for rn, rid in zip(bop.results, rids):
                    body_map[rn] = rid
            self._native_gb.emit_yield([body_map[y] for y in body_yield_names], loc[0], loc[1])

            while_res_ids = self._native_gb.end_while()
            for rname, rid in zip(res_names, while_res_ids):
                self._native_val_map[rname] = rid

        wrapped: list[Value] = []
        for rname, rty in zip(res_names, init_types):
            if isinstance(rty, TensorType):
                wrapped.append(TensorValue(rname, rty, self))
            elif isinstance(rty, BufferType):
                wrapped.append(BufferValue(rname, rty, self))
            else:
                wrapped.append(ChainValue(rname, rty, self))

        self._current_chain = wrapped[-1]  # type: ignore[assignment]
        return wrapped[:-1]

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
