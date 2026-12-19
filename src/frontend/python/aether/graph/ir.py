"""Layer 5 Graph IR container, frontend pass mirror, MLIR text emitter, and digest."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any

from aether.graph.dim import AlgebraicDim, Dim, StaticDim, broadcast_shapes
from aether.graph.types import BufferType, ChainType, TensorType

TypeLike = TensorType | BufferType | ChainType


@dataclass
class OpRecord:
    """Single SSA operation node inside an Aether graph."""

    name: str
    operands: list[str]
    operand_types: list[TypeLike]
    results: list[str]
    result_types: list[TypeLike]
    attrs: dict[str, Any] = field(default_factory=dict)
    loc: tuple[str, int] = ("<unknown>", 0)


@dataclass
class GraphModuleIR:
    """Compiled or in-progress Aether graph IR.

    当 C++ `aether._core` 扩展编译就绪后可同步发射真实 MLIR Bytecode；
    同时在纯 Python 环境下保持 100% 一致的 `aether_r -> aether` 合法化与契约校验，
    便于在尚未安装 libmlir-19-dev 时先行验证 SDK 与 LLM 数值闭环。
    """

    name: str
    sym_params: list[str]
    arg_names: list[str]
    arg_types: list[TypeLike]
    ops: list[OpRecord] = field(default_factory=list)
    output_names: list[str] = field(default_factory=list)
    output_types: list[TypeLike] = field(default_factory=list)
    external_weights: dict[str, TensorType] = field(default_factory=dict)
    is_legalized: bool = False
    subgraphs: dict[str, GraphModuleIR] = field(default_factory=dict)
    _native_session: Any = field(default=None, repr=False, compare=False)

    def run_frontend_pipeline(self) -> GraphModuleIR:
        """执行硬件无关前端流水线：LegalizeRelaxedOps -> ValidateDevices -> VerifyContract。"""
        legalized_ops: list[OpRecord] = []
        value_types: dict[str, TypeLike] = dict(zip(self.arg_names, self.arg_types))
        tmp_counter = 0

        def next_tmp() -> str:
            nonlocal tmp_counter
            tmp_counter += 1
            return f"%_leg_{tmp_counter}"

        def record_op(rec: OpRecord) -> None:
            legalized_ops.append(rec)
            for rname, rty in zip(rec.results, rec.result_types):
                value_types[rname] = rty

        for op in self.ops:
            cur_operand_types = [value_types.get(n, ty) for n, ty in zip(op.operands, op.operand_types)]

            if op.name in ("aether_r.add", "aether_r.mul"):
                lhs_ty = cur_operand_types[0]
                rhs_ty = cur_operand_types[1]
                res_ty = op.result_types[0]
                assert isinstance(lhs_ty, TensorType) and isinstance(rhs_ty, TensorType)
                assert isinstance(res_ty, TensorType)
                bcast = broadcast_shapes(lhs_ty.shape, rhs_ty.shape)
                lhs_target_ty = TensorType(lhs_ty.dtype, bcast, device=lhs_ty.device)
                rhs_target_ty = TensorType(rhs_ty.dtype, bcast, device=rhs_ty.device)
                res_target_ty = TensorType(res_ty.dtype, bcast, device=res_ty.device)

                lhs_name, rhs_name = op.operands[0], op.operands[1]
                if lhs_ty.shape != bcast:
                    b_lhs = next_tmp()
                    record_op(
                        OpRecord(
                            name="aether.broadcast_to",
                            operands=[lhs_name],
                            operand_types=[lhs_ty],
                            results=[b_lhs],
                            result_types=[lhs_target_ty],
                            loc=op.loc,
                        )
                    )
                    lhs_name = b_lhs
                if rhs_ty.shape != bcast:
                    b_rhs = next_tmp()
                    record_op(
                        OpRecord(
                            name="aether.broadcast_to",
                            operands=[rhs_name],
                            operand_types=[rhs_ty],
                            results=[b_rhs],
                            result_types=[rhs_target_ty],
                            loc=op.loc,
                        )
                    )
                    rhs_name = b_rhs

                strict_name = "aether.add" if op.name == "aether_r.add" else "aether.mul"
                record_op(
                    OpRecord(
                        name=strict_name,
                        operands=[lhs_name, rhs_name],
                        operand_types=[lhs_target_ty, rhs_target_ty],
                        results=list(op.results),
                        result_types=[res_target_ty],
                        loc=op.loc,
                    )
                )
            elif op.name == "aether_r.matmul":
                lhs_ty = cur_operand_types[0]
                rhs_ty = cur_operand_types[1]
                res_ty = op.result_types[0]
                assert isinstance(lhs_ty, TensorType) and isinstance(rhs_ty, TensorType)
                assert isinstance(res_ty, TensorType)
                if lhs_ty.rank < 2 or rhs_ty.rank < 2:
                    raise ValueError(f"aether_r.matmul expects rank >= 2 at {op.loc}")
                batch_shape = broadcast_shapes(lhs_ty.shape[:-2], rhs_ty.shape[:-2])
                l_full = batch_shape + lhs_ty.shape[-2:]
                r_full = batch_shape + rhs_ty.shape[-2:]
                out_full = batch_shape + (lhs_ty.shape[-2], rhs_ty.shape[-1])
                lhs_name, rhs_name = op.operands[0], op.operands[1]
                new_lhs_ty, new_rhs_ty = lhs_ty, rhs_ty
                if lhs_ty.shape != l_full:
                    new_lhs_ty = TensorType(lhs_ty.dtype, l_full, device=lhs_ty.device)
                    b_lhs = next_tmp()
                    record_op(
                        OpRecord(
                            "aether.broadcast_to",
                            [lhs_name],
                            [lhs_ty],
                            [b_lhs],
                            [new_lhs_ty],
                            loc=op.loc,
                        )
                    )
                    lhs_name = b_lhs
                if rhs_ty.shape != r_full:
                    new_rhs_ty = TensorType(rhs_ty.dtype, r_full, device=rhs_ty.device)
                    b_rhs = next_tmp()
                    record_op(
                        OpRecord(
                            "aether.broadcast_to",
                            [rhs_name],
                            [rhs_ty],
                            [b_rhs],
                            [new_rhs_ty],
                            loc=op.loc,
                        )
                    )
                    rhs_name = b_rhs
                new_res_ty = TensorType(res_ty.dtype, out_full, device=res_ty.device)
                record_op(
                    OpRecord(
                        "aether.matmul",
                        [lhs_name, rhs_name],
                        [new_lhs_ty, new_rhs_ty],
                        list(op.results),
                        [new_res_ty],
                        attrs=dict(op.attrs),
                        loc=op.loc,
                    )
                )
            elif op.name == "aether_r.reshape":
                in_ty = cur_operand_types[0]
                res_ty = op.result_types[0]
                assert isinstance(in_ty, TensorType) and isinstance(res_ty, TensorType)
                out_dims = list(res_ty.shape)
                infer_idx = -1
                known_prod: Dim = StaticDim(1)
                for idx, d in enumerate(out_dims):
                    if isinstance(d, StaticDim) and d.value == -1:
                        if infer_idx != -1:
                            raise ValueError("aether_r.reshape allows at most one -1 dim")
                        infer_idx = idx
                    else:
                        known_prod = AlgebraicDim.canonical("mul", known_prod, d)
                if infer_idx != -1:
                    total: Dim = StaticDim(1)
                    for d in in_ty.shape:
                        total = AlgebraicDim.canonical("mul", total, d)
                    out_dims[infer_idx] = AlgebraicDim.canonical("floordiv", total, known_prod)
                strict_ty = TensorType(res_ty.dtype, out_dims, device=res_ty.device)
                record_op(
                    OpRecord(
                        "aether.reshape",
                        list(op.operands),
                        [in_ty],
                        list(op.results),
                        [strict_ty],
                        loc=op.loc,
                    )
                )
            elif op.name == "aether_r.transpose":
                in_ty = cur_operand_types[0]
                res_ty = op.result_types[0]
                assert isinstance(in_ty, TensorType) and isinstance(res_ty, TensorType)
                perm = [a + in_ty.rank if a < 0 else a for a in op.attrs["perm"]]
                out_shape = tuple(in_ty.shape[p] for p in perm)
                new_res_ty = TensorType(res_ty.dtype, out_shape, device=res_ty.device)
                record_op(
                    OpRecord(
                        "aether.transpose",
                        list(op.operands),
                        [in_ty],
                        list(op.results),
                        [new_res_ty],
                        attrs={"perm": perm},
                        loc=op.loc,
                    )
                )
            elif op.name == "aether.cond":
                def _leg_branch(branch_ops: list[OpRecord], base_types: dict[str, TypeLike]) -> list[OpRecord]:
                    sub = GraphModuleIR(
                        name=f"{self.name}_cond_branch",
                        sym_params=list(self.sym_params),
                        arg_names=list(base_types.keys()),
                        arg_types=list(base_types.values()),
                        ops=list(branch_ops),
                        output_names=[],
                        output_types=[],
                        external_weights=dict(self.external_weights),
                        is_legalized=False,
                    )
                    return sub.run_frontend_pipeline().ops

                new_attrs = dict(op.attrs)
                new_attrs["then_ops"] = _leg_branch(op.attrs["then_ops"], value_types)
                new_attrs["else_ops"] = _leg_branch(op.attrs["else_ops"], value_types)
                record_op(
                    OpRecord(
                        name="aether.cond",
                        operands=list(op.operands),
                        operand_types=cur_operand_types,
                        results=list(op.results),
                        result_types=list(op.result_types),
                        attrs=new_attrs,
                        loc=op.loc,
                    )
                )
            elif op.name == "aether.while":
                def _leg_region(reg_ops: list[OpRecord], arg_names: list[str], arg_types: list[TypeLike]) -> list[OpRecord]:
                    merged = dict(value_types)
                    for an, at in zip(arg_names, arg_types):
                        merged[an] = at
                    sub = GraphModuleIR(
                        name=f"{self.name}_while_region",
                        sym_params=list(self.sym_params),
                        arg_names=list(merged.keys()),
                        arg_types=list(merged.values()),
                        ops=list(reg_ops),
                        output_names=[],
                        output_types=[],
                        external_weights=dict(self.external_weights),
                        is_legalized=False,
                    )
                    return sub.run_frontend_pipeline().ops

                new_attrs = dict(op.attrs)
                new_attrs["cond_ops"] = _leg_region(op.attrs["cond_ops"], op.attrs["cond_arg_names"], op.attrs["cond_arg_types"])
                new_attrs["body_ops"] = _leg_region(op.attrs["body_ops"], op.attrs["body_arg_names"], op.attrs["body_arg_types"])
                record_op(
                    OpRecord(
                        name="aether.while",
                        operands=list(op.operands),
                        operand_types=cur_operand_types,
                        results=list(op.results),
                        result_types=list(op.result_types),
                        attrs=new_attrs,
                        loc=op.loc,
                    )
                )
            else:
                record_op(
                    OpRecord(
                        name=op.name,
                        operands=list(op.operands),
                        operand_types=cur_operand_types,
                        results=list(op.results),
                        result_types=list(op.result_types),
                        attrs=dict(op.attrs),
                        loc=op.loc,
                    )
                )

        refreshed_output_types = [
            value_types.get(name, ty)
            for name, ty in zip(self.output_names, self.output_types)
        ]
        legalized_subs = {
            sname: sir.run_frontend_pipeline() for sname, sir in self.subgraphs.items()
        }
        result = GraphModuleIR(
            name=self.name,
            sym_params=list(self.sym_params),
            arg_names=list(self.arg_names),
            arg_types=list(self.arg_types),
            ops=legalized_ops,
            output_names=list(self.output_names),
            output_types=refreshed_output_types,
            external_weights=dict(self.external_weights),
            is_legalized=True,
            subgraphs=legalized_subs,
            _native_session=self._native_session,
        )
        result.validate_devices()
        result.verify_contract()
        return result

    def validate_devices(self) -> None:
        """镜像 C++ ValidateDevicesPass：禁止未显式插 transfer 的跨设备算子。"""
        for sub_ir in self.subgraphs.values():
            sub_ir.validate_devices()
        for op in self.ops:
            if op.name in (
                "aether.transfer", "aether.chain.create", "aether.collective.all_reduce",
                "aether.collective.all_gather", "aether.collective.all_to_all", "aether.call",
                "aether.cond", "aether.while", "aether.assume",
            ):
                continue
            expected = None
            for ty in (*op.operand_types, *op.result_types):
                if isinstance(ty, (TensorType, BufferType)):
                    if expected is None:
                        expected = ty.device
                    elif ty.device != expected:
                        raise ValueError(
                            f"Cross-device op {op.name} at {op.loc[0]}:{op.loc[1]}: "
                            f"expected {expected}, got {ty.device}; insert aether.transfer"
                        )

    def verify_contract(self) -> None:
        """强制契约校验：绝不允许残留 aether_r.*，且严格算子满足类型不变量。"""
        for sub_ir in self.subgraphs.values():
            sub_ir.verify_contract()
        for op in self.ops:
            if op.name == "aether.call":
                callee = str(op.attrs.get("callee", ""))
                if callee not in self.subgraphs:
                    raise ValueError(f"aether.call references unknown subgraph '@{callee}' at {op.loc}")
            if op.name.startswith("aether_r."):
                raise ValueError(f"Unlegalized relaxed op '{op.name}' found in Layer 1 contract")
            if op.name in ("aether.add", "aether.mul"):
                lhs_ty, rhs_ty = op.operand_types[0], op.operand_types[1]
                res_ty = op.result_types[0]
                if lhs_ty != rhs_ty or lhs_ty != res_ty:
                    raise ValueError(
                        f"Strict {op.name} type mismatch at {op.loc}: {lhs_ty} vs {rhs_ty}"
                    )
            if op.name == "aether.matmul":
                lhs_ty, rhs_ty = op.operand_types[0], op.operand_types[1]
                assert isinstance(lhs_ty, TensorType) and isinstance(rhs_ty, TensorType)
                if lhs_ty.shape[-1] != rhs_ty.shape[-2]:
                    raise ValueError(
                        f"aether.matmul K-dim mismatch at {op.loc}: "
                        f"{lhs_ty.shape[-1]} vs {rhs_ty.shape[-2]}"
                    )

    def _dump_graph_lines(self, *, include_locations: bool = True) -> list[str]:
        lines: list[str] = []
        syms = ", ".join(f'"{s}"' for s in self.sym_params)
        args_sig = ", ".join(
            f"{n}: {t.to_mlir()}" for n, t in zip(self.arg_names, self.arg_types)
        )
        outs_sig = ", ".join(t.to_mlir() for t in self.output_types)
        lines.append(f"  aether.graph @{self.name}<[{syms}]>({args_sig}) -> ({outs_sig}) {{")

        for op in self.ops:
            lhs_res = ", ".join(op.results)
            ops_str = ", ".join(op.operands)
            attr_parts = []
            for k, v in op.attrs.items():
                if isinstance(v, str):
                    attr_parts.append(f'{k} = "{v}"')
                else:
                    attr_parts.append(f"{k} = {v}")
            attr_str = f" {{{', '.join(attr_parts)}}}" if attr_parts else ""
            in_tys = ", ".join(t.to_mlir() for t in op.operand_types)
            out_tys = ", ".join(t.to_mlir() for t in op.result_types)
            loc_str = f' loc("{op.loc[0]}":{op.loc[1]}:0)' if include_locations else ""
            if op.name == "aether.constant.external":
                wname = op.attrs["weight_name"]
                lines.append(f'    {lhs_res} = aether.constant.external "{wname}" : {out_tys}{loc_str}')
            elif op.name == "aether.custom":
                sym = op.attrs["symbol"]
                params = op.attrs.get("parameters", {})
                lines.append(
                    f'    {lhs_res} = aether.custom "{sym}"({ops_str}) {{parameters = {params}}} : ({in_tys}) -> ({out_tys}){loc_str}'
                )
            elif op.name == "aether.assume":
                lines.append(
                    f'    aether.assume "{op.attrs["symbol"]}" "{op.attrs["predicate"]}" {op.attrs["rhs"]}{loc_str}'
                )
            elif op.name == "aether.cond":
                lines.append(
                    f"    {lhs_res} = aether.cond ({op.operands[0]}) [then={len(op.attrs['then_ops'])}ops, else={len(op.attrs['else_ops'])}ops] : ({in_tys}) -> ({out_tys}){loc_str}"
                )
            elif op.name == "aether.while":
                lines.append(
                    f"    {lhs_res} = aether.while ({ops_str}) [cond={len(op.attrs['cond_ops'])}ops, body={len(op.attrs['body_ops'])}ops] : ({in_tys}) -> ({out_tys}){loc_str}"
                )
            elif op.name == "aether.call":
                callee = op.attrs["callee"]
                lines.append(
                    f"    {lhs_res} = aether.call @{callee}({ops_str}) : ({in_tys}) -> ({out_tys}){loc_str}"
                )
            else:
                lines.append(
                    f"    {lhs_res} = {op.name} {ops_str}{attr_str} : ({in_tys}) -> ({out_tys}){loc_str}"
                )

        out_vals = ", ".join(self.output_names)
        lines.append(f"    aether.output {out_vals} : {outs_sig}")
        lines.append("  }")
        return lines

    def dump_mlir(self, *, include_locations: bool = True) -> str:
        """输出与 Layer 1 TableGen 语法完全一致的文本 MLIR IR（含所有模块化子图）。"""
        lines: list[str] = [f"module @{self.name} {{"]
        for sub_ir in self.subgraphs.values():
            lines.extend(sub_ir._dump_graph_lines(include_locations=include_locations))
        lines.extend(self._dump_graph_lines(include_locations=include_locations))
        lines.append("}")
        return "\n".join(lines)

    def content_digest(self) -> str:
        """确定性语义 SHA-256 指纹（编译缓存键，自动剥离调用点调试行号以保证跨脚本稳定命中）。"""
        return hashlib.sha256(self.dump_mlir(include_locations=False).encode("utf-8")).hexdigest()
