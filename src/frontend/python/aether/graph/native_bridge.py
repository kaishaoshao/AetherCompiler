"""Single-Source-of-Truth C++ MLIR-19 Bridge & Direct Native Artifact Exporter.

支持双模式无缝协作（对外统一返回 `NativeMLIRArtifact`）：
  1. **Direct Single-Source Fast Path (`via_direct_builder=True`)**：
     当 `Graph` 在构图期已直连 C++ `aether._core.GraphBuilder`（默认开启）时，
     导出直接调用 C++ `gb.export_artifact(...)`（内部克隆 `ModuleOp` 并运行 MLIR-19 Pass 流水线），
     **零 Python IR 二次遍历、零算子重翻译**，完全对齐 Modular MAX 单源架构！
  2. **Bridge Fallback Path (`via_direct_builder=False`)**：
     兼容纯 Python 构造/反序列化的 `GraphModuleIR` 或测试强制桥接对比场景。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

from aether.dtype import DType
from aether.graph.ir import GraphModuleIR
from aether.graph.types import BufferType, ChainType, TensorType


@dataclass(frozen=True)
class NativeMLIRArtifact:
    """由真实 C++ MLIR-19 编译器前端产出的前后端唯一契约产物（含 L3 权重重排契约）。"""

    mlir_text: str
    bytecode: bytes
    content_digest: str
    weight_plan: tuple[dict[str, Any], ...] = ()
    via_direct_builder: bool = False

    def save_bytecode(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(self.bytecode)
        return p


def _load_native_core():
    try:
        import aether._core as core  # type: ignore[import-not-found]
        return core
    except ImportError:
        repo_root = Path(__file__).resolve().parents[5]
        build_bindings = repo_root / "build" / "src" / "frontend" / "bindings"
        if build_bindings.is_dir() and list(build_bindings.glob("_core*.so")):
            if str(build_bindings) not in sys.path:
                sys.path.insert(0, str(build_bindings))
            import _core as core  # type: ignore[import-not-found]
            return core
    raise RuntimeError(
        "Native C++ MLIR-19 extension `aether._core` is not built. "
        "Run `cmake --build build` first."
    )


def try_load_native_core():
    """若 C++ `aether._core` 可用则返回模块对象，否则静默返回 None（供纯 Python 降级路径使用）。"""
    try:
        return _load_native_core()
    except RuntimeError:
        return None


def _dtype_to_cpp(dtype: DType) -> str:
    if dtype == DType.fp8_e4m3fn:
        return "f8e4m3fn"
    if dtype == DType.fp8_e5m2:
        return "f8e5m2"
    return dtype.value


def _dims_to_cpp(ty: TensorType | BufferType) -> list[str]:
    return [str(d) for d in ty.shape]


def _parse_loc(loc: Any) -> tuple[str, int]:
    if isinstance(loc, (tuple, list)) and len(loc) >= 2:
        return str(loc[0]), int(loc[1])
    if isinstance(loc, str) and ":" in loc:
        file_part, line_part = loc.rsplit(":", 1)
        try:
            return file_part, int(line_part)
        except ValueError:
            pass
    return str(loc) if loc else "<python>", 0


def _type_to_out_spec(rty: Any) -> tuple:
    if isinstance(rty, ChainType):
        return ("chain",)
    if isinstance(rty, TensorType):
        return ("tensor", _dims_to_cpp(rty), _dtype_to_cpp(rty.dtype), rty.device.kind, rty.device.id)
    if isinstance(rty, BufferType):
        return ("buffer", _dims_to_cpp(rty), _dtype_to_cpp(rty.dtype), rty.device.kind, rty.device.id)
    raise TypeError(f"Unsupported result type: {rty}")


def emit_op_to_native_builder(
    gb: Any,
    op_name: str,
    ins: list[int],
    result_types: Sequence[Any],
    attrs: Mapping[str, Any],
    loc: Any,
) -> list[int]:
    """单一算子发射分派表（Direct Builder 与 Bridge Fallback 共用，杜绝双份分派漂移）。"""
    f_name, f_line = _parse_loc(loc)

    if op_name == "aether.constant.external":
        ty = result_types[0]
        assert isinstance(ty, TensorType)
        return [
            gb.emit_constant_external(
                str(attrs["weight_name"]),
                _dims_to_cpp(ty),
                _dtype_to_cpp(ty.dtype),
                ty.device.kind,
                ty.device.id,
                f_name,
                f_line,
            )
        ]
    if op_name == "aether.add":
        return [gb.emit_add(ins[0], ins[1], f_name, f_line)]
    if op_name == "aether.sub":
        return [gb.emit_sub(ins[0], ins[1], f_name, f_line)]
    if op_name == "aether.mul":
        return [gb.emit_mul(ins[0], ins[1], f_name, f_line)]
    if op_name == "aether.div":
        return [gb.emit_div(ins[0], ins[1], f_name, f_line)]
    if op_name == "aether.scale":
        return [gb.emit_scale(ins[0], float(attrs["factor"]), f_name, f_line)]
    if op_name == "aether.silu":
        return [gb.emit_silu(ins[0], f_name, f_line)]
    if op_name == "aether.relu":
        return [gb.emit_relu(ins[0], f_name, f_line)]
    if op_name == "aether.gelu":
        return [gb.emit_gelu(ins[0], str(attrs.get("approximate", "none")), f_name, f_line)]
    if op_name == "aether.sigmoid":
        return [gb.emit_sigmoid(ins[0], f_name, f_line)]
    if op_name == "aether.tanh":
        return [gb.emit_tanh(ins[0], f_name, f_line)]
    if op_name == "aether.exp":
        return [gb.emit_exp(ins[0], f_name, f_line)]
    if op_name == "aether.sqrt":
        return [gb.emit_sqrt(ins[0], f_name, f_line)]
    if op_name == "aether.neg":
        return [gb.emit_neg(ins[0], f_name, f_line)]
    if op_name == "aether.reduce_mean":
        ty = result_types[0]
        assert isinstance(ty, TensorType)
        return [
            gb.emit_reduce_mean(
                ins[0],
                int(attrs["axis"]),
                bool(attrs.get("keepdims", True)),
                _dims_to_cpp(ty),
                _dtype_to_cpp(ty.dtype),
                ty.device.kind,
                ty.device.id,
                f_name,
                f_line,
            )
        ]
    if op_name == "aether.reduce_sum":
        ty = result_types[0]
        assert isinstance(ty, TensorType)
        return [
            gb.emit_reduce_sum(
                ins[0],
                int(attrs["axis"]),
                bool(attrs.get("keepdims", True)),
                _dims_to_cpp(ty),
                _dtype_to_cpp(ty.dtype),
                ty.device.kind,
                ty.device.id,
                f_name,
                f_line,
            )
        ]
    if op_name == "aether.cast":
        ty = result_types[0]
        assert isinstance(ty, TensorType)
        return [
            gb.emit_cast(
                ins[0], _dims_to_cpp(ty), _dtype_to_cpp(ty.dtype), ty.device.kind, ty.device.id, f_name, f_line
            )
        ]
    if op_name == "aether.matmul":
        ty = result_types[0]
        assert isinstance(ty, TensorType)
        return [
            gb.emit_matmul(
                ins[0], ins[1], _dims_to_cpp(ty), _dtype_to_cpp(ty.dtype), ty.device.kind, ty.device.id, f_name, f_line
            )
        ]
    if op_name == "aether.grouped_matmul":
        ty = result_types[0]
        assert isinstance(ty, TensorType)
        return [
            gb.emit_grouped_matmul(
                ins[0],
                ins[1],
                ins[2],
                _dims_to_cpp(ty),
                _dtype_to_cpp(ty.dtype),
                ty.device.kind,
                ty.device.id,
                f_name,
                f_line,
            )
        ]
    if op_name == "aether.rms_norm":
        return [gb.emit_rms_norm(ins[0], ins[1], float(attrs["eps"]), f_name, f_line)]
    if op_name == "aether.layer_norm":
        bias_id = ins[2] if attrs.get("has_bias", False) else None
        return [gb.emit_layer_norm(ins[0], ins[1], bias_id, float(attrs["eps"]), f_name, f_line)]
    if op_name == "aether.conv1d":
        ty = result_types[0]
        assert isinstance(ty, TensorType)
        bias_id = ins[2] if attrs.get("has_bias", False) else None
        return [
            gb.emit_conv1d(
                ins[0],
                ins[1],
                bias_id,
                int(attrs["stride"]),
                int(attrs["padding"]),
                int(attrs["dilation"]),
                int(attrs["groups"]),
                _dims_to_cpp(ty),
                _dtype_to_cpp(ty.dtype),
                ty.device.kind,
                ty.device.id,
                f_name,
                f_line,
            )
        ]
    if op_name == "aether.conv2d":
        ty = result_types[0]
        assert isinstance(ty, TensorType)
        bias_id = ins[2] if attrs.get("has_bias", False) else None
        return [
            gb.emit_conv2d(
                ins[0],
                ins[1],
                bias_id,
                [int(v) for v in attrs["stride"]],
                [int(v) for v in attrs["padding"]],
                [int(v) for v in attrs["dilation"]],
                int(attrs["groups"]),
                _dims_to_cpp(ty),
                _dtype_to_cpp(ty.dtype),
                ty.device.kind,
                ty.device.id,
                f_name,
                f_line,
            )
        ]
    if op_name == "aether.quant.dequantize":
        ty = result_types[0]
        assert isinstance(ty, TensorType)
        zeros_id = ins[2] if attrs.get("has_zeros", False) else None
        return [
            gb.emit_quant_dequantize(
                ins[0],
                ins[1],
                zeros_id,
                str(attrs["scheme"]),
                int(attrs["bits"]),
                [int(v) for v in attrs["group_shape"]],
                _dims_to_cpp(ty),
                _dtype_to_cpp(ty.dtype),
                ty.device.kind,
                ty.device.id,
                f_name,
                f_line,
            )
        ]
    if op_name == "aether.softmax":
        return [gb.emit_softmax(ins[0], int(attrs["axis"]), f_name, f_line)]
    if op_name == "aether.embedding":
        ty = result_types[0]
        assert isinstance(ty, TensorType)
        return [
            gb.emit_embedding(
                ins[0], ins[1], _dims_to_cpp(ty), _dtype_to_cpp(ty.dtype), ty.device.kind, ty.device.id, f_name, f_line
            )
        ]
    if op_name == "aether.broadcast_to":
        ty = result_types[0]
        assert isinstance(ty, TensorType)
        return [
            gb.emit_broadcast_to(
                ins[0], _dims_to_cpp(ty), _dtype_to_cpp(ty.dtype), ty.device.kind, ty.device.id, f_name, f_line
            )
        ]
    if op_name == "aether.reshape":
        ty = result_types[0]
        assert isinstance(ty, TensorType)
        return [
            gb.emit_reshape(
                ins[0], _dims_to_cpp(ty), _dtype_to_cpp(ty.dtype), ty.device.kind, ty.device.id, f_name, f_line
            )
        ]
    if op_name == "aether.transpose":
        ty = result_types[0]
        assert isinstance(ty, TensorType)
        return [
            gb.emit_transpose(
                ins[0],
                [int(p) for p in attrs["perm"]],
                _dims_to_cpp(ty),
                _dtype_to_cpp(ty.dtype),
                ty.device.kind,
                ty.device.id,
                f_name,
                f_line,
            )
        ]
    if op_name == "aether.concat":
        ty = result_types[0]
        assert isinstance(ty, TensorType)
        return [
            gb.emit_concat(
                ins, int(attrs["axis"]), _dims_to_cpp(ty), _dtype_to_cpp(ty.dtype), ty.device.kind, ty.device.id, f_name, f_line
            )
        ]
    if op_name == "aether.slice":
        ty = result_types[0]
        assert isinstance(ty, TensorType)
        return [
            gb.emit_slice(
                ins[0],
                int(attrs["axis"]),
                int(attrs["start"]),
                int(attrs["end"]),
                _dims_to_cpp(ty),
                _dtype_to_cpp(ty.dtype),
                ty.device.kind,
                ty.device.id,
                f_name,
                f_line,
            )
        ]
    if op_name == "aether.transfer":
        ty = result_types[0]
        assert isinstance(ty, TensorType)
        return [
            gb.emit_transfer(
                ins[0], _dims_to_cpp(ty), _dtype_to_cpp(ty.dtype), ty.device.kind, ty.device.id, f_name, f_line
            )
        ]
    if op_name == "aether.rebind":
        ty = result_types[0]
        assert isinstance(ty, TensorType)
        return [
            gb.emit_rebind(
                ins[0], _dims_to_cpp(ty), _dtype_to_cpp(ty.dtype), ty.device.kind, ty.device.id, f_name, f_line
            )
        ]
    if op_name == "aether.buffer.slice_store":
        return [gb.emit_buffer_slice_store(ins[0], ins[1], ins[2], int(attrs["axis"]), ins[3], f_name, f_line)]
    if op_name == "aether.paged_kv_write":
        return [
            gb.emit_paged_kv_write(
                ins[0], ins[1], ins[2], ins[3], ins[4], ins[5], f_name, f_line
            )
        ]
    if op_name == "aether.paged_attention":
        return list(
            gb.emit_paged_attention(
                ins[0],
                ins[1],
                ins[2],
                ins[3],
                ins[4],
                ins[5],
                ins[6],
                float(attrs["scale"]),
                bool(attrs.get("causal", True)),
                f_name,
                f_line,
            )
        )
    if op_name == "aether.collective.all_reduce":
        return list(gb.emit_all_reduce(ins, str(attrs.get("reduce_op", "sum")), f_name, f_line))
    if op_name == "aether.collective.all_gather":
        out_specs = [
            (_dims_to_cpp(rty), _dtype_to_cpp(rty.dtype), rty.device.kind, rty.device.id)
            for rty in result_types
        ]
        return list(gb.emit_all_gather(ins, int(attrs["axis"]), out_specs, f_name, f_line))
    if op_name == "aether.collective.all_to_all":
        out_specs = [
            (_dims_to_cpp(rty), _dtype_to_cpp(rty.dtype), rty.device.kind, rty.device.id)
            for rty in result_types
        ]
        return list(gb.emit_all_to_all(ins, int(attrs["split_axis"]), int(attrs["concat_axis"]), out_specs, f_name, f_line))
    if op_name == "aether.call":
        out_specs = [_type_to_out_spec(rty) for rty in result_types]
        return list(gb.emit_call(str(attrs["callee"]), ins, out_specs, f_name, f_line))
    if op_name == "aether.custom":
        out_specs = [_type_to_out_spec(rty) for rty in result_types]
        return list(gb.emit_custom(str(attrs["symbol"]), ins, out_specs, dict(attrs.get("parameters", {})), f_name, f_line))
    if op_name == "aether_r.add":
        ty = result_types[0]
        assert isinstance(ty, TensorType)
        return [gb.emit_relaxed_add(ins[0], ins[1], _dims_to_cpp(ty), _dtype_to_cpp(ty.dtype), ty.device.kind, ty.device.id, f_name, f_line)]
    if op_name == "aether_r.mul":
        ty = result_types[0]
        assert isinstance(ty, TensorType)
        return [gb.emit_relaxed_mul(ins[0], ins[1], _dims_to_cpp(ty), _dtype_to_cpp(ty.dtype), ty.device.kind, ty.device.id, f_name, f_line)]
    if op_name == "aether_r.matmul":
        ty = result_types[0]
        assert isinstance(ty, TensorType)
        return [gb.emit_relaxed_matmul(ins[0], ins[1], _dims_to_cpp(ty), _dtype_to_cpp(ty.dtype), ty.device.kind, ty.device.id, f_name, f_line)]
    if op_name == "aether_r.reshape":
        ty = result_types[0]
        assert isinstance(ty, TensorType)
        return [gb.emit_relaxed_reshape(ins[0], _dims_to_cpp(ty), _dtype_to_cpp(ty.dtype), ty.device.kind, ty.device.id, f_name, f_line)]
    if op_name == "aether_r.transpose":
        ty = result_types[0]
        assert isinstance(ty, TensorType)
        return [
            gb.emit_relaxed_transpose(
                ins[0], [int(p) for p in attrs["perm"]], _dims_to_cpp(ty), _dtype_to_cpp(ty.dtype), ty.device.kind, ty.device.id, f_name, f_line
            )
        ]
    raise NotImplementedError(f"Native C++ MLIR builder does not yet support op: {op_name}")


def _lower_single_graph_into_gb(gb: Any, ir: GraphModuleIR) -> list[int]:
    val_map: dict[str, int] = {}
    for name, ty in zip(ir.arg_names, ir.arg_types):
        if isinstance(ty, TensorType):
            val_map[name] = gb.add_input_tensor(
                _dims_to_cpp(ty), _dtype_to_cpp(ty.dtype), ty.device.kind, ty.device.id, "<arg>", 0
            )
        elif isinstance(ty, BufferType):
            val_map[name] = gb.add_input_buffer(
                _dims_to_cpp(ty), _dtype_to_cpp(ty.dtype), ty.device.kind, ty.device.id, "<arg>", 0
            )
        elif isinstance(ty, ChainType):
            val_map[name] = gb.add_input_chain("<arg>", 0)
        else:
            raise TypeError(f"Unsupported arg type for native MLIR lowering: {ty}")

    def _emit_region_ops(region_ops: Sequence[Any], local_map: dict[str, int]) -> None:
        for rop in region_ops:
            if rop.name == "aether.assume":
                fn, fl = _parse_loc(rop.loc)
                gb.emit_assume(str(rop.attrs["symbol"]), str(rop.attrs["predicate"]), int(rop.attrs["rhs"]), fn, fl)
            else:
                rins = [local_map[o] for o in rop.operands]
                rids = emit_op_to_native_builder(gb, rop.name, rins, rop.result_types, rop.attrs, rop.loc)
                for rn, rid in zip(rop.results, rids):
                    local_map[rn] = rid

    for op in ir.ops:
        fn, fl = _parse_loc(op.loc)
        if op.name == "aether.assume":
            gb.emit_assume(str(op.attrs["symbol"]), str(op.attrs["predicate"]), int(op.attrs["rhs"]), fn, fl)
            continue
        if op.name == "aether.cond":
            out_specs = [_type_to_out_spec(rt) for rt in op.result_types]
            gb.begin_cond(val_map[op.operands[0]], out_specs, fn, fl)
            tmap = dict(val_map)
            _emit_region_ops(op.attrs["then_ops"], tmap)
            gb.emit_yield([tmap[y] for y in op.attrs["then_yields"]], fn, fl)
            gb.switch_cond_else()
            emap = dict(val_map)
            _emit_region_ops(op.attrs["else_ops"], emap)
            gb.emit_yield([emap[y] for y in op.attrs["else_yields"]], fn, fl)
            res_ids = gb.end_cond()
            for rname, rid in zip(op.results, res_ids):
                val_map[rname] = rid
            continue
        if op.name == "aether.while":
            init_ids = [val_map[o] for o in op.operands]
            cond_arg_ids = gb.begin_while(init_ids, fn, fl)
            cmap = dict(val_map)
            for an, aid in zip(op.attrs["cond_arg_names"], cond_arg_ids):
                cmap[an] = aid
            _emit_region_ops(op.attrs["cond_ops"], cmap)
            gb.emit_yield([cmap[op.attrs["cond_yield"]]], fn, fl)
            body_arg_ids = gb.switch_while_body()
            bmap = dict(val_map)
            for an, aid in zip(op.attrs["body_arg_names"], body_arg_ids):
                bmap[an] = aid
            _emit_region_ops(op.attrs["body_ops"], bmap)
            gb.emit_yield([bmap[y] for y in op.attrs["body_yields"]], fn, fl)
            res_ids = gb.end_while()
            for rname, rid in zip(op.results, res_ids):
                val_map[rname] = rid
            continue
        ins = [val_map[o] for o in op.operands]
        res_ids = emit_op_to_native_builder(gb, op.name, ins, op.result_types, op.attrs, op.loc)
        for rname, rid in zip(op.results, res_ids):
            val_map[rname] = rid

    return [val_map[o] for o in ir.output_names]


def lower_ir_to_native_mlir(
    ir: GraphModuleIR,
    *,
    run_pipeline: bool = True,
    opt_pipeline: bool = False,
    specialize: Mapping[str, int] | None = None,
    inline_calls: bool = False,
    verify_roundtrip: bool = True,
    force_bridge: bool = False,
) -> NativeMLIRArtifact:
    """将任意 GraphModuleIR 编译为原生 C++ MLIR-19 产物包。

    若该 IR 是在 `Graph(native_direct=True)` 下实时直连 C++ 构建的（默认），则直接走
    **Direct C++ Single-Source Fast Path**（零二次翻译）；否则透明回退到桥接路径。
    """
    spec_str = ",".join(f"{k}={int(v)}" for k, v in specialize.items()) if specialize else ""

    # 1. Direct Single-Source C++ Fast Path（零 Python-IR 重翻译！）
    from aether.diagnostics import AetherCompileError

    native_session = getattr(ir, "_native_session", None)
    if native_session is not None and not force_bridge:
        _ctx, gb = native_session
        try:
            mlir_text, bc_bytes, digest, wp_list = gb.export_artifact(
                bool(run_pipeline),
                bool(opt_pipeline),
                spec_str,
                bool(inline_calls),
                bool(verify_roundtrip),
            )
        except RuntimeError as exc:
            raise AetherCompileError(str(exc), stage="C++ MLIR-19 Direct") from exc
        return NativeMLIRArtifact(
            mlir_text=mlir_text,
            bytecode=bc_bytes,
            content_digest=digest,
            weight_plan=tuple(wp_list),
            via_direct_builder=True,
        )

    # 2. Bridge Fallback Path（兼容手写/反序列化 IR 与单双轨对拍）
    core = _load_native_core()
    ctx = core.Context()
    gb = core.GraphBuilder(ctx, ir.name, list(ir.sym_params))

    for sub_name, sub_ir in getattr(ir, "subgraphs", {}).items():
        gb.begin_subgraph(sub_name, list(sub_ir.sym_params))
        sub_outs = _lower_single_graph_into_gb(gb, sub_ir)
        gb.end_subgraph(sub_outs, "<output>", 0)

    main_outs = _lower_single_graph_into_gb(gb, ir)
    gb.finalize_outputs(main_outs, "<output>", 0)

    try:
        mlir_text, bc_bytes, digest, wp_list = gb.export_artifact(
            bool(run_pipeline),
            bool(opt_pipeline),
            spec_str,
            bool(inline_calls),
            bool(verify_roundtrip),
        )
    except RuntimeError as exc:
        raise AetherCompileError(str(exc), stage="C++ MLIR-19 Bridge") from exc
    return NativeMLIRArtifact(
        mlir_text=mlir_text,
        bytecode=bc_bytes,
        content_digest=digest,
        weight_plan=tuple(wp_list),
        via_direct_builder=False,
    )
