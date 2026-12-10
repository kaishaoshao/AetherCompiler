"""P0 Single-Source-of-Truth Bridge: lowers ANY Python GraphModuleIR into native C++ MLIR-19 `.aetherbc`."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Any, Mapping

from aether.dtype import DType
from aether.graph.ir import GraphModuleIR
from aether.graph.types import BufferType, ChainType, TensorType


@dataclass(frozen=True)
class NativeMLIRArtifact:
    """由真实 C++ MLIR-19 编译器前端产出的前后端唯一契约产物。"""

    mlir_text: str
    bytecode: bytes
    content_digest: str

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
        repo_root = Path(__file__).resolve().parents[3]
        build_bindings = repo_root / "build" / "bindings"
        if build_bindings.is_dir() and list(build_bindings.glob("_core*.so")):
            if str(build_bindings) not in sys.path:
                sys.path.insert(0, str(build_bindings))
            import _core as core  # type: ignore[import-not-found]
            return core
    raise RuntimeError(
        "Native C++ MLIR-19 extension `aether._core` is not built. "
        "Run `cmake --build build` first."
    )


def _dtype_to_cpp(dtype: DType) -> str:
    if dtype == DType.fp8_e4m3fn:
        return "f8e4m3fn"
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


def lower_ir_to_native_mlir(
    ir: GraphModuleIR,
    *,
    run_pipeline: bool = True,
    opt_pipeline: bool = False,
    specialize: Mapping[str, int] | None = None,
    verify_roundtrip: bool = True,
) -> NativeMLIRArtifact:
    """将任意 Python GraphModuleIR 无缝下沉到真实 C++ MLIR-19 模块并产出 `.aetherbc` 字节码。

    覆盖 Qwen3-0.6B、Granite-3.1 32-Expert MoE、Whisper-tiny、ViT-tiny、Qwen3-FP8、
    Qwen2.5-AWQ 以及所有 ONNX / torch.export 导入图！
    """
    core = _load_native_core()
    ctx = core.Context()
    gb = core.GraphBuilder(ctx, ir.name, list(ir.sym_params))

    val_map: dict[str, int] = {}

    # 1. 注册全部图输入（Tensor / Buffer / Chain）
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

    # 2. 按拓扑顺序逐算子发射真实 C++ MLIR-19 Op
    for op in ir.ops:
        f_name, f_line = _parse_loc(op.loc)
        ins = [val_map[o] for o in op.operands]
        op_name = op.name

        if op_name == "aether.constant.external":
            ty = op.result_types[0]
            assert isinstance(ty, TensorType)
            vid = gb.emit_constant_external(
                str(op.attrs["weight_name"]),
                _dims_to_cpp(ty),
                _dtype_to_cpp(ty.dtype),
                ty.device.kind,
                ty.device.id,
                f_name,
                f_line,
            )
            val_map[op.results[0]] = vid
        elif op_name == "aether.add":
            val_map[op.results[0]] = gb.emit_add(ins[0], ins[1], f_name, f_line)
        elif op_name == "aether.sub":
            val_map[op.results[0]] = gb.emit_sub(ins[0], ins[1], f_name, f_line)
        elif op_name == "aether.mul":
            val_map[op.results[0]] = gb.emit_mul(ins[0], ins[1], f_name, f_line)
        elif op_name == "aether.div":
            val_map[op.results[0]] = gb.emit_div(ins[0], ins[1], f_name, f_line)
        elif op_name == "aether.scale":
            val_map[op.results[0]] = gb.emit_scale(ins[0], float(op.attrs["factor"]), f_name, f_line)
        elif op_name == "aether.silu":
            val_map[op.results[0]] = gb.emit_silu(ins[0], f_name, f_line)
        elif op_name == "aether.relu":
            val_map[op.results[0]] = gb.emit_relu(ins[0], f_name, f_line)
        elif op_name == "aether.gelu":
            val_map[op.results[0]] = gb.emit_gelu(
                ins[0], str(op.attrs.get("approximate", "none")), f_name, f_line
            )
        elif op_name == "aether.cast":
            ty = op.result_types[0]
            assert isinstance(ty, TensorType)
            val_map[op.results[0]] = gb.emit_cast(
                ins[0], _dims_to_cpp(ty), _dtype_to_cpp(ty.dtype), ty.device.kind, ty.device.id, f_name, f_line
            )
        elif op_name == "aether.matmul":
            ty = op.result_types[0]
            assert isinstance(ty, TensorType)
            val_map[op.results[0]] = gb.emit_matmul(
                ins[0], ins[1], _dims_to_cpp(ty), _dtype_to_cpp(ty.dtype), ty.device.kind, ty.device.id, f_name, f_line
            )
        elif op_name == "aether.rms_norm":
            val_map[op.results[0]] = gb.emit_rms_norm(
                ins[0], ins[1], float(op.attrs["eps"]), f_name, f_line
            )
        elif op_name == "aether.layer_norm":
            bias_id = ins[2] if op.attrs.get("has_bias", False) else None
            val_map[op.results[0]] = gb.emit_layer_norm(
                ins[0], ins[1], bias_id, float(op.attrs["eps"]), f_name, f_line
            )
        elif op_name == "aether.conv1d":
            ty = op.result_types[0]
            assert isinstance(ty, TensorType)
            bias_id = ins[2] if op.attrs.get("has_bias", False) else None
            val_map[op.results[0]] = gb.emit_conv1d(
                ins[0],
                ins[1],
                bias_id,
                int(op.attrs["stride"]),
                int(op.attrs["padding"]),
                int(op.attrs["dilation"]),
                int(op.attrs["groups"]),
                _dims_to_cpp(ty),
                _dtype_to_cpp(ty.dtype),
                ty.device.kind,
                ty.device.id,
                f_name,
                f_line,
            )
        elif op_name == "aether.conv2d":
            ty = op.result_types[0]
            assert isinstance(ty, TensorType)
            bias_id = ins[2] if op.attrs.get("has_bias", False) else None
            val_map[op.results[0]] = gb.emit_conv2d(
                ins[0],
                ins[1],
                bias_id,
                [int(v) for v in op.attrs["stride"]],
                [int(v) for v in op.attrs["padding"]],
                [int(v) for v in op.attrs["dilation"]],
                int(op.attrs["groups"]),
                _dims_to_cpp(ty),
                _dtype_to_cpp(ty.dtype),
                ty.device.kind,
                ty.device.id,
                f_name,
                f_line,
            )
        elif op_name == "aether.quant.dequantize":
            ty = op.result_types[0]
            assert isinstance(ty, TensorType)
            zeros_id = ins[2] if op.attrs.get("has_zeros", False) else None
            val_map[op.results[0]] = gb.emit_quant_dequantize(
                ins[0],
                ins[1],
                zeros_id,
                str(op.attrs["scheme"]),
                int(op.attrs["bits"]),
                [int(v) for v in op.attrs["group_shape"]],
                _dims_to_cpp(ty),
                _dtype_to_cpp(ty.dtype),
                ty.device.kind,
                ty.device.id,
                f_name,
                f_line,
            )
        elif op_name == "aether.softmax":
            val_map[op.results[0]] = gb.emit_softmax(ins[0], int(op.attrs["axis"]), f_name, f_line)
        elif op_name == "aether.embedding":
            ty = op.result_types[0]
            assert isinstance(ty, TensorType)
            val_map[op.results[0]] = gb.emit_embedding(
                ins[0], ins[1], _dims_to_cpp(ty), _dtype_to_cpp(ty.dtype), ty.device.kind, ty.device.id, f_name, f_line
            )
        elif op_name == "aether.broadcast_to":
            ty = op.result_types[0]
            assert isinstance(ty, TensorType)
            val_map[op.results[0]] = gb.emit_broadcast_to(
                ins[0], _dims_to_cpp(ty), _dtype_to_cpp(ty.dtype), ty.device.kind, ty.device.id, f_name, f_line
            )
        elif op_name == "aether.reshape":
            ty = op.result_types[0]
            assert isinstance(ty, TensorType)
            val_map[op.results[0]] = gb.emit_reshape(
                ins[0], _dims_to_cpp(ty), _dtype_to_cpp(ty.dtype), ty.device.kind, ty.device.id, f_name, f_line
            )
        elif op_name == "aether.transpose":
            ty = op.result_types[0]
            assert isinstance(ty, TensorType)
            val_map[op.results[0]] = gb.emit_transpose(
                ins[0], [int(p) for p in op.attrs["perm"]], _dims_to_cpp(ty), _dtype_to_cpp(ty.dtype), ty.device.kind, ty.device.id, f_name, f_line
            )
        elif op_name == "aether.concat":
            ty = op.result_types[0]
            assert isinstance(ty, TensorType)
            val_map[op.results[0]] = gb.emit_concat(
                ins, int(op.attrs["axis"]), _dims_to_cpp(ty), _dtype_to_cpp(ty.dtype), ty.device.kind, ty.device.id, f_name, f_line
            )
        elif op_name == "aether.slice":
            ty = op.result_types[0]
            assert isinstance(ty, TensorType)
            val_map[op.results[0]] = gb.emit_slice(
                ins[0],
                int(op.attrs["axis"]),
                int(op.attrs["start"]),
                int(op.attrs["end"]),
                _dims_to_cpp(ty),
                _dtype_to_cpp(ty.dtype),
                ty.device.kind,
                ty.device.id,
                f_name,
                f_line,
            )
        elif op_name == "aether.transfer":
            ty = op.result_types[0]
            assert isinstance(ty, TensorType)
            val_map[op.results[0]] = gb.emit_transfer(
                ins[0], _dims_to_cpp(ty), _dtype_to_cpp(ty.dtype), ty.device.kind, ty.device.id, f_name, f_line
            )
        elif op_name == "aether.buffer.slice_store":
            val_map[op.results[0]] = gb.emit_buffer_slice_store(
                ins[0], ins[1], ins[2], int(op.attrs["axis"]), ins[3], f_name, f_line
            )
        elif op_name == "aether.collective.all_reduce":
            res_ids = gb.emit_all_reduce(ins, str(op.attrs.get("reduce_op", "sum")), f_name, f_line)
            for rname, rid in zip(op.results, res_ids):
                val_map[rname] = rid
        elif op_name == "aether.collective.all_gather":
            out_specs = []
            for rty in op.result_types:
                assert isinstance(rty, TensorType)
                out_specs.append((_dims_to_cpp(rty), _dtype_to_cpp(rty.dtype), rty.device.kind, rty.device.id))
            res_ids = gb.emit_all_gather(ins, int(op.attrs["axis"]), out_specs, f_name, f_line)
            for rname, rid in zip(op.results, res_ids):
                val_map[rname] = rid
        elif op_name == "aether.custom":
            out_specs = []
            for rty in op.result_types:
                if isinstance(rty, ChainType):
                    out_specs.append(("chain",))
                elif isinstance(rty, TensorType):
                    out_specs.append(
                        ("tensor", _dims_to_cpp(rty), _dtype_to_cpp(rty.dtype), rty.device.kind, rty.device.id)
                    )
                elif isinstance(rty, BufferType):
                    out_specs.append(
                        ("buffer", _dims_to_cpp(rty), _dtype_to_cpp(rty.dtype), rty.device.kind, rty.device.id)
                    )
                else:
                    raise TypeError(f"Unsupported custom result type: {rty}")
            res_ids = gb.emit_custom(
                str(op.attrs["symbol"]),
                ins,
                out_specs,
                dict(op.attrs.get("parameters", {})),
                f_name,
                f_line,
            )
            for rname, rid in zip(op.results, res_ids):
                val_map[rname] = rid
        elif op_name == "aether_r.add":
            ty = op.result_types[0]
            assert isinstance(ty, TensorType)
            val_map[op.results[0]] = gb.emit_relaxed_add(
                ins[0], ins[1], _dims_to_cpp(ty), _dtype_to_cpp(ty.dtype), ty.device.kind, ty.device.id, f_name, f_line
            )
        elif op_name == "aether_r.mul":
            ty = op.result_types[0]
            assert isinstance(ty, TensorType)
            val_map[op.results[0]] = gb.emit_relaxed_mul(
                ins[0], ins[1], _dims_to_cpp(ty), _dtype_to_cpp(ty.dtype), ty.device.kind, ty.device.id, f_name, f_line
            )
        elif op_name == "aether_r.matmul":
            ty = op.result_types[0]
            assert isinstance(ty, TensorType)
            val_map[op.results[0]] = gb.emit_relaxed_matmul(
                ins[0], ins[1], _dims_to_cpp(ty), _dtype_to_cpp(ty.dtype), ty.device.kind, ty.device.id, f_name, f_line
            )
        elif op_name == "aether_r.reshape":
            ty = op.result_types[0]
            assert isinstance(ty, TensorType)
            val_map[op.results[0]] = gb.emit_relaxed_reshape(
                ins[0], _dims_to_cpp(ty), _dtype_to_cpp(ty.dtype), ty.device.kind, ty.device.id, f_name, f_line
            )
        elif op_name == "aether_r.transpose":
            ty = op.result_types[0]
            assert isinstance(ty, TensorType)
            val_map[op.results[0]] = gb.emit_relaxed_transpose(
                ins[0], [int(p) for p in op.attrs["perm"]], _dims_to_cpp(ty), _dtype_to_cpp(ty.dtype), ty.device.kind, ty.device.id, f_name, f_line
            )
        else:
            raise NotImplementedError(f"Native C++ MLIR bridge does not yet support op: {op_name}")

    # 3. 终结输出并运行 C++ MLIR-19 前端流水线 + 可选符号特化
    gb.finalize_outputs([val_map[o] for o in ir.output_names], "<output>", 0)
    if opt_pipeline:
        gb.run_opt_pipeline()
    elif run_pipeline:
        gb.run_frontend_pipeline()
    if specialize:
        spec_str = ",".join(f"{k}={int(v)}" for k, v in specialize.items())
        gb.specialize_shapes(spec_str)

    mlir_text = gb.dump_ir()
    bc_bytes = gb.to_bytecode()
    digest = gb.content_digest()

    # 4. 强契约自检：.aetherbc 字节码必须能够无损反序列化并通过 mlir::verify
    if verify_roundtrip:
        reloaded_ir, reloaded_digest = core.verify_bytecode(ctx, bc_bytes)
        if reloaded_digest != digest or reloaded_ir != mlir_text:
            raise RuntimeError("Native .aetherbc round-trip verification failed")

    return NativeMLIRArtifact(mlir_text=mlir_text, bytecode=bc_bytes, content_digest=digest)
