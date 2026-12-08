"""End-to-end pytest suite covering Layer 0..6 and Mini-Llama Prefill/Decode."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import pytest

from aether.dtype import DType, DeviceRef
from aether.graph import Dim, Graph, StaticDim, SymbolicDim, TensorType, Weight, broadcast_shapes, ops
from aether.interpreter import AetherInterpreter, RefTensor
from aether.target import analyze_roofline


def test_symbolic_dim_canonicalization() -> None:
    b, s = Dim.of("batch"), Dim.of("seq")
    assert (StaticDim(2) + StaticDim(3)) == StaticDim(5)
    assert (b + 0) == b
    assert (b * 1) == b
    assert (b * 0) == StaticDim(0)
    # 交换律规范化：s + b == b + s
    assert (s + b) == (b + s)
    assert (s + b).evaluate({"batch": 2, "seq": 16}) == 18


def test_broadcast_shapes_symbolic() -> None:
    lhs = (SymbolicDim("batch"), StaticDim(1), StaticDim(64))
    rhs = (StaticDim(64),)
    assert broadcast_shapes(lhs, rhs) == (SymbolicDim("batch"), StaticDim(1), StaticDim(64))

    with pytest.raises(ValueError):
        broadcast_shapes((StaticDim(4),), (StaticDim(8),))


def test_legalize_relaxed_add_and_reshape_transpose() -> None:
    dev = DeviceRef.NPU(0)
    x_ty = TensorType(DType.f32, ["batch", 8], device=dev)
    bias_ty = TensorType(DType.f32, [8], device=dev)

    with Graph("test_legalize", [x_ty, bias_ty]) as g:
        x, bias = g.inputs
        y = ops.add(x, bias)  # type: ignore[arg-type]
        r = ops.reshape(y, ["batch", -1, 2])
        t = ops.transpose(r, [0, -1, 1])
        g.output(t)

    ir = g.build_ir(run_pipeline=True)
    op_names = [op.name for op in ir.ops]
    assert not any(n.startswith("aether_r.") for n in op_names)
    assert "aether.broadcast_to" in op_names
    assert "aether.add" in op_names
    assert "aether.reshape" in op_names
    assert "aether.transpose" in op_names
    # 验证 -1 被正确消元为代数表达式或常量
    mlir_text = ir.dump_mlir()
    assert "#aether_sh.const<-1>" not in mlir_text
    assert "perm = [0, 2, 1]" in mlir_text


def test_cross_device_validation_rejects_mixed_devices() -> None:
    x_ty = TensorType(DType.f32, [4], device=DeviceRef.NPU(0))
    y_ty = TensorType(DType.f32, [4], device=DeviceRef.NPU(1))

    with Graph("bad_device", [x_ty, y_ty]) as g:
        x, y = g.inputs
        g.output(ops.add(x, y))  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="Cross-device"):
        g.build_ir(run_pipeline=True)


def test_mlp_interpreter_and_roofline() -> None:
    dev = DeviceRef.NPU(0)
    x_ty = TensorType(DType.f32, ["batch", 4], device=dev)
    w_desc = Weight("w1", DType.f32, (4, 3), device=dev)
    b_desc = Weight("b1", DType.f32, (3,), device=dev)

    with Graph("tiny_mlp", [x_ty]) as g:
        (x,) = g.inputs
        w = ops.constant_external(w_desc)
        b = ops.constant_external(b_desc)
        y = ops.silu(ops.add(ops.matmul(x, w), b))  # type: ignore[arg-type]
        g.output(y)

    ir = g.build_ir(run_pipeline=True)
    report = analyze_roofline(ir, {"batch": 2})
    assert report.total_flops == 2 * 2 * 4 * 3
    assert report.total_weight_bytes == (4 * 3 + 3) * 4

    weights = {
        "w1": RefTensor.randn((4, 3), seed=7),
        "b1": RefTensor([0.1, -0.2, 0.3], (3,)),
    }
    interp = AetherInterpreter(ir, weights=weights)
    out = interp.execute(RefTensor.randn((2, 4), seed=8))[0]
    assert out.shape == (2, 3)


def test_mini_llama_prefill_and_decode_golden_parity() -> None:
    script_path = (
        Path(__file__).resolve().parents[2]
        / "tutorials"
        / "ch04-interpreter-and-llm"
        / "run_mini_llama.py"
    )
    spec = importlib.util.spec_from_file_location("run_mini_llama", script_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)

    cos_sim, max_diff, generated = mod.run_mini_llama_demo()
    assert cos_sim > 0.999999
    assert max_diff < 1e-6
    assert len(generated) == 5
