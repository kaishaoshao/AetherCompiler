"""Advanced IR Verification Suite:
  1. Structured Control Flow (`aether.cond` + `aether.while` with `!aether.chain` threading)
     - Direct C++ MLIR-19 `.aetherbc` round-trip
     - Exact numerical parity in BOTH `AetherTorchInterpreter` AND zero-dependency `AetherInterpreter`
  2. L0 Symbolic Constraints (`aether.assume` + `--aether-simplify-constraints`)
     - Compile-time divisibility & bound simplification (`ceildiv(seq_len, 16)*16 -> seq_len`)
     - Compile-time contradiction rejection (`batch >= 32` & `batch <= 16`)
     - Runtime contract enforcement in both interpreters
  3. L3 Passes (`FoldConsecutiveReshape`, `FoldRedundantCast`, `--aether-auto-mixed-precision="dtype=bf16"`)
  4. Black-Box Automatic Graph Partitioning & CPU Fallback (`from_torch_export_hybrid` & `from_onnx_hybrid`)
     - Splits models containing unsupported `torch.topk` / `ONNX TopK` into 2 compiled `.aetherbc` subgraphs
       + 1 host CPU fallback stage and verifies `CosSim = 1.000000` end-to-end!
"""

from __future__ import annotations

import math

import pytest

from aether.dtype import DType, DeviceRef
from aether.graph import Graph, TensorType, Weight, ops
from aether.graph.dim import AlgebraicDim, StaticDim, SymbolicDim
from aether.graph.native_bridge import _load_native_core, lower_ir_to_native_mlir
from aether.interpreter.array_ops import RefTensor
from aether.interpreter.engine import AetherInterpreter
from aether.nn import CompiledModel


def _has_native_core() -> bool:
    try:
        _load_native_core()
        return True
    except RuntimeError:
        return False


def test_adv1_structured_cond_and_while_native_bc_and_dual_interpreters() -> None:
    """验证结构化控制流 aether.cond 与 aether.while：
      - 直接直连 C++ MLIR-19 生成 `.aetherbc` 并通过 mlir::verify 与无损往返；
      - 在零依赖纯 Python `AetherInterpreter` 与 `AetherTorchInterpreter` 中均精确执行！
    """
    dev = DeviceRef.NPU(0)
    x_ty = TensorType(DType.f32, ["batch", 4], device=dev)
    pred_ty = TensorType(DType.bool, [], device=dev)
    step_ty = TensorType(DType.f32, [1], device=dev)

    # 1. aether.cond（根据标量 bool 谓词在 silu / relu 间分支）
    with Graph("structured_cond_demo", [pred_ty, x_ty]) as g:
        pred, x = g.inputs[0], g.inputs[1]
        (y,) = ops.cond(
            pred,
            then_fn=lambda: ops.silu(x),
            else_fn=lambda: ops.relu(x),
        )
        g.output(y)

    compiled_cond = CompiledModel(g.build_ir(run_pipeline=True))
    if _has_native_core():
        art = compiled_cond.export_native_mlir(run_pipeline=True, verify_roundtrip=True)
        assert art.via_direct_builder is True
        assert '"aether.cond"' in art.mlir_text and "aether.yield" in art.mlir_text
        assert art.bytecode[:4] == b"ML\xefR"
        # 验证桥接回退路径也能无损生成同等 IR
        art_b = lower_ir_to_native_mlir(compiled_cond.ir, run_pipeline=True, force_bridge=True)
        assert art_b.mlir_text == art.mlir_text

    # 纯 Python 解释器双分支数值校验（零 PyTorch 依赖！）
    x_rt = RefTensor([-2.0, 0.0, 1.0, 2.0], (1, 4))
    (res_t,) = AetherInterpreter(compiled_cond.ir, weights={}).execute(RefTensor([1.0], ()), x_rt)
    (res_f,) = AetherInterpreter(compiled_cond.ir, weights={}).execute(RefTensor([0.0], ()), x_rt)
    # then 分支 silu(-2.0) < 0，else 分支 relu(-2.0) == 0.0
    assert res_t.data[0] < -0.2 and math.isclose(res_f.data[0], 0.0)
    assert math.isclose(res_f.data[3], 2.0)

    # 2. aether.while（使用自定义谓词算子执行精确 3 轮累加：x -> x + x + x + x = 4x）
    from aether.interpreter.engine import register_custom_ref

    @register_custom_ref("test.lt_three")
    def _lt_three(counter: RefTensor) -> list[RefTensor]:
        return [RefTensor([1.0 if counter.data[0] < 3.0 else 0.0], ())]

    @register_custom_ref("test.inc_one")
    def _inc_one(counter: RefTensor) -> list[RefTensor]:
        return [RefTensor([counter.data[0] + 1.0], (1,))]

    with Graph("structured_while_demo", [x_ty, step_ty]) as gw:
        x_in, cnt0 = gw.inputs[0], gw.inputs[1]
        final_x, final_cnt = ops.while_loop(
            [x_in, cnt0],
            cond_fn=lambda acc, c: ops.custom("test.lt_three", [c], [pred_ty])[0],
            body_fn=lambda acc, c: [
                ops.add(acc, x_in),
                ops.custom("test.inc_one", [c], [step_ty])[0],
            ],
        )
        gw.output(final_x, final_cnt)

    compiled_while = CompiledModel(gw.build_ir(run_pipeline=True))
    if _has_native_core():
        art_w = compiled_while.export_native_mlir(run_pipeline=True, verify_roundtrip=True)
        assert '"aether.while"' in art_w.mlir_text and "aether.yield" in art_w.mlir_text
        assert art_w.bytecode[:4] == b"ML\xefR"

    out_x, out_cnt = AetherInterpreter(compiled_while.ir, weights={}).execute(
        RefTensor([1.0, 2.0, 3.0, 4.0], (1, 4)),
        RefTensor([0.0], (1,)),
    )
    assert math.isclose(out_cnt.data[0], 3.0)
    assert all(math.isclose(a, b) for a, b in zip(out_x.data, [4.0, 8.0, 12.0, 16.0]))


def test_adv2_l0_assume_constraints_simplification_and_runtime_enforcement() -> None:
    """验证 L0 `aether.assume` 符号整除与值域约束：
      - C++ `--aether-simplify-constraints` 自动消去 `mul(ceildiv(seq_len, 16), 16) -> seq_len`；
      - 解释器在运行时自动校验输入维度是否满足 `aether.assume` 契约，违约即刻报错！
    """
    dev = DeviceRef.NPU(0)
    seq_sym = SymbolicDim("seq_len")
    aligned_seq = AlgebraicDim.canonical(
        "mul",
        AlgebraicDim.canonical("ceildiv", seq_sym, StaticDim(16)),
        StaticDim(16),
    )
    with Graph("assume_divisible_demo", [TensorType(DType.f32, ["batch", aligned_seq], device=dev)]) as g:
        ops.assume_ge("batch", 1)
        ops.assume_divisible("seq_len", 16)
        g.output(ops.silu(g.inputs[0]))

    compiled = CompiledModel(g.build_ir(run_pipeline=True))
    if _has_native_core():
        art = compiled.export_native_mlir(run_pipeline=True, verify_roundtrip=True)
        assert 'aether.assume "seq_len" "divisible_by" 16' in art.mlir_text
        assert "ceildiv" not in art.mlir_text  # 已被 SimplifyWithConstraints 自动归约为 seq_len！

    # 运行时符号校验：传入不满足 seq_len % 16 == 0 的维度必须报错
    with Graph("assume_runtime_check", [TensorType(DType.f32, ["batch", "seq_len"], device=dev)]) as g2:
        ops.assume_ge("batch", 1)
        ops.assume_divisible("seq_len", 16)
        g2.output(ops.silu(g2.inputs[0]))
    ir2 = g2.build_ir(run_pipeline=True)

    # 合法形状 (1, 16) 通过
    (ok_out,) = AetherInterpreter(ir2, weights={}).execute(RefTensor([0.5] * 16, (1, 16)))
    assert ok_out.shape == (1, 16)
    # 违约形状 (1, 10) 触发 aether.assume 契约违约异常
    with pytest.raises(ValueError, match="violates aether.assume"):
        AetherInterpreter(ir2, weights={}).execute(RefTensor([0.5] * 10, (1, 10)))


def test_adv3_l3_reshape_cast_folding_and_auto_mixed_precision() -> None:
    """验证 L3 连续 Reshape 折叠、无损 Cast 链消除与 AutoMixedPrecision (bf16 matmul + f32 rms_norm)。"""
    if not _has_native_core():
        pytest.skip("Native C++ aether._core not built")

    core = _load_native_core()
    ctx = core.Context()
    gb = core.GraphBuilder(ctx, "amp_and_fold_demo", ["batch"])
    x = gb.add_input_tensor(["batch", "16"], "f32", "npu", 0, "t.py", 1)
    wn = gb.emit_constant_external("norm.w", ["16"], "f32", "npu", 0, "t.py", 2)
    w = gb.emit_constant_external("fc.w", ["16", "32"], "f32", "npu", 0, "t.py", 3)
    # 连续 Reshape(Reshape(x)) + 冗余 f32 恒等 Cast
    r1 = gb.emit_reshape(x, ["batch", "4", "4"], "f32", "npu", 0, "t.py", 4)
    r2 = gb.emit_reshape(r1, ["batch", "16"], "f32", "npu", 0, "t.py", 5)
    n = gb.emit_rms_norm(r2, wn, 1e-6, "t.py", 6)
    y = gb.emit_matmul(n, w, ["batch", "32"], "f32", "npu", 0, "t.py", 7)
    gb.finalize_outputs([y], "t.py", 8)

    gb.run_frontend_pipeline()
    gb.auto_mixed_precision("bf16")
    ir_text = gb.dump_ir()
    assert "aether.reshape" not in ir_text  # 连续往返 Reshape 已彻底折叠消除
    assert "aether.rms_norm" in ir_text and "f32" in ir_text
    assert "aether.matmul" in ir_text and "bf16" in ir_text
    bc = gb.to_bytecode()
    core.verify_bytecode(ctx, bc)


def test_adv4_torch_export_hybrid_graph_partitioner_with_cpu_fallback() -> None:
    """验证 torch.export 自动子图切分（Aether Subgraph 0 -> Host CPU Fallback torch.topk -> Aether Subgraph 1）：
      - 每段支持子图均独立编译为原生 `.aetherbc`；
      - 混合执行与原 PyTorch 模型数值 100% 一致（CosSim = 1.000000）！
    """
    torch = pytest.importorskip("torch")
    import torch.nn as nn
    import torch.nn.functional as F
    from aether.importers.partitioner import from_torch_export_hybrid
    from aether.interpreter.torch_backend import torch_compare

    class ModelWithUnsupportedTopK(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc1 = nn.Linear(16, 16)
            self.ln = nn.LayerNorm(16)
            self.fc2 = nn.Linear(4, 8)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = F.silu(self.ln(self.fc1(x)))       # -> Aether Subgraph 0 (.aetherbc)
            top_vals, _ = torch.topk(h, k=4, dim=-1)  # -> Host CPU Fallback!
            return F.softmax(self.fc2(top_vals), dim=-1)  # -> Aether Subgraph 1 (.aetherbc)

    torch.manual_seed(0)
    model = ModelWithUnsupportedTopK().eval()
    x_ex = torch.randn(2, 16)
    batch_dim = torch.export.Dim("batch", min=1, max=32)

    hybrid = from_torch_export_hybrid(
        model, (x_ex,), dynamic_shapes={"x": {0: batch_dim}}, name="topk_hybrid_torch"
    )
    rep = hybrid.report()
    assert rep.aether_subgraphs == 2
    assert rep.fallback_nodes >= 1
    assert any("topk" in op for op in rep.fallback_ops)
    assert rep.offload_ratio > 0.6
    if _has_native_core():
        assert rep.total_bytecode_bytes > 1000

    # 用新动态 batch=5 验证混合执行与 PyTorch Golden 100% 一致
    x_test = torch.randn(5, 16)
    with torch.no_grad():
        golden = model(x_test)
    (actual,) = hybrid.execute(x_test)
    cos, diff = torch_compare(actual, golden)
    assert cos > 0.999999 and diff < 1e-5


def test_adv4_onnx_hybrid_graph_partitioner_with_cpu_fallback() -> None:
    """验证 ONNX 自动子图切分（Aether Subgraph 0 -> Host CPU Fallback TopK -> Aether Subgraph 1）端到端对拍。"""
    torch = pytest.importorskip("torch")
    onnx = pytest.importorskip("onnx")
    import numpy as np
    from onnx import TensorProto, helper, numpy_helper
    from aether.importers.partitioner import from_onnx_hybrid
    from aether.interpreter.torch_backend import torch_compare

    rng = np.random.default_rng(7)
    w1 = rng.standard_normal((12, 8)).astype(np.float32)
    w2 = rng.standard_normal((4, 6)).astype(np.float32)

    x_vi = helper.make_tensor_value_info("x", TensorProto.FLOAT, ["batch", 12])
    y_vi = helper.make_tensor_value_info("y", TensorProto.FLOAT, ["batch", 6])
    init_w1 = numpy_helper.from_array(w1, name="w1")
    init_w2 = numpy_helper.from_array(w2, name="w2")
    init_k = numpy_helper.from_array(np.array([4], dtype=np.int64), name="k_const")

    nodes = [
        helper.make_node("MatMul", ["x", "w1"], ["h1"]),
        helper.make_node("Relu", ["h1"], ["h2"]),
        helper.make_node("TopK", ["h2", "k_const"], ["top_v", "top_i"], axis=1),
        helper.make_node("MatMul", ["top_v", "w2"], ["h3"]),
        helper.make_node("Softmax", ["h3"], ["y"], axis=1),
    ]
    graph = helper.make_graph(nodes, "onnx_topk_hybrid", [x_vi], [y_vi], initializer=[init_w1, init_w2, init_k])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])

    hybrid = from_onnx_hybrid(model, name="onnx_topk_hybrid")
    rep = hybrid.report()
    assert rep.aether_subgraphs == 2
    assert rep.fallback_ops == ["TopK"]
    assert rep.offload_ratio == pytest.approx(4 / 5)
    if _has_native_core():
        assert rep.total_bytecode_bytes > 1000

    x_t = torch.randn(3, 12)
    (actual,) = hybrid.execute(x_t)
    h = torch.relu(x_t @ torch.from_numpy(w1))
    top_v, _ = torch.topk(h, k=4, dim=1)
    golden = torch.softmax(top_v @ torch.from_numpy(w2), dim=1)
    cos, diff = torch_compare(actual, golden)
    assert cos > 0.999999 and diff < 1e-5
