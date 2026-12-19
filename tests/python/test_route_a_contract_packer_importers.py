"""Route A Verification Suite:
  - P0-1: L3 Weight Packing Plan (`aether.weight_plan` in `.aetherbc` + `apply_weight_plan` Golden parity + CLI `weights_plan.json`)
  - P0-2: Dialect ABI Versioning (`BytecodeDialectInterface` v1.0) + `aether.collective.all_to_all` + `AetherOps.td` <-> `aether_core.cpp` 100% parity
  - P0-3: `torch.export` compound `SymInt` AST -> `aether_sh.expr` + expanded Core ATen + 36-op ONNX Importer Golden parity
"""

from __future__ import annotations

import json
from pathlib import Path
import re

import pytest

from aether.dtype import DType, DeviceRef
from aether.graph import Graph, TensorType, Weight, ops
from aether.graph.native_bridge import _load_native_core, lower_ir_to_native_mlir
from aether.nn import CompiledModel
from aether.weights.packer import apply_weight_plan, extract_weight_plan


def _has_native_core() -> bool:
    try:
        _load_native_core()
        return True
    except RuntimeError:
        return False


def test_p0_1_weight_packing_plan_chained_transpose_and_horizontal_fusion(tmp_path: Path) -> None:
    """验证 --opt-pipeline 产出 chained transpose -> concat 的 aether.weight_plan，
    能够从 .aetherbc 直接提取，并经 apply_weight_plan 离线重排权重后与原始模型数值 100% 一致！
    """
    if not _has_native_core():
        pytest.skip("Native C++ aether._core not built")
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F
    from aether.interpreter.torch_backend import torch_compare

    dev = DeviceRef.NPU(0)
    in_f, hid_f = 16, 24

    # 1. 构建带 transB=1（PyTorch Linear 布局 [out, in]）的 SwiGLU Gate + Up 水平分支图
    with Graph("swiglu_pack_plan", [TensorType(DType.f32, ["batch", "seq", in_f], device=dev)]) as g:
        x = g.inputs[0]
        wg_raw = ops.constant_external(Weight("mlp.gate.weight", DType.f32, (hid_f, in_f), device=dev))
        wu_raw = ops.constant_external(Weight("mlp.up.weight", DType.f32, (hid_f, in_f), device=dev))
        gate = ops.matmul(x, ops.transpose(wg_raw, [1, 0]))
        up = ops.matmul(x, ops.transpose(wu_raw, [1, 0]))
        out = ops.mul(ops.silu(gate), up)
        g.output(out)

    compiled = CompiledModel(g.build_ir(run_pipeline=True))
    art = compiled.export_native_mlir(run_pipeline=True, opt_pipeline=True, verify_roundtrip=True)

    # 2. 确认 C++ MLIR-19 已融合为 1 次 GEMM + 2 次 Slice，并将完整派生链固化到 .aetherbc 中
    assert art.mlir_text.count("aether.matmul") == 1
    assert art.mlir_text.count("aether.slice") == 2
    assert len(art.weight_plan) == 3  # 2x transpose + 1x horizontal concat

    bc_path = art.save_bytecode(tmp_path / "swiglu_fused.aetherbc")
    extracted_plan = extract_weight_plan(bc_path)
    assert extracted_plan == list(art.weight_plan)
    assert [step["op"] for step in extracted_plan] == ["transpose", "transpose", "concat"]

    # 3. 离线执行 apply_weight_plan 重排原始 PyTorch 权重，并与原始 SwiGLU Golden 精确对拍
    torch.manual_seed(42)
    x_t = torch.randn(2, 5, in_f)
    raw_weights = {
        "mlp.gate.weight": torch.randn(hid_f, in_f),
        "mlp.up.weight": torch.randn(hid_f, in_f),
    }
    packed_weights = apply_weight_plan(raw_weights, extracted_plan, drop_consumed=True)

    fused_name = extracted_plan[-1]["dst"]
    assert fused_name in packed_weights
    assert tuple(packed_weights[fused_name].shape) == (in_f, 2 * hid_f)
    # 确认中间旧权重已被安全清理
    assert "mlp.gate.weight" not in packed_weights

    # 模拟真实 NPU Runtime 使用融合权重单次 GEMM + Slice 执行
    fused_out = torch.matmul(x_t, packed_weights[fused_name])
    g_out, u_out = fused_out[..., :hid_f], fused_out[..., hid_f:]
    actual = F.silu(g_out) * u_out

    golden = F.silu(F.linear(x_t, raw_weights["mlp.gate.weight"])) * F.linear(
        x_t, raw_weights["mlp.up.weight"]
    )
    cos, diff = torch_compare(actual, golden)
    assert cos > 0.999999 and diff < 1e-5, f"Packed fused GEMM mismatch: cos={cos}, diff={diff}"


def test_p0_2_dialect_abi_version_all_to_all_and_op_binding_completeness() -> None:
    """验证 Dialect ABI 版本化、aether.collective.all_to_all 全链路与 AetherOps.td <-> aether_core.cpp 100% 对齐。"""
    if not _has_native_core():
        pytest.skip("Native C++ aether._core not built")

    core = _load_native_core()
    abi = core.get_dialect_abi_version()
    assert abi["aether"] == "1.0"
    assert abi["aether_sh"] == "1.0"
    assert "aether-frontend" in abi["producer"]

    # 1. 验证 AetherOps.td 中每个非 structural Op 在 src/frontend/bindings/src/aether_core.cpp 中均有显式绑定
    repo_root = Path(__file__).resolve().parents[2]
    td_text = (repo_root / "src/frontend/include/aether/Dialect/Aether/AetherOps.td").read_text(encoding="utf-8")
    core_text = (repo_root / "src/frontend/bindings/src/aether_core.cpp").read_text(encoding="utf-8")
    td_ops = re.findall(r'def Aether_\w+\s*:\s*Aether_Op<"([^"]+)"', td_text)
    structural = {"graph", "output"}
    region_structured = {"cond": "begin_cond", "while": "begin_while"}
    for op_mnemonic in td_ops:
        if op_mnemonic in structural:
            continue
        if op_mnemonic in region_structured:
            expected_bind = region_structured[op_mnemonic]
        else:
            expected_bind = "emit_" + op_mnemonic.replace("collective.", "").replace(".", "_")
        assert f'"{expected_bind}"' in core_text, (
            f"AetherOps.td op 'aether.{op_mnemonic}' missing nanobind method '{expected_bind}' in aether_core.cpp"
        )

    # 2. 验证 aether.collective.all_to_all 端到端（原生 MLIR-19 .aetherbc + PyTorch 解释器数值对拍）
    d0, d1 = DeviceRef.NPU(0), DeviceRef.NPU(1)
    with Graph(
        "ep_all_to_all",
        [TensorType(DType.f32, [4, 8], device=d0), TensorType(DType.f32, [4, 8], device=d1)],
    ) as g:
        y0, y1 = ops.all_to_all([g.inputs[0], g.inputs[1]], split_axis=0, concat_axis=0)
        g.output(y0, y1)

    compiled = CompiledModel(g.build_ir(run_pipeline=True))
    art = compiled.export_native_mlir(run_pipeline=True, verify_roundtrip=True)
    assert "aether.collective.all_to_all" in art.mlir_text
    assert art.bytecode[:4] == b"ML\xefR"

    try:
        import torch
        from aether.interpreter.torch_backend import AetherTorchInterpreter
    except ImportError:
        return

    x0 = torch.arange(32, dtype=torch.float32).reshape(4, 8)
    x1 = torch.arange(32, 64, dtype=torch.float32).reshape(4, 8)
    r0, r1 = AetherTorchInterpreter(compiled.ir, weights={}).execute(x0, x1)
    assert torch.equal(r0, torch.cat([x0[:2], x1[:2]], dim=0))
    assert torch.equal(r1, torch.cat([x0[2:], x1[2:]], dim=0))


def test_p0_3_torch_export_compound_symint_ast_and_coverage() -> None:
    """验证 torch.export 复合 SymInt 表达式（batch*2, seq_len//2）精准映射为 aether_sh.expr 并与 PyTorch Golden 对拍。"""
    torch = pytest.importorskip("torch")
    import torch.nn as nn
    import torch.nn.functional as F
    from aether.importers.torch_export import analyze_torch_export_coverage, from_torch_export
    from aether.interpreter.torch_backend import AetherTorchInterpreter, torch_compare

    class CompoundSymModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(16, 16)
            self.ln = nn.LayerNorm(16)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            b, s, d = x.shape
            # 复合动态符号表达式：batch * 2 与 seq_len // 2！
            h = x.reshape(b * 2, s // 2, d)
            h = self.ln(h)
            h = F.silu(self.proj(h)) + torch.sigmoid(h) * torch.tanh(h)
            return h.mean(dim=1, keepdim=True)

    model = CompoundSymModel().eval()
    x_ex = torch.randn(2, 6, 16)
    batch_dim = torch.export.Dim("batch", min=1, max=16)
    half_seq = torch.export.Dim("half_seq", min=1, max=32)
    seq_dim = 2 * half_seq

    ep = torch.export.export(model, (x_ex,), dynamic_shapes={"x": {0: batch_dim, 1: seq_dim}})
    cov = analyze_torch_export_coverage(ep)
    assert cov.coverage_ratio == 1.0, f"Unexpected unsupported ATen ops: {cov.unsupported_ops}"

    compiled, weights = from_torch_export(
        model, (x_ex,), dynamic_shapes={"x": {0: batch_dim, 1: seq_dim}}, name="compound_symint"
    )
    if _has_native_core():
        art = compiled.export_native_mlir(run_pipeline=True, verify_roundtrip=True)
        assert "#aether_sh.expr" in art.mlir_text
        assert art.bytecode[:4] == b"ML\xefR"

    # 在全新动态形状 (batch=3, seq=8) 上运行并校验 100% 数值精度
    x_test = torch.randn(3, 8, 16)
    with torch.no_grad():
        golden = model(x_test)
    (actual,) = AetherTorchInterpreter(compiled.ir, weights=weights).execute(x_test)
    cos, diff = torch_compare(actual, golden)
    assert cos > 0.999999 and diff < 1e-5


def test_p0_3_onnx_expanded_36_ops_and_golden_parity() -> None:
    """验证扩充后的 ONNX 导入器（Sigmoid/Tanh/Exp/Sqrt/Neg/Pow/Cast/Unsqueeze/Squeeze/Split/ReduceMean/ReduceSum/Identity）。"""
    torch = pytest.importorskip("torch")
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper, numpy_helper
    import numpy as np
    from aether.importers.onnx_importer import SUPPORTED_ONNX_OPS, analyze_onnx_coverage, from_onnx
    from aether.interpreter.torch_backend import AetherTorchInterpreter, torch_compare

    assert len(SUPPORTED_ONNX_OPS) >= 35

    x_vi = helper.make_tensor_value_info("x", TensorProto.FLOAT, ["batch", 8])
    y_vi = helper.make_tensor_value_info("y", TensorProto.FLOAT, ["batch", 4])
    exp2 = numpy_helper.from_array(np.array([2.0], dtype=np.float32), name="c_two")
    eps = numpy_helper.from_array(np.array([1e-5], dtype=np.float32), name="c_eps")
    axes_unsq = numpy_helper.from_array(np.array([1], dtype=np.int64), name="c_unsq")
    axes_red = numpy_helper.from_array(np.array([1], dtype=np.int64), name="c_red")

    nodes = [
        helper.make_node("Identity", ["x"], ["x_id"]),
        helper.make_node("Split", ["x_id"], ["a", "b"], axis=1),
        helper.make_node("Sigmoid", ["a"], ["a_sig"]),
        helper.make_node("Tanh", ["b"], ["b_tanh"]),
        helper.make_node("Pow", ["b_tanh", "c_two"], ["b_sq"]),
        helper.make_node("Add", ["b_sq", "c_eps"], ["b_pos"]),
        helper.make_node("Sqrt", ["b_pos"], ["b_sqrt"]),
        helper.make_node("Neg", ["a_sig"], ["a_neg"]),
        helper.make_node("Exp", ["a_neg"], ["a_exp"]),
        helper.make_node("Add", ["a_exp", "b_sqrt"], ["summed"]),
        helper.make_node("Unsqueeze", ["summed", "c_unsq"], ["unsq"]),
        helper.make_node("ReduceMean", ["unsq", "c_red"], ["rm"], keepdims=1),
        helper.make_node("Squeeze", ["rm", "c_unsq"], ["sq"]),
        helper.make_node("Cast", ["sq"], ["y"], to=TensorProto.FLOAT),
    ]
    graph = helper.make_graph(nodes, "onnx_36ops_test", [x_vi], [y_vi], initializer=[exp2, eps, axes_unsq, axes_red])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])

    cov = analyze_onnx_coverage(model)
    assert cov.coverage_ratio == 1.0, f"Unsupported ONNX ops: {cov.unsupported_ops}"

    compiled, weights = from_onnx(model, name="onnx_expanded_36ops")
    if _has_native_core():
        art = compiled.export_native_mlir(run_pipeline=True, verify_roundtrip=True)
        assert "aether.sigmoid" in art.mlir_text and "aether.reduce_mean" in art.mlir_text
        assert art.bytecode[:4] == b"ML\xefR"

    torch.manual_seed(7)
    x_t = torch.randn(3, 8)
    a, b = torch.chunk(x_t, 2, dim=1)
    golden = torch.exp(-torch.sigmoid(a)) + torch.sqrt(torch.tanh(b) ** 2 + 1e-5)
    (actual,) = AetherTorchInterpreter(compiled.ir, weights=weights).execute(x_t)
    cos, diff = torch_compare(actual, golden)
    assert cos > 0.999999 and diff < 1e-5


def test_p0_1_cli_emits_weights_plan_json_with_opt_pipeline(tmp_path: Path) -> None:
    """验证 aether-compile --opt-pipeline 产出 weights_plan.json 与 dialect_abi 字段。"""
    model_dir = Path("/home/kaikai/learn/models/vit-tiny-patch16-224")
    if not (model_dir / "config.json").exists() or not _has_native_core():
        pytest.skip("ViT model or native _core unavailable")
    from aether.cli import compile_model_to_bundle

    out_dir = tmp_path / "vit_opt_bundle"
    manifest = compile_model_to_bundle("vit", model_dir, out_dir, specialize={"batch": 1}, opt_pipeline=True)
    assert manifest["dialect_abi"]["aether"] == "1.0"
    assert manifest["weight_plan_entries"] > 0
    assert manifest["weights_plan_file"] == "vit_classifier.weights_plan.json"
    plan_data = json.loads((out_dir / manifest["weights_plan_file"]).read_text(encoding="utf-8"))
    assert len(plan_data) == manifest["weight_plan_entries"]
    assert any(step["op"] == "concat" for step in plan_data)
