"""P0/P1/P2 End-to-End Verification:
  1. Single-Source-of-Truth Native C++ MLIR-19 `.aetherbc` export across ALL model families + Shape Specialization
  2. Expanded ONNX Importer (Conv2d + BatchNorm Folding + Sub/Div + Concat + Slice + Flatten) -> Native `.aetherbc`
  3. Real `vit-tiny-patch16-224` (Vision Transformer) Golden parity + Native `.aetherbc`
  4. Real `Qwen3-0.6B-FP8` (2D Block FP8 Quantization) generation + Golden parity + Native `.aetherbc`
  5. Real `Qwen2.5-0.5B-Instruct-AWQ` (W4A16 INT4 AWQ) generation + Golden parity + Native `.aetherbc`
  6. Commercial `aether-compile` CLI bundle generation (.aetherbc + .mlir + .manifest.json)
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys

import pytest

from aether.cli import compile_model_to_bundle
from aether.dtype import DType, DeviceRef
from aether.graph import BufferType, TensorType
from aether.models import (
    GraniteMoeConfig,
    GraniteMoeForCausalLM,
    Qwen2AWQConfig,
    Qwen2AWQForCausalLM,
    Qwen3Config,
    Qwen3ForCausalLM,
    ViTConfig,
    ViTForImageClassification,
    WhisperConfig,
    WhisperEncoder,
)


def _has_native_core() -> bool:
    try:
        from aether.graph.native_bridge import _load_native_core
        _load_native_core()
        return True
    except RuntimeError:
        return False


def test_p0_all_model_families_export_native_mlir19_aetherbc_and_specialize(tmp_path: Path) -> None:
    """P0 核心门禁：验证所有 5 大模型架构均经 C++ MLIR-19 编译、验证并导出无损 `.aetherbc`，支持静态形状特化！"""
    if not _has_native_core():
        pytest.skip("Native C++ aether._core not built")

    dev = DeviceRef.NPU(0)

    # 1. Granite-3.1 32-Expert MoE (2-layer fast proxy for CI + full symbolic & specialized Decode export)
    g_cfg = GraniteMoeConfig(num_hidden_layers=2)
    g_specs = [
        TensorType(DType.i64, ["batch", "seq_len"], device=dev),
        TensorType(DType.i64, [], device=dev),
    ]
    for _ in range(g_cfg.num_hidden_layers):
        kv = BufferType(DType.f32, ["batch", 64, g_cfg.num_key_value_heads, g_cfg.head_dim], device=dev)
        g_specs.extend([kv, kv])
    g_compiled = GraniteMoeForCausalLM(g_cfg, device=dev).compile(*g_specs, name="granite_moe_ci")
    g_sym = g_compiled.export_aetherbc(tmp_path / "granite_sym.aetherbc")
    assert g_sym.bytecode[:4] == b"ML\xefR"
    assert '#aether_sh.sym<"batch">' in g_sym.mlir_text
    assert "aether.granite_moe_topk_swiglu" in g_sym.mlir_text

    # P1 形状特化 Pass：batch=1, seq_len=1 Decode 专版图（零符号残留！）
    g_dec = g_compiled.export_aetherbc(
        tmp_path / "granite_decode.aetherbc", specialize={"batch": 1, "seq_len": 1}
    )
    assert '#aether_sh.sym<"batch">' not in g_dec.mlir_text
    assert '#aether_sh.sym<"seq_len">' not in g_dec.mlir_text
    assert "sym_params = []" in g_dec.mlir_text

    # 2. Qwen3-FP8 (real f8E4M3FN + aether.quant.dequantize in C++ MLIR-19!)
    q_cfg = Qwen3Config(num_hidden_layers=1, quant_method="fp8", weight_block_size=(128, 128))
    kv = BufferType(DType.f32, ["batch", 64, q_cfg.num_key_value_heads, q_cfg.head_dim], device=dev)
    q_compiled = Qwen3ForCausalLM(q_cfg, device=dev).compile(
        TensorType(DType.i64, ["batch", "seq_len"], device=dev),
        TensorType(DType.i64, [], device=dev),
        kv,
        kv,
        name="qwen3_fp8_ci",
    )
    q_nat = q_compiled.export_native_mlir(run_pipeline=True, verify_roundtrip=True)
    assert "aether.quant.dequantize" in q_nat.mlir_text
    assert "f8E4M3FN" in q_nat.mlir_text

    # 3. Qwen2.5-AWQ INT4 (i32 packed qweight/qzeros + scheme="awq_int4")
    a_cfg = Qwen2AWQConfig(num_hidden_layers=1)
    akv = BufferType(DType.f32, ["batch", 64, a_cfg.num_key_value_heads, a_cfg.head_dim], device=dev)
    a_compiled = Qwen2AWQForCausalLM(a_cfg, device=dev).compile(
        TensorType(DType.i64, ["batch", "seq_len"], device=dev),
        TensorType(DType.i64, [], device=dev),
        akv,
        akv,
        name="qwen2_awq_ci",
    )
    a_nat = a_compiled.export_native_mlir(run_pipeline=True, verify_roundtrip=True)
    assert 'scheme = "awq_int4"' in a_nat.mlir_text

    # 4. ViT (Conv2d + Concat + Slice + LayerNorm + GELU)
    v_cfg = ViTConfig(num_hidden_layers=1)
    v_compiled = ViTForImageClassification(v_cfg, device=dev).compile(
        TensorType(DType.f32, ["batch", 3, 224, 224], device=dev),
        name="vit_ci",
    )
    v_nat = v_compiled.export_native_mlir(run_pipeline=True, verify_roundtrip=True)
    assert "aether.conv2d" in v_nat.mlir_text and "aether.concat" in v_nat.mlir_text and "aether.slice" in v_nat.mlir_text

    # 5. Whisper Encoder (Conv1d + GELU + LayerNorm)
    w_cfg = WhisperConfig(encoder_layers=1)
    w_compiled = WhisperEncoder(w_cfg, device=dev).compile(
        TensorType(DType.f32, ["batch", 80, 3000], device=dev),
        name="whisper_enc_ci",
    )
    w_nat = w_compiled.export_native_mlir(run_pipeline=True, verify_roundtrip=True)
    assert "aether.conv1d" in w_nat.mlir_text


def test_p2_onnx_expanded_cv_batchnorm_concat_slice_to_native_bc() -> None:
    """验证扩展后的 ONNX 导入器（Conv2d + BatchNorm 折叠 + Concat + Slice + Flatten + Gemm）精度与原生 `.aetherbc`。"""
    onnx = pytest.importorskip("onnx")
    torch = pytest.importorskip("torch")
    import numpy as np
    from onnx import TensorProto, helper, numpy_helper
    import torch.nn.functional as F

    from aether.importers import analyze_onnx_coverage, from_onnx
    from aether.interpreter import AetherTorchInterpreter, torch_compare

    rng = np.random.default_rng(11)
    conv_w = rng.standard_normal((4, 3, 3, 3)).astype(np.float32) * 0.2
    bn_s = rng.uniform(0.5, 1.5, size=(4,)).astype(np.float32)
    bn_b = rng.standard_normal((4,)).astype(np.float32) * 0.1
    bn_m = rng.standard_normal((4,)).astype(np.float32) * 0.1
    bn_v = rng.uniform(0.5, 2.0, size=(4,)).astype(np.float32)
    starts = np.array([0], dtype=np.int64)
    ends = np.array([2], dtype=np.int64)
    axes = np.array([1], dtype=np.int64)
    fc_w = rng.standard_normal((5, 6 * 4 * 4)).astype(np.float32) * 0.1  # (4 + 2) * 4 * 4 = 96

    nodes = [
        helper.make_node("Conv", ["x", "conv_w"], ["c1"], strides=[1, 1], pads=[1, 1, 1, 1]),
        helper.make_node("BatchNormalization", ["c1", "bn_s", "bn_b", "bn_m", "bn_v"], ["bn1"], epsilon=1e-5),
        helper.make_node("Relu", ["bn1"], ["r1"]),
        helper.make_node("Slice", ["r1", "starts", "ends", "axes"], ["s1"]),
        helper.make_node("Concat", ["r1", "s1"], ["cat1"], axis=1),
        helper.make_node("Flatten", ["cat1"], ["flat1"], axis=1),
        helper.make_node("Gemm", ["flat1", "fc_w"], ["y"], transB=1),
    ]
    inits = [
        numpy_helper.from_array(conv_w, "conv_w"),
        numpy_helper.from_array(bn_s, "bn_s"),
        numpy_helper.from_array(bn_b, "bn_b"),
        numpy_helper.from_array(bn_m, "bn_m"),
        numpy_helper.from_array(bn_v, "bn_v"),
        numpy_helper.from_array(starts, "starts"),
        numpy_helper.from_array(ends, "ends"),
        numpy_helper.from_array(axes, "axes"),
        numpy_helper.from_array(fc_w, "fc_w"),
    ]
    graph = helper.make_graph(
        nodes,
        "onnx_bn_concat_slice",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["batch", 3, 4, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, ["batch", 5])],
        initializer=inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])

    cov = analyze_onnx_coverage(model)
    assert cov.coverage_ratio == 1.0 and cov.unsupported_ops == {}

    compiled, weights = from_onnx(model)
    if _has_native_core():
        nat = compiled.export_native_mlir(run_pipeline=True, verify_roundtrip=True)
        assert nat.bytecode[:4] == b"ML\xefR"
        assert "aether.concat" in nat.mlir_text and "aether.slice" in nat.mlir_text

    interp = AetherTorchInterpreter(compiled.ir, weights)
    for bsz in (1, 3):
        x = torch.randn(bsz, 3, 4, 4, dtype=torch.float32)
        actual = interp.execute(x)[0]
        c1 = F.conv2d(x, torch.from_numpy(conv_w), stride=1, padding=1)
        bn1 = F.batch_norm(c1, torch.from_numpy(bn_m), torch.from_numpy(bn_v), torch.from_numpy(bn_s), torch.from_numpy(bn_b), training=False, eps=1e-5)
        r1 = F.relu(bn1)
        cat1 = torch.cat([r1, r1[:, :2, :, :]], dim=1)
        golden = cat1.flatten(1) @ torch.from_numpy(fc_w).T
        cos, diff = torch_compare(actual, golden)
        assert cos > 0.999999 and diff < 1e-5


def _load_demo_module(rel_path: str, name: str):
    p = Path(__file__).resolve().parents[2] / rel_path
    spec = importlib.util.spec_from_file_location(name, p)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_real_vit_tiny_and_cli_bundle_if_downloaded(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    model_dir = Path("/home/kaikai/learn/models/vit-tiny-patch16-224")
    if not (model_dir / "model.safetensors").exists():
        pytest.skip("vit-tiny-patch16-224 not downloaded locally")

    mod = _load_demo_module("tutorials/ch09-vision-and-frontend-opt/run_vit_tiny_and_cli.py", "run_vit_tiny")
    cos1, cos2, bc_len = mod.run_vit_tiny_demo(model_dir)
    assert cos1 > 0.999999 and cos2 > 0.999999 and bc_len > 1000

    # 验证商业 CLI 一键导出产物包（含特化 batch=1）
    if _has_native_core():
        manifest = compile_model_to_bundle("vit", model_dir, tmp_path / "vit_bundle", specialize={"batch": 1})
        assert manifest["external_weight_count"] == 200
        assert (tmp_path / "vit_bundle" / manifest["bytecode_file"]).exists()
        assert (tmp_path / "vit_bundle" / manifest["mlir_file"]).exists()
        loaded = json.loads((tmp_path / "vit_bundle" / "vit_classifier.manifest.json").read_text())
        assert loaded["content_digest_sha256"] == manifest["content_digest_sha256"]


def test_real_qwen3_0_6b_fp8_if_downloaded() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    pytest.importorskip("tokenizers")
    model_dir = Path("/home/kaikai/learn/models/Qwen3-0.6B-FP8")
    if not (model_dir / "model.safetensors").exists():
        pytest.skip("Qwen3-0.6B-FP8 not downloaded locally")

    mod = _load_demo_module(
        "tutorials/ch08-native-mlir-and-quantization/run_quantized_llms_and_native_bc.py",
        "run_quant_llms",
    )
    text, cos, bc_len = mod.run_qwen3_fp8_demo(model_dir, max_new_tokens=5)
    assert cos > 0.999999 and bc_len > 5000
    assert "Paris" in text


def test_real_qwen2_5_0_5b_awq_int4_if_downloaded() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    pytest.importorskip("tokenizers")
    model_dir = Path("/home/kaikai/learn/models/Qwen2.5-0.5B-Instruct-AWQ")
    if not (model_dir / "model.safetensors").exists():
        pytest.skip("Qwen2.5-0.5B-Instruct-AWQ not downloaded locally")

    mod = _load_demo_module(
        "tutorials/ch08-native-mlir-and-quantization/run_quantized_llms_and_native_bc.py",
        "run_quant_llms",
    )
    text, cos, bc_len = mod.run_qwen2_awq_demo(model_dir, max_new_tokens=5)
    assert cos > 0.999999 and bc_len > 5000
    assert "Paris" in text
