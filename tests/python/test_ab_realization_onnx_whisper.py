"""Tests for Route B: RealizationContext (Eager/Lazy/Compile), ONNX Importer + Coverage, and Whisper-tiny."""

from __future__ import annotations

import os
from pathlib import Path
import pytest

os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
torch = pytest.importorskip("torch")
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from aether.dtype import DType, DeviceRef  # noqa: E402
from aether.graph import TensorType  # noqa: E402
from aether.importers import analyze_onnx_coverage, from_onnx  # noqa: E402
from aether.interpreter import AetherTorchInterpreter, torch_compare  # noqa: E402
from aether.tensor import (  # noqa: E402
    EagerContext,
    GraphCompileContext,
    LazyContext,
    Tensor,
    compile_tensor_fn,
)


def test_realization_context_eager_lazy_compile_parity() -> None:
    """验证 Modular MAX 风格三态合一：同一份 forward 代码在 Eager / Lazy / Compile 三模式下结果一致。"""

    def unified_block(x: Tensor, w: Tensor, b: Tensor) -> Tensor:
        return (x @ w + b).gelu().scale(0.5)

    torch.manual_seed(123)
    x_pt = torch.randn(3, 8)
    w_pt = torch.randn(8, 6)
    b_pt = torch.randn(6)

    # 1. Eager 模式：立即求值
    with EagerContext():
        out_eager = unified_block(Tensor.from_torch(x_pt), Tensor.from_torch(w_pt), Tensor.from_torch(b_pt))
        assert out_eager.is_realized
        eager_val = out_eager.realize()

    # 2. Lazy 模式：构图时不求值，调用 .realize() 时才触发计算
    with LazyContext():
        out_lazy = unified_block(Tensor.from_torch(x_pt), Tensor.from_torch(w_pt), Tensor.from_torch(b_pt))
        assert not out_lazy.is_realized
        lazy_val = out_lazy.realize()
        assert out_lazy.is_realized

    # 3. GraphCompile 模式：禁止 .realize()，直接产出符号化 Layer 1 aether IR 并由解释器执行
    dev = DeviceRef.NPU(0)
    compiled = compile_tensor_fn(
        unified_block,
        [
            TensorType(DType.f32, ["batch", 8], device=dev),
            TensorType(DType.f32, [8, 6], device=dev),
            TensorType(DType.f32, [6], device=dev),
        ],
        name="unified_three_mode",
    )
    assert not any(op.name.startswith("aether_r.") for op in compiled.ir.ops)
    compiled_val = AetherTorchInterpreter(compiled.ir, weights={}).execute(x_pt, w_pt, b_pt)[0]

    # 验证 GraphCompileContext 内严禁调用 .realize()
    with GraphCompileContext():
        with pytest.raises(RuntimeError, match="Cannot call .realize"):
            Tensor.from_torch(x_pt).realize()

    c1, d1 = torch_compare(eager_val, lazy_val)
    c2, d2 = torch_compare(eager_val, compiled_val)
    assert c1 > 0.999999 and d1 < 1e-6
    assert c2 > 0.999999 and d2 < 1e-6


def test_onnx_importer_conv2d_gemm_gelu_and_coverage() -> None:
    """构造真实 ONNX (Opset 17) CV+MLP 模型，验证覆盖率诊断、导入降阶与多 Batch 精度对拍。"""
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper, numpy_helper
    import numpy as np

    rng = np.random.default_rng(7)
    conv_w = rng.standard_normal((4, 3, 3, 3)).astype(np.float32) * 0.2
    conv_b = rng.standard_normal((4,)).astype(np.float32) * 0.1
    fc_w = rng.standard_normal((5, 4 * 6 * 6)).astype(np.float32) * 0.2  # Gemm transB=1
    fc_b = rng.standard_normal((5,)).astype(np.float32) * 0.1
    ln_w = np.ones((5,), dtype=np.float32)
    ln_b = np.zeros((5,), dtype=np.float32)
    flat_shape = np.array([0, -1], dtype=np.int64)

    nodes = [
        helper.make_node("Conv", ["x", "conv_w", "conv_b"], ["c_out"], strides=[1, 1], pads=[1, 1, 1, 1]),
        helper.make_node("Gelu", ["c_out"], ["g_out"]),
        helper.make_node("Reshape", ["g_out", "flat_shape"], ["flat"]),
        helper.make_node("Gemm", ["flat", "fc_w", "fc_b"], ["fc_out"], transB=1),
        helper.make_node("LayerNormalization", ["fc_out", "ln_w", "ln_b"], ["y"], epsilon=1e-5),
    ]
    inits = [
        numpy_helper.from_array(conv_w, "conv_w"),
        numpy_helper.from_array(conv_b, "conv_b"),
        numpy_helper.from_array(flat_shape, "flat_shape"),
        numpy_helper.from_array(fc_w, "fc_w"),
        numpy_helper.from_array(fc_b, "fc_b"),
        numpy_helper.from_array(ln_w, "ln_w"),
        numpy_helper.from_array(ln_b, "ln_b"),
    ]
    graph = helper.make_graph(
        nodes,
        "onnx_cv_mlp",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["batch", 3, 6, 6])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, ["batch", 5])],
        initializer=inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 20)])

    # 1. 商业覆盖率分析门禁：100% 支持
    cov = analyze_onnx_coverage(model)
    assert cov.total_nodes == 5 and cov.supported_nodes == 5 and cov.coverage_ratio == 1.0
    assert cov.unsupported_ops == {}

    # 2. 导入并降级到 Layer 1 aether IR（零 aether_r 残留、零 -1 残留）
    compiled, weights = from_onnx(model)
    assert not any(op.name.startswith("aether_r.") for op in compiled.ir.ops)
    assert "#aether_sh.const<-1>" not in compiled.dump_ir()

    # 3. 同一份符号图在 batch=1 与 batch=4 下与 PyTorch Golden 对拍
    interp = AetherTorchInterpreter(compiled.ir, weights=weights)
    for bsz in (1, 4):
        x = torch.randn(bsz, 3, 6, 6)
        actual = interp.execute(x)[0]
        with torch.no_grad():
            g = F.gelu(F.conv2d(x, torch.from_numpy(conv_w), torch.from_numpy(conv_b), padding=1))
            g = g.reshape(bsz, -1)
            g = g @ torch.from_numpy(fc_w).T + torch.from_numpy(fc_b)
            golden = F.layer_norm(g, (5,), torch.from_numpy(ln_w), torch.from_numpy(ln_b), eps=1e-5)
        cos_sim, max_diff = torch_compare(actual, golden)
        assert cos_sim > 0.999999 and max_diff < 1e-5


def test_real_whisper_tiny_encoder_decoder_if_downloaded() -> None:
    """验证真实 openai/whisper-tiny Encoder + Decoder + Cross-Attention 端到端对拍。"""
    model_dir = Path("/home/kaikai/learn/models/whisper-tiny")
    if not (model_dir / "model.safetensors").exists():
        pytest.skip("Optional real whisper-tiny weights not present under /home/kaikai/learn/models/")

    import importlib.util
    import sys

    script_path = Path(__file__).resolve().parents[2] / "tutorials" / "ch06-cross-modal-and-onnx" / "run_whisper_tiny.py"
    spec = importlib.util.spec_from_file_location("run_whisper_tiny_test", script_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)

    e_cos, d_cos = mod.run_whisper_tiny_demo(model_dir=model_dir)
    assert e_cos > 0.999999 and d_cos > 0.999999
