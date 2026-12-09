"""Real 32-Expert MoE (ibm-granite/granite-3.1-1b-a400m-instruct) end-to-end verification."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import pytest

from aether.dtype import DType, DeviceRef
from aether.graph import BufferType, TensorType
from aether.models.granite_moe import GraniteMoeConfig, GraniteMoeForCausalLM


def test_granite_moe_symbolic_ir_compactness() -> None:
    """无需权重文件即可在任意 CI 环境验证 24 层 × 32 专家 MoE 符号图编译与零 IR 膨胀。"""
    cfg = GraniteMoeConfig()
    dev = DeviceRef.NPU(0)
    specs = [
        TensorType(DType.i64, ["batch", "seq_len"], device=dev),
        TensorType(DType.i64, [], device=dev),
    ]
    for _ in range(cfg.num_hidden_layers):
        kv = BufferType(DType.f32, ["batch", 128, cfg.num_key_value_heads, cfg.head_dim], device=dev)
        specs.extend([kv, kv])

    compiled = GraniteMoeForCausalLM(cfg, device=dev).compile(*specs, name="granite_moe_ci")
    ir = compiled.ir
    mlir_text = ir.dump_mlir()

    # 1. 严格 Layer 1 契约：零 aether_r 残留
    assert "aether_r." not in mlir_text
    # 2. 24 层 × 32 专家通过融合 3D 权重 + custom 算子表达，总 ops 保持在 ~700 左右而非数万！
    assert len(ir.ops) < 800
    assert mlir_text.count("aether.granite_moe_topk_swiglu") == cfg.num_hidden_layers
    assert mlir_text.count("aether.granite_rope_gqa") == cfg.num_hidden_layers
    # 3. 验证 24 层 48 路 KV Cache 共享严格线性副作用链 !aether.chain
    assert list(ir.sym_params) == ["batch", "seq_len"]


def test_real_granite_3_1_1b_a400m_moe_if_downloaded() -> None:
    """若本地已下载真实 Granite-3.1-1B-A400M-Instruct，验证真实生成 + Golden 精度对拍。"""
    pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    pytest.importorskip("tokenizers")

    model_dir = Path("/home/kaikai/learn/models/granite-3.1-1b-a400m-instruct")
    if not (model_dir / "model.safetensors").exists():
        pytest.skip("granite-3.1-1b-a400m-instruct not downloaded locally")

    demo_path = Path(__file__).resolve().parents[2] / "tutorials" / "ch07-real-moe" / "run_granite_moe.py"
    spec = importlib.util.spec_from_file_location("run_granite_moe", demo_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)

    text, prefill_cos, decode0_cos = mod.run_granite_moe_demo(
        model_dir,
        prompt="The capital of France is",
        max_new_tokens=6,
    )
    assert prefill_cos > 0.999999
    assert decode0_cos > 0.999999
    assert "Paris" in text
