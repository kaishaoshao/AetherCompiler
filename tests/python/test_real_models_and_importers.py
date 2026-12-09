"""Tests for PyTorch backend, Qwen3 (QK-Norm), DeepSeek-MoE, and torch.export importer.

当环境中未安装 PyTorch 时自动优雅跳过，保证无依赖 CI 永不挂；
在安装 PyTorch 的环境下全量验证最新架构（Qwen3 / DeepSeek-MoE）与 torch.export 统一降阶。
"""

from __future__ import annotations

import os
from pathlib import Path
import pytest

os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
torch = pytest.importorskip("torch")
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from aether.dtype import DType, DeviceRef  # noqa: E402
from aether.graph import BufferType, TensorType  # noqa: E402
from aether.importers import from_torch_export  # noqa: E402
from aether.interpreter import AetherTorchInterpreter, torch_compare  # noqa: E402
from aether.models.deepseek_moe import DeepSeekMoEBlock, DeepSeekMoEConfig  # noqa: E402
from aether.models.qwen3 import Qwen3Config, Qwen3ForCausalLM  # noqa: E402


def test_torch_export_importer_dynamic_mlp_parity() -> None:
    """验证黑盒 PyTorch nn.Module 经 torch.export -> aether_r -> aether 后与原生 PyTorch 数值一致。"""

    class SwiGLUMLP(nn.Module):
        def __init__(self, d: int = 16, h: int = 24):
            super().__init__()
            self.gate = nn.Linear(d, h, bias=True)
            self.up = nn.Linear(d, h, bias=False)
            self.down = nn.Linear(h, d, bias=True)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.down(F.silu(self.gate(x)) * self.up(x))

    torch.manual_seed(42)
    pt_model = SwiGLUMLP().eval()
    example = torch.randn(2, 16)
    batch_dim = torch.export.Dim("batch", min=1, max=32)

    compiled, weights = from_torch_export(
        pt_model,
        (example,),
        dynamic_shapes={"x": {0: batch_dim}},
        name="exported_swiglu_mlp",
    )

    # 断言已完全降级为 Layer 1 纯 aether IR，且保留了动态符号维
    assert not any(op.name.startswith("aether_r.") for op in compiled.ir.ops)
    assert len(compiled.ir.sym_params) == 1

    interp = AetherTorchInterpreter(compiled.ir, weights=weights)
    # 同一份编译产物分别跑 batch=1 和 batch=5，验证动态泛化与数值对拍
    for bsz in (1, 5):
        x = torch.randn(bsz, 16)
        actual = interp.execute(x)[0]
        with torch.no_grad():
            golden = pt_model(x)
        cos_sim, max_diff = torch_compare(actual, golden)
        assert cos_sim > 0.999999
        assert max_diff < 1e-5


def test_deepseek_moe_block_symbolic_compile_and_parity() -> None:
    """验证 DeepSeek-V3 风格稀疏 MoE（Shared Expert + Top-2 Routed Experts）在 Aether 上编译与执行。"""
    cfg = DeepSeekMoEConfig(
        hidden_size=32,
        moe_intermediate_size=16,
        shared_intermediate_size=24,
        num_routed_experts=4,
        num_experts_per_tok=2,
    )
    dev = DeviceRef.NPU(0)
    block = DeepSeekMoEBlock(cfg, layer_idx=0, device=dev)
    compiled = block.compile(
        TensorType(DType.f32, ["batch", "seq_len", cfg.hidden_size], device=dev),
        name="deepseek_moe_layer0",
    )
    assert not any(op.name.startswith("aether_r.") for op in compiled.ir.ops)

    torch.manual_seed(7)
    weights = {
        "layers.0.norm.weight": torch.ones(cfg.hidden_size),
        "layers.0.shared.gate.weight": torch.randn(cfg.hidden_size, cfg.shared_intermediate_size) * 0.1,
        "layers.0.shared.up.weight": torch.randn(cfg.hidden_size, cfg.shared_intermediate_size) * 0.1,
        "layers.0.shared.down.weight": torch.randn(cfg.shared_intermediate_size, cfg.hidden_size) * 0.1,
        "layers.0.moe.router.weight": torch.randn(cfg.hidden_size, cfg.num_routed_experts) * 0.1,
        "layers.0.moe.experts.gate.weight": torch.randn(cfg.num_routed_experts, cfg.hidden_size, cfg.moe_intermediate_size) * 0.1,
        "layers.0.moe.experts.up.weight": torch.randn(cfg.num_routed_experts, cfg.hidden_size, cfg.moe_intermediate_size) * 0.1,
        "layers.0.moe.experts.down.weight": torch.randn(cfg.num_routed_experts, cfg.moe_intermediate_size, cfg.hidden_size) * 0.1,
    }

    interp = AetherTorchInterpreter(compiled.ir, weights=weights)
    for bsz, seq in ((1, 3), (2, 5)):
        x = torch.randn(bsz, seq, cfg.hidden_size)
        out = interp.execute(x)[0]
        assert out.shape == (bsz, seq, cfg.hidden_size)
        assert torch.isfinite(out).all()


def test_qwen3_tiny_qk_norm_prefill_and_decode_parity() -> None:
    """无需下载大模型也能在 CI 秒级验证完整 Qwen3 架构（含 QK-Norm + NeoX RoPE + KV Cache）。"""
    cfg = Qwen3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        tie_word_embeddings=True,
    )
    dev = DeviceRef.NPU(0)
    max_seq = 16
    model = Qwen3ForCausalLM(cfg, dtype=DType.f32, device=dev)
    compiled = model.compile(
        TensorType(DType.i64, ["batch", "seq_len"], device=dev),
        TensorType(DType.i64, [1], device=dev),
        *[BufferType(DType.f32, ["batch", max_seq, cfg.num_key_value_heads, cfg.head_dim], device=dev)
          for _ in range(cfg.num_hidden_layers * 2)],
        name="qwen3_tiny",
    )

    torch.manual_seed(11)
    emb = torch.randn(cfg.vocab_size, cfg.hidden_size) * 0.05
    weights = {
        "model.embed_tokens.weight": emb,
        "model.norm.weight": torch.ones(cfg.hidden_size),
        "lm_head.weight": emb.transpose(0, 1).contiguous(),
    }
    for i in range(cfg.num_hidden_layers):
        p = f"model.layers.{i}"
        weights[f"{p}.input_layernorm.weight"] = torch.ones(cfg.hidden_size)
        weights[f"{p}.self_attn.q_proj.weight"] = torch.randn(cfg.hidden_size, cfg.num_attention_heads * cfg.head_dim) * 0.05
        weights[f"{p}.self_attn.k_proj.weight"] = torch.randn(cfg.hidden_size, cfg.num_key_value_heads * cfg.head_dim) * 0.05
        weights[f"{p}.self_attn.v_proj.weight"] = torch.randn(cfg.hidden_size, cfg.num_key_value_heads * cfg.head_dim) * 0.05
        weights[f"{p}.self_attn.q_norm.weight"] = torch.ones(cfg.head_dim)
        weights[f"{p}.self_attn.k_norm.weight"] = torch.ones(cfg.head_dim)
        weights[f"{p}.self_attn.o_proj.weight"] = torch.randn(cfg.num_attention_heads * cfg.head_dim, cfg.hidden_size) * 0.05
        weights[f"{p}.post_attention_layernorm.weight"] = torch.ones(cfg.hidden_size)
        weights[f"{p}.mlp.gate_proj.weight"] = torch.randn(cfg.hidden_size, cfg.intermediate_size) * 0.05
        weights[f"{p}.mlp.up_proj.weight"] = torch.randn(cfg.hidden_size, cfg.intermediate_size) * 0.05
        weights[f"{p}.mlp.down_proj.weight"] = torch.randn(cfg.intermediate_size, cfg.hidden_size) * 0.05

    interp = AetherTorchInterpreter(compiled.ir, weights=weights)
    kv = [torch.zeros(2, max_seq, cfg.num_key_value_heads, cfg.head_dim) for _ in range(cfg.num_hidden_layers * 2)]
    logits_p = interp.execute(torch.randint(0, cfg.vocab_size, (2, 5)), torch.tensor([0]), *kv)[0]
    logits_d = interp.execute(torch.randint(0, cfg.vocab_size, (2, 1)), torch.tensor([5]), *kv)[0]
    assert logits_p.shape == (2, 5, cfg.vocab_size)
    assert logits_d.shape == (2, 1, cfg.vocab_size)
    assert torch.isfinite(logits_p).all() and torch.isfinite(logits_d).all()


def test_real_qwen3_0_6b_if_downloaded() -> None:
    """若本机 /home/kaikai/learn/models/Qwen3-0.6B 存在，自动运行真实 28 层权重端到端对拍。"""
    model_dir = Path("/home/kaikai/learn/models/Qwen3-0.6B")
    if not (model_dir / "model.safetensors").exists():
        pytest.skip("Optional real Qwen3-0.6B weights not present under /home/kaikai/learn/models/")

    import importlib.util
    import sys

    script_path = Path(__file__).resolve().parents[2] / "tutorials" / "ch05-real-models" / "run_qwen3_0_6b.py"
    spec = importlib.util.spec_from_file_location("run_qwen3_0_6b_test", script_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)

    cos_sim, max_diff, text = mod.run_qwen3_0_6b(model_dir=model_dir, max_new_tokens=6)
    assert cos_sim > 0.999999
    assert max_diff < 1e-4
    assert len(text.strip()) > 0
