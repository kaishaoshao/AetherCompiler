"""Chapter 08 实战：真实 FP8 (Qwen3-0.6B-FP8) & W4A16 AWQ INT4 (Qwen2.5-0.5B-Instruct-AWQ)
+ 原生 C++ MLIR-19 `.aetherbc` 统一导出与精度对拍。
"""

from __future__ import annotations

import math
import os
from pathlib import Path
import time

os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")

import torch
import torch.nn.functional as F

from aether.dtype import DType, DeviceRef
from aether.graph import BufferType, TensorType
from aether.interpreter import AetherTorchInterpreter, torch_compare
from aether.interpreter.torch_backend import dequantize_reference
from aether.models.granite_moe.custom_ops import granite_rope_gqa_reference
from aether.models.qwen2_awq import Qwen2AWQConfig, Qwen2AWQForCausalLM, load_qwen2_awq_weights
from aether.models.qwen3 import Qwen3Config, Qwen3ForCausalLM, load_qwen3_weights
from aether.models.qwen3.custom_ops import qwen3_qk_norm_rope_gqa_reference


def _rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(x.dtype) * w


def _fp8_lin(x: torch.Tensor, w: dict[str, torch.Tensor], name: str, bs: tuple[int, int]) -> torch.Tensor:
    wd = dequantize_reference(
        w[name], w[f"{name}_scale_inv"], None, scheme="fp8_block", bits=8, group_shape=list(bs)
    )
    return x @ wd.transpose(0, 1)


def _awq_lin(x: torch.Tensor, w: dict[str, torch.Tensor], prefix: str, g: int, has_bias: bool) -> torch.Tensor:
    wd = dequantize_reference(
        w[f"{prefix}.qweight"], w[f"{prefix}.scales"], w[f"{prefix}.qzeros"],
        scheme="awq_int4", bits=4, group_shape=[g],
    )
    y = x @ wd
    return y + w[f"{prefix}.bias"] if has_bias else y


def run_qwen3_fp8_demo(
    model_dir: str | Path = "/home/kaikai/learn/models/Qwen3-0.6B-FP8",
    prompt: str = "The capital of France is",
    max_new_tokens: int = 6,
    max_seq_len: int = 64,
) -> tuple[str, float, int]:
    from tokenizers import Tokenizer

    root = Path(model_dir)
    cfg = Qwen3Config.from_hf_json(root)
    assert cfg.quant_method == "fp8"
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    dev = DeviceRef.NPU(0)

    t0 = time.perf_counter()
    specs = [
        TensorType(DType.i64, ["batch", "seq_len"], device=dev),
        TensorType(DType.i64, [], device=dev),
    ]
    for _ in range(cfg.num_hidden_layers):
        kv = BufferType(DType.f32, ["batch", max_seq_len, cfg.num_key_value_heads, cfg.head_dim], device=dev)
        specs.extend([kv, kv])
    compiled = Qwen3ForCausalLM(cfg, dtype=DType.f32, device=dev).compile(*specs, name="qwen3_0_6b_fp8")
    native = compiled.export_native_mlir(run_pipeline=True, verify_roundtrip=True)
    assert "aether.quant.dequantize" in native.mlir_text
    assert "f8E4M3FN" in native.mlir_text
    assert native.bytecode[:4] == b"ML\xefR"
    print(
        f"[FP8 Native MLIR-19] Qwen3-0.6B-FP8: {len(compiled.ir.ops)} ops, "
        f".aetherbc={len(native.bytecode)/1024:.1f} KB, digest={native.content_digest[:16]}... "
        f"({(time.perf_counter()-t0)*1000:.1f} ms)"
    )

    reg = load_qwen3_weights(root, cfg, dtype=torch.float32, device="cpu")
    reg.verify_against_ir(compiled.ir)
    w = reg.as_dict()

    a_caches = [
        torch.zeros(1, max_seq_len, cfg.num_key_value_heads, cfg.head_dim, dtype=torch.float32)
        for _ in range(2 * cfg.num_hidden_layers)
    ]
    g_k = [torch.zeros_like(a_caches[0]) for _ in range(cfg.num_hidden_layers)]
    g_v = [torch.zeros_like(a_caches[0]) for _ in range(cfg.num_hidden_layers)]

    interp = AetherTorchInterpreter(compiled.ir, w)
    prompt_ids = tok.encode(prompt).ids
    ids_t = torch.tensor([prompt_ids], dtype=torch.long)

    # Prefill + Golden
    a_logits = interp.execute(ids_t, torch.tensor(0, dtype=torch.long), *a_caches)[0]
    with torch.no_grad():
        x = F.embedding(ids_t, w["model.embed_tokens.weight"])
        for i in range(cfg.num_hidden_layers):
            p = f"model.layers.{i}"
            h = _rms_norm(x, w[f"{p}.input_layernorm.weight"], cfg.rms_norm_eps)
            q = _fp8_lin(h, w, f"{p}.self_attn.q_proj.weight", cfg.weight_block_size)
            k = _fp8_lin(h, w, f"{p}.self_attn.k_proj.weight", cfg.weight_block_size)
            v = _fp8_lin(h, w, f"{p}.self_attn.v_proj.weight", cfg.weight_block_size)
            attn = qwen3_qk_norm_rope_gqa_reference(
                q, k, v, w[f"{p}.self_attn.q_norm.weight"], w[f"{p}.self_attn.k_norm.weight"],
                g_k[i], g_v[i], torch.tensor(0, dtype=torch.long),
                num_heads=cfg.num_attention_heads, num_kv_heads=cfg.num_key_value_heads,
                head_dim=cfg.head_dim, rms_norm_eps=cfg.rms_norm_eps, rope_theta=cfg.rope_theta,
            )
            x = x + _fp8_lin(attn, w, f"{p}.self_attn.o_proj.weight", cfg.weight_block_size)
            h2 = _rms_norm(x, w[f"{p}.post_attention_layernorm.weight"], cfg.rms_norm_eps)
            gate = F.silu(_fp8_lin(h2, w, f"{p}.mlp.gate_proj.weight", cfg.weight_block_size))
            up = _fp8_lin(h2, w, f"{p}.mlp.up_proj.weight", cfg.weight_block_size)
            x = x + _fp8_lin(gate * up, w, f"{p}.mlp.down_proj.weight", cfg.weight_block_size)
        g_logits = _rms_norm(x, w["model.norm.weight"], cfg.rms_norm_eps) @ w["lm_head.weight"]

    cos, diff = torch_compare(a_logits, g_logits)
    print(f"[FP8 Parity] Prefill Cosine Sim={cos:.6f}, Max Abs Diff={diff:.2e}")

    next_id = int(a_logits[0, -1].argmax().item())
    gen = [next_id]
    pos = len(prompt_ids)
    for _ in range(max_new_tokens - 1):
        step_logits = interp.execute(torch.tensor([[next_id]], dtype=torch.long), torch.tensor(pos, dtype=torch.long), *a_caches)[0]
        next_id = int(step_logits[0, -1].argmax().item())
        gen.append(next_id)
        pos += 1
    text = tok.decode(gen)
    print(f"[FP8 Generate] {prompt!r} -> {text!r}")
    assert cos > 0.999999 and diff < 1e-5
    return text, cos, len(native.bytecode)


def run_qwen2_awq_demo(
    model_dir: str | Path = "/home/kaikai/learn/models/Qwen2.5-0.5B-Instruct-AWQ",
    prompt: str = "The capital of France is",
    max_new_tokens: int = 6,
    max_seq_len: int = 64,
) -> tuple[str, float, int]:
    from tokenizers import Tokenizer

    root = Path(model_dir)
    cfg = Qwen2AWQConfig.from_hf_json(root)
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    dev = DeviceRef.NPU(0)

    t0 = time.perf_counter()
    specs = [
        TensorType(DType.i64, ["batch", "seq_len"], device=dev),
        TensorType(DType.i64, [], device=dev),
    ]
    for _ in range(cfg.num_hidden_layers):
        kv = BufferType(DType.f32, ["batch", max_seq_len, cfg.num_key_value_heads, cfg.head_dim], device=dev)
        specs.extend([kv, kv])
    compiled = Qwen2AWQForCausalLM(cfg, dtype=DType.f32, device=dev).compile(*specs, name="qwen2_5_0_5b_awq")
    native = compiled.export_native_mlir(run_pipeline=True, verify_roundtrip=True)
    assert "aether.quant.dequantize" in native.mlir_text
    assert 'scheme = "awq_int4"' in native.mlir_text
    assert native.bytecode[:4] == b"ML\xefR"
    print(
        f"[AWQ-INT4 Native MLIR-19] Qwen2.5-0.5B-AWQ: {len(compiled.ir.ops)} ops, "
        f".aetherbc={len(native.bytecode)/1024:.1f} KB, digest={native.content_digest[:16]}... "
        f"({(time.perf_counter()-t0)*1000:.1f} ms)"
    )

    reg = load_qwen2_awq_weights(root, dtype=torch.float32, device="cpu")
    reg.verify_against_ir(compiled.ir)
    w = reg.as_dict()

    a_caches = [
        torch.zeros(1, max_seq_len, cfg.num_key_value_heads, cfg.head_dim, dtype=torch.float32)
        for _ in range(2 * cfg.num_hidden_layers)
    ]
    g_k = [torch.zeros_like(a_caches[0]) for _ in range(cfg.num_hidden_layers)]
    g_v = [torch.zeros_like(a_caches[0]) for _ in range(cfg.num_hidden_layers)]

    interp = AetherTorchInterpreter(compiled.ir, w)
    prompt_ids = tok.encode(prompt).ids
    ids_t = torch.tensor([prompt_ids], dtype=torch.long)

    a_logits = interp.execute(ids_t, torch.tensor(0, dtype=torch.long), *a_caches)[0]
    with torch.no_grad():
        x = F.embedding(ids_t, w["model.embed_tokens.weight"])
        scale = 1.0 / math.sqrt(cfg.head_dim)
        for i in range(cfg.num_hidden_layers):
            p = f"model.layers.{i}"
            h = _rms_norm(x, w[f"{p}.input_layernorm.weight"], cfg.rms_norm_eps)
            q = _awq_lin(h, w, f"{p}.self_attn.q_proj", cfg.group_size, True)
            k = _awq_lin(h, w, f"{p}.self_attn.k_proj", cfg.group_size, True)
            v = _awq_lin(h, w, f"{p}.self_attn.v_proj", cfg.group_size, True)
            attn = granite_rope_gqa_reference(
                q, k, v, g_k[i], g_v[i], torch.tensor(0, dtype=torch.long),
                num_heads=cfg.num_attention_heads, num_kv_heads=cfg.num_key_value_heads,
                head_dim=cfg.head_dim, rope_theta=cfg.rope_theta, attention_multiplier=scale,
            )
            x = x + _awq_lin(attn, w, f"{p}.self_attn.o_proj", cfg.group_size, False)
            h2 = _rms_norm(x, w[f"{p}.post_attention_layernorm.weight"], cfg.rms_norm_eps)
            gate = F.silu(_awq_lin(h2, w, f"{p}.mlp.gate_proj", cfg.group_size, False))
            up = _awq_lin(h2, w, f"{p}.mlp.up_proj", cfg.group_size, False)
            x = x + _awq_lin(gate * up, w, f"{p}.mlp.down_proj", cfg.group_size, False)
        g_logits = _rms_norm(x, w["model.norm.weight"], cfg.rms_norm_eps) @ w["lm_head.weight"]

    cos, diff = torch_compare(a_logits, g_logits)
    print(f"[AWQ-INT4 Parity] Prefill Cosine Sim={cos:.6f}, Max Abs Diff={diff:.2e}")

    next_id = int(a_logits[0, -1].argmax().item())
    gen = [next_id]
    pos = len(prompt_ids)
    for _ in range(max_new_tokens - 1):
        step_logits = interp.execute(torch.tensor([[next_id]], dtype=torch.long), torch.tensor(pos, dtype=torch.long), *a_caches)[0]
        next_id = int(step_logits[0, -1].argmax().item())
        gen.append(next_id)
        pos += 1
    text = tok.decode(gen)
    print(f"[AWQ-INT4 Generate] {prompt!r} -> {text!r}")
    assert cos > 0.999999 and diff < 1e-5
    return text, cos, len(native.bytecode)


if __name__ == "__main__":
    run_qwen3_fp8_demo()
    run_qwen2_awq_demo()
