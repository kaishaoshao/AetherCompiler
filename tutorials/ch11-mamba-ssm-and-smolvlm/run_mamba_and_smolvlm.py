"""Chapter 11 实战：真实 Mamba-130M (O(1) 循环 State Buffer SSM) & SmolVLM-256M (SigLIP + PixelShuffle + 30L Llama3 VLM)。"""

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
from aether.models.granite_moe.custom_ops import granite_rope_gqa_reference
from aether.models.mamba import MambaConfig, MambaForCausalLM, load_mamba_weights
from aether.models.mamba.custom_ops import mamba_selective_scan_reference
from aether.models.smolvlm import (
    SmolVLMConfig,
    SmolVLMMultimodalDecoder,
    SmolVLMVisionProjector,
    load_smolvlm_weights,
)
from aether.models.whisper.custom_ops import whisper_mha_reference


def _rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(x.dtype) * w


def _ln(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor, eps: float) -> torch.Tensor:
    return F.layer_norm(x.float(), (x.shape[-1],), weight=w.float(), bias=b.float(), eps=eps).to(x.dtype)


def run_mamba_130m_demo(
    model_dir: str | Path = "/home/kaikai/learn/models/mamba-130m-hf",
    prompt: str = "The capital of France is",
    max_new_tokens: int = 6,
) -> tuple[str, float, float, int]:
    from tokenizers import Tokenizer

    root = Path(model_dir)
    cfg = MambaConfig.from_hf_json(root)
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    dev = DeviceRef.NPU(0)

    t0 = time.perf_counter()
    # 24 层 O(1) 恒定循环状态 Buffer：每层 conv_state [B, 1536, 4] + ssm_state [B, 1536, 16]（与序列长度无关！）
    specs = [TensorType(DType.i64, ["batch", "seq_len"], device=dev)]
    for _ in range(cfg.num_hidden_layers):
        specs.append(BufferType(DType.f32, ["batch", cfg.intermediate_size, cfg.conv_kernel], device=dev))
        specs.append(BufferType(DType.f32, ["batch", cfg.intermediate_size, cfg.state_size], device=dev))

    compiled = MambaForCausalLM(cfg, dtype=DType.f32, device=dev).compile(*specs, name="mamba_130m_ssm")
    nat = compiled.export_native_mlir(run_pipeline=True, verify_roundtrip=True)
    assert "aether.mamba_selective_scan" in nat.mlir_text
    assert nat.bytecode[:4] == b"ML\xefR"
    print(
        f"[Mamba-130M Native MLIR-19] 24L SSM: {len(compiled.ir.ops)} ops, "
        f".aetherbc={len(nat.bytecode)/1024:.1f} KB, digest={nat.content_digest[:16]}... "
        f"({(time.perf_counter()-t0)*1000:.1f} ms)"
    )

    reg = load_mamba_weights(root, dtype=torch.float32, device="cpu")
    reg.verify_against_ir(compiled.ir)
    w = reg.as_dict()

    # 初始化两套独立 O(1) 状态缓存
    a_states: list[torch.Tensor] = []
    g_conv: list[torch.Tensor] = []
    g_ssm: list[torch.Tensor] = []
    for _ in range(cfg.num_hidden_layers):
        cs = torch.zeros(1, cfg.intermediate_size, cfg.conv_kernel, dtype=torch.float32)
        ss = torch.zeros(1, cfg.intermediate_size, cfg.state_size, dtype=torch.float32)
        a_states.extend([cs, ss])
        g_conv.append(torch.zeros_like(cs))
        g_ssm.append(torch.zeros_like(ss))

    def golden_step(ids_t: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            x = F.embedding(ids_t, w["backbone.embeddings.weight"])
            for i in range(cfg.num_hidden_layers):
                p = f"backbone.layers.{i}"
                h = _rms_norm(x, w[f"{p}.norm.weight"], cfg.layer_norm_epsilon)
                y = mamba_selective_scan_reference(
                    h,
                    w[f"{p}.mixer.in_proj.weight"],
                    w[f"{p}.mixer.conv1d.weight"],
                    w[f"{p}.mixer.conv1d.bias"],
                    w[f"{p}.mixer.x_proj.weight"],
                    w[f"{p}.mixer.dt_proj.weight"],
                    w[f"{p}.mixer.dt_proj.bias"],
                    w[f"{p}.mixer.A_log"],
                    w[f"{p}.mixer.D"],
                    w[f"{p}.mixer.out_proj.weight"],
                    g_conv[i],
                    g_ssm[i],
                    d_inner=cfg.intermediate_size,
                    d_state=cfg.state_size,
                    dt_rank=cfg.time_step_rank,
                    d_conv=cfg.conv_kernel,
                )
                x = x + y
            return _rms_norm(x, w["backbone.norm_f.weight"], cfg.layer_norm_epsilon) @ w["lm_head.weight"]

    interp = AetherTorchInterpreter(compiled.ir, w)
    prompt_ids = tok.encode(prompt).ids
    ids_t = torch.tensor([prompt_ids], dtype=torch.long)

    # Prefill 对拍
    a_prefill = interp.execute(ids_t, *a_states)[0]
    g_prefill = golden_step(ids_t)
    p_cos, p_diff = torch_compare(a_prefill, g_prefill)
    print(f"[Mamba-130M Prefill] Cosine Sim={p_cos:.6f}, Max Abs Diff={p_diff:.2e}")

    # O(1) Decode 生成 + Step 0 对拍
    next_id = int(a_prefill[0, -1].argmax().item())
    gen = [next_id]
    d_cos, d_diff = 1.0, 0.0
    for step in range(max_new_tokens - 1):
        st = torch.tensor([[next_id]], dtype=torch.long)
        a_step = interp.execute(st, *a_states)[0]
        if step == 0:
            g_step = golden_step(st)
            d_cos, d_diff = torch_compare(a_step, g_step)
            print(f"[Mamba-130M Decode 0] Cosine Sim={d_cos:.6f}, Max Abs Diff={d_diff:.2e}")
        next_id = int(a_step[0, -1].argmax().item())
        gen.append(next_id)

    text = tok.decode(gen)
    print(f"[Mamba-130M Generate] {prompt!r} -> {text!r}")
    assert p_cos > 0.999999 and p_diff < 2e-4
    assert d_cos > 0.999999 and d_diff < 2e-4
    return text, p_cos, d_cos, len(nat.bytecode)


def run_smolvlm_256m_demo(
    model_dir: str | Path = "/home/kaikai/learn/models/SmolVLM-256M-Instruct",
    max_seq_len: int = 128,
) -> tuple[float, float, int, int]:
    root = Path(model_dir)
    cfg = SmolVLMConfig.from_hf_json(root)
    dev = DeviceRef.NPU(0)

    t0 = time.perf_counter()
    # 1. 编译 SigLIP Vision Encoder + 4x4 Pixel-Shuffle Projector -> 原生 C++ MLIR-19 .aetherbc
    vis_compiled = SmolVLMVisionProjector(cfg, dtype=DType.f32, device=dev).compile(
        TensorType(DType.f32, ["batch", 3, cfg.vision_image_size, cfg.vision_image_size], device=dev),
        name="smolvlm_vision_projector",
    )
    vis_nat = vis_compiled.export_native_mlir(run_pipeline=True, verify_roundtrip=True)

    # 2. 编译 30 层跨模态图文拼接 Decoder -> 原生 C++ MLIR-19 .aetherbc
    dec_specs = [
        TensorType(DType.i64, ["batch", "prefix_len"], device=dev),
        TensorType(DType.f32, ["batch", cfg.num_image_tokens, cfg.text_hidden_size], device=dev),
        TensorType(DType.i64, ["batch", "suffix_len"], device=dev),
        TensorType(DType.i64, [], device=dev),
    ]
    for _ in range(cfg.text_num_layers):
        kv = BufferType(DType.f32, ["batch", max_seq_len, cfg.text_num_kv_heads, cfg.text_head_dim], device=dev)
        dec_specs.extend([kv, kv])
    dec_compiled = SmolVLMMultimodalDecoder(cfg, dtype=DType.f32, device=dev).compile(
        *dec_specs, name="smolvlm_multimodal_decoder"
    )
    dec_nat = dec_compiled.export_native_mlir(run_pipeline=True, verify_roundtrip=True)
    assert vis_nat.bytecode[:4] == b"ML\xefR" and dec_nat.bytecode[:4] == b"ML\xefR"
    print(
        f"[SmolVLM-256M Native MLIR-19] Vision(.aetherbc={len(vis_nat.bytecode)/1024:.1f} KB, {len(vis_compiled.ir.ops)} ops) + "
        f"Decoder(.aetherbc={len(dec_nat.bytecode)/1024:.1f} KB, {len(dec_compiled.ir.ops)} ops) "
        f"in {(time.perf_counter()-t0)*1000:.1f} ms"
    )

    # 3. 加载全部 471 个真实 SafeTensors 权重并对双图做契约校验
    reg = load_smolvlm_weights(root, dtype=torch.float32, device="cpu")
    reg.verify_against_ir(vis_compiled.ir)
    reg.verify_against_ir(dec_compiled.ir)
    w = reg.as_dict()

    torch.manual_seed(0)
    pixels = torch.randn(1, 3, cfg.vision_image_size, cfg.vision_image_size, dtype=torch.float32) * 0.2
    prefix_ids = torch.tensor([[1, 200, 300]], dtype=torch.long)
    suffix_ids = torch.tensor([[400, 500, 600, 700]], dtype=torch.long)

    vis_interp = AetherTorchInterpreter(vis_compiled.ir, w)
    img_embeds = vis_interp.execute(pixels)[0]

    # Vision + Pixel-Shuffle Golden
    with torch.no_grad():
        vh = F.conv2d(
            pixels,
            w["model.vision_model.embeddings.patch_embedding.weight"],
            w["model.vision_model.embeddings.patch_embedding.bias"],
            stride=cfg.vision_patch_size,
        )
        vx = vh.reshape(1, cfg.vision_hidden_size, cfg.vision_num_patches).transpose(1, 2) + w["model.vision_model.embeddings.position_embedding.weight"]
        vhd = cfg.vision_hidden_size // cfg.vision_num_heads
        for i in range(cfg.vision_num_layers):
            p = f"model.vision_model.encoder.layers.{i}"
            h1 = _ln(vx, w[f"{p}.layer_norm1.weight"], w[f"{p}.layer_norm1.bias"], cfg.vision_ln_eps)
            q = h1 @ w[f"{p}.self_attn.q_proj.weight"] + w[f"{p}.self_attn.q_proj.bias"]
            k = h1 @ w[f"{p}.self_attn.k_proj.weight"] + w[f"{p}.self_attn.k_proj.bias"]
            v = h1 @ w[f"{p}.self_attn.v_proj.weight"] + w[f"{p}.self_attn.v_proj.bias"]
            a = whisper_mha_reference(q, k, v, num_heads=cfg.vision_num_heads, head_dim=vhd, is_causal=False)
            vx = vx + (a @ w[f"{p}.self_attn.out_proj.weight"] + w[f"{p}.self_attn.out_proj.bias"])
            h2 = _ln(vx, w[f"{p}.layer_norm2.weight"], w[f"{p}.layer_norm2.bias"], cfg.vision_ln_eps)
            ff = F.gelu(h2 @ w[f"{p}.mlp.fc1.weight"] + w[f"{p}.mlp.fc1.bias"], approximate="tanh")
            vx = vx + (ff @ w[f"{p}.mlp.fc2.weight"] + w[f"{p}.mlp.fc2.bias"])
        vx = _ln(vx, w["model.vision_model.post_layernorm.weight"], w["model.vision_model.post_layernorm.bias"], cfg.vision_ln_eps)
        g, sf, d = cfg.vision_grid, cfg.scale_factor, cfg.vision_hidden_size
        vx = vx.reshape(1, g, g, d).reshape(1, g, g // sf, d * sf).permute(0, 2, 1, 3)
        vx = vx.reshape(1, g // sf, g // sf, d * sf * sf).permute(0, 2, 1, 3).reshape(1, cfg.num_image_tokens, cfg.connector_in_dim)
        g_img_embeds = vx @ w["model.connector.modality_projection.proj.weight"]

    v_cos, v_diff = torch_compare(img_embeds, g_img_embeds)
    print(f"[SmolVLM Vision+PixelShuffle] shape={tuple(img_embeds.shape)} | Cosine Sim={v_cos:.6f}, Max Abs Diff={v_diff:.2e}")

    # 30L Multimodal Decoder 执行 + Golden 对拍
    a_caches = [
        torch.zeros(1, max_seq_len, cfg.text_num_kv_heads, cfg.text_head_dim, dtype=torch.float32)
        for _ in range(2 * cfg.text_num_layers)
    ]
    g_k = [torch.zeros_like(a_caches[0]) for _ in range(cfg.text_num_layers)]
    g_v = [torch.zeros_like(a_caches[0]) for _ in range(cfg.text_num_layers)]

    dec_interp = AetherTorchInterpreter(dec_compiled.ir, w)
    a_logits = dec_interp.execute(prefix_ids, img_embeds, suffix_ids, torch.tensor(0, dtype=torch.long), *a_caches)[0]

    with torch.no_grad():
        dx = torch.cat([
            F.embedding(prefix_ids, w["model.text_model.embed_tokens.weight"]),
            g_img_embeds,
            F.embedding(suffix_ids, w["model.text_model.embed_tokens.weight"]),
        ], dim=1)
        scale = 1.0 / math.sqrt(cfg.text_head_dim)
        for i in range(cfg.text_num_layers):
            p = f"model.text_model.layers.{i}"
            h = _rms_norm(dx, w[f"{p}.input_layernorm.weight"], cfg.text_rms_norm_eps)
            attn = granite_rope_gqa_reference(
                h @ w[f"{p}.self_attn.q_proj.weight"],
                h @ w[f"{p}.self_attn.k_proj.weight"],
                h @ w[f"{p}.self_attn.v_proj.weight"],
                g_k[i], g_v[i], torch.tensor(0, dtype=torch.long),
                num_heads=cfg.text_num_heads, num_kv_heads=cfg.text_num_kv_heads,
                head_dim=cfg.text_head_dim, rope_theta=cfg.text_rope_theta, attention_multiplier=scale,
            )
            dx = dx + (attn @ w[f"{p}.self_attn.o_proj.weight"])
            h2 = _rms_norm(dx, w[f"{p}.post_attention_layernorm.weight"], cfg.text_rms_norm_eps)
            dx = dx + (F.silu(h2 @ w[f"{p}.mlp.gate_proj.weight"]) * (h2 @ w[f"{p}.mlp.up_proj.weight"])) @ w[f"{p}.mlp.down_proj.weight"]
        g_logits = _rms_norm(dx, w["model.text_model.norm.weight"], cfg.text_rms_norm_eps) @ w["lm_head.weight"]

    d_cos, d_diff = torch_compare(a_logits, g_logits)
    print(f"[SmolVLM 30L Multimodal Decoder] shape={tuple(a_logits.shape)} | Cosine Sim={d_cos:.6f}, Max Abs Diff={d_diff:.2e}")
    assert v_cos > 0.999999 and v_diff < 1e-5
    assert d_cos > 0.999999 and d_diff < 1e-5
    return v_cos, d_cos, len(vis_nat.bytecode), len(dec_nat.bytecode)


if __name__ == "__main__":
    run_mamba_130m_demo()
    run_smolvlm_256m_demo()
