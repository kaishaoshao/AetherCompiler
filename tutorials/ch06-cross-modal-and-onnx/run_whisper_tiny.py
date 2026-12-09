"""Chapter 06 真实跨模态语音模型实战：openai/whisper-tiny (Encoder + Decoder 双图协同 + Cross-Attention)。

验证非 LLM 核心算子：
  - Conv1d (音频 Mel 频谱下采样) + GELU + LayerNorm + Bias 广播
  - 双符号维度 Cross-Attention (Decoder dec_len 关注 Encoder enc_len)
  - 真实 SafeTensors 权重与独立纯 PyTorch Golden 精度对拍 (CosSim = 1.000000)
"""

from __future__ import annotations

import os
from pathlib import Path
import time

os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")

import torch
import torch.nn.functional as F

from aether.dtype import DType, DeviceRef
from aether.graph import TensorType
from aether.interpreter import AetherTorchInterpreter, torch_compare
from aether.models.whisper import WhisperConfig, WhisperDecoder, WhisperEncoder, load_whisper_weights
from aether.models.whisper.custom_ops import whisper_mha_reference


def _ln(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return F.layer_norm(x.float(), (x.shape[-1],), weight=w.float(), bias=b.float(), eps=1e-5).to(x.dtype)


def run_whisper_pytorch_golden(
    cfg: WhisperConfig,
    weights: dict[str, torch.Tensor],
    mel: torch.Tensor,
    dec_ids: torch.Tensor,
    pos_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    with torch.no_grad():
        # Encoder Golden
        h = F.gelu(F.conv1d(mel, weights["model.encoder.conv1.weight"], weights["model.encoder.conv1.bias"], stride=1, padding=1))
        h = F.gelu(F.conv1d(h, weights["model.encoder.conv2.weight"], weights["model.encoder.conv2.bias"], stride=2, padding=1))
        h = h.transpose(1, 2) + weights["model.encoder.embed_positions.weight"]
        for i in range(cfg.encoder_layers):
            p = f"model.encoder.layers.{i}"
            x = _ln(h, weights[f"{p}.self_attn_layer_norm.weight"], weights[f"{p}.self_attn_layer_norm.bias"])
            q = x @ weights[f"{p}.self_attn.q_proj.weight"] + weights[f"{p}.self_attn.q_proj.bias"]
            k = x @ weights[f"{p}.self_attn.k_proj.weight"]
            v = x @ weights[f"{p}.self_attn.v_proj.weight"] + weights[f"{p}.self_attn.v_proj.bias"]
            a = whisper_mha_reference(q, k, v, num_heads=cfg.encoder_attention_heads, head_dim=cfg.head_dim, is_causal=False)
            h = h + (a @ weights[f"{p}.self_attn.out_proj.weight"] + weights[f"{p}.self_attn.out_proj.bias"])
            x2 = _ln(h, weights[f"{p}.final_layer_norm.weight"], weights[f"{p}.final_layer_norm.bias"])
            h = h + (F.gelu(x2 @ weights[f"{p}.fc1.weight"] + weights[f"{p}.fc1.bias"]) @ weights[f"{p}.fc2.weight"] + weights[f"{p}.fc2.bias"])
        enc_out = _ln(h, weights["model.encoder.layer_norm.weight"], weights["model.encoder.layer_norm.bias"])

        # Decoder Golden
        d = F.embedding(dec_ids, weights["model.decoder.embed_tokens.weight"]) + F.embedding(pos_ids, weights["model.decoder.embed_positions.weight"])
        for i in range(cfg.decoder_layers):
            p = f"model.decoder.layers.{i}"
            x = _ln(d, weights[f"{p}.self_attn_layer_norm.weight"], weights[f"{p}.self_attn_layer_norm.bias"])
            sq = x @ weights[f"{p}.self_attn.q_proj.weight"] + weights[f"{p}.self_attn.q_proj.bias"]
            sk = x @ weights[f"{p}.self_attn.k_proj.weight"]
            sv = x @ weights[f"{p}.self_attn.v_proj.weight"] + weights[f"{p}.self_attn.v_proj.bias"]
            sa = whisper_mha_reference(sq, sk, sv, num_heads=cfg.decoder_attention_heads, head_dim=cfg.head_dim, is_causal=True)
            d = d + (sa @ weights[f"{p}.self_attn.out_proj.weight"] + weights[f"{p}.self_attn.out_proj.bias"])

            xc = _ln(d, weights[f"{p}.encoder_attn_layer_norm.weight"], weights[f"{p}.encoder_attn_layer_norm.bias"])
            cq = xc @ weights[f"{p}.encoder_attn.q_proj.weight"] + weights[f"{p}.encoder_attn.q_proj.bias"]
            ck = enc_out @ weights[f"{p}.encoder_attn.k_proj.weight"]
            cv = enc_out @ weights[f"{p}.encoder_attn.v_proj.weight"] + weights[f"{p}.encoder_attn.v_proj.bias"]
            ca = whisper_mha_reference(cq, ck, cv, num_heads=cfg.decoder_attention_heads, head_dim=cfg.head_dim, is_causal=False)
            d = d + (ca @ weights[f"{p}.encoder_attn.out_proj.weight"] + weights[f"{p}.encoder_attn.out_proj.bias"])

            xf = _ln(d, weights[f"{p}.final_layer_norm.weight"], weights[f"{p}.final_layer_norm.bias"])
            d = d + (F.gelu(xf @ weights[f"{p}.fc1.weight"] + weights[f"{p}.fc1.bias"]) @ weights[f"{p}.fc2.weight"] + weights[f"{p}.fc2.bias"])

        dec_logits = _ln(d, weights["model.decoder.layer_norm.weight"], weights["model.decoder.layer_norm.bias"]) @ weights["proj_out.weight"]
        return enc_out, dec_logits


def run_whisper_tiny_demo(model_dir: str | Path = "/home/kaikai/learn/models/whisper-tiny") -> tuple[float, float]:
    root = Path(model_dir)
    cfg = WhisperConfig.from_hf_json(root)
    dev = DeviceRef.NPU(0)

    t0 = time.perf_counter()
    # 1. 编译双图：Audio Encoder ([batch, 80, 3000]) & Text Decoder (双符号 dec_len vs enc_len！)
    enc_compiled = WhisperEncoder(cfg, device=dev).compile(
        TensorType(DType.f32, ["batch", cfg.num_mel_bins, cfg.max_source_positions * 2], device=dev),
        name="whisper_tiny_encoder",
    )
    dec_compiled = WhisperDecoder(cfg, device=dev).compile(
        TensorType(DType.i64, ["batch", "dec_len"], device=dev),
        TensorType(DType.i64, ["batch", "dec_len"], device=dev),
        TensorType(DType.f32, ["batch", "enc_len", cfg.d_model], device=dev),
        name="whisper_tiny_decoder",
    )
    compile_ms = (time.perf_counter() - t0) * 1000.0

    # 2. 加载真实 SafeTensors 权重并对双图执行契约预校验
    reg = load_whisper_weights(root, dtype=torch.float32, device="cpu")
    reg.verify_against_ir(enc_compiled.ir)
    reg.verify_against_ir(dec_compiled.ir)
    print(f"[Compile] Whisper-tiny Encoder({len(enc_compiled.ir.ops)} ops) + Decoder({len(dec_compiled.ir.ops)} ops) in {compile_ms:.1f} ms")

    # 3. 构造标准 30 秒静音/低噪 Mel 频谱 [1, 80, 3000] 与 Whisper 起始提示词 (<|startoftranscript|><|en|><|transcribe|><|notimestamps|>)
    torch.manual_seed(0)
    mel = torch.randn(1, cfg.num_mel_bins, cfg.max_source_positions * 2, dtype=torch.float32) * 0.1
    dec_ids = torch.tensor([[50258, 50259, 50359, 50363]], dtype=torch.long)
    pos_ids = torch.tensor([[0, 1, 2, 3]], dtype=torch.long)

    enc_interp = AetherTorchInterpreter(enc_compiled.ir, reg.as_dict())
    dec_interp = AetherTorchInterpreter(dec_compiled.ir, reg.as_dict())

    enc_out = enc_interp.execute(mel)[0]
    dec_logits = dec_interp.execute(dec_ids, pos_ids, enc_out)[0]

    g_enc, g_dec = run_whisper_pytorch_golden(cfg, reg.as_dict(), mel, dec_ids, pos_ids)
    e_cos, e_diff = torch_compare(enc_out, g_enc)
    d_cos, d_diff = torch_compare(dec_logits, g_dec)
    print(f"[Parity] Whisper Encoder: Cosine Sim={e_cos:.6f}, Max Abs Diff={e_diff:.2e}")
    print(f"[Parity] Whisper Decoder: Cosine Sim={d_cos:.6f}, Max Abs Diff={d_diff:.2e}")
    assert e_cos > 0.999999 and e_diff < 1e-5
    assert d_cos > 0.999999 and d_diff < 1e-5
    return e_cos, d_cos


if __name__ == "__main__":
    run_whisper_tiny_demo()
