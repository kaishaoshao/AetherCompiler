"""Whisper Audio Encoder + Text Decoder (Conv1d + LayerNorm + GELU + Dual-Symbol Cross-Attention)."""

from __future__ import annotations

from aether.dtype import DType, DeviceRef
from aether.graph import TensorValue, Weight, ops
from aether.models.whisper.config import WhisperConfig
import aether.models.whisper.custom_ops  # noqa: F401
from aether.nn import Conv1d, Embedding, LayerNorm, Linear, Module


class WhisperEncoderLayer(Module):
    def __init__(self, cfg: WhisperConfig, idx: int, device: DeviceRef):
        p = f"model.encoder.layers.{idx}"
        self.cfg = cfg
        self.self_attn_ln = LayerNorm(cfg.d_model, f"{p}.self_attn_layer_norm.weight", f"{p}.self_attn_layer_norm.bias", device=device)
        # 注意：Whisper 的 k_proj 没有 bias！q/v/out_proj 有 bias
        self.q_proj = Linear(cfg.d_model, cfg.d_model, f"{p}.self_attn.q_proj.weight", f"{p}.self_attn.q_proj.bias", device=device)
        self.k_proj = Linear(cfg.d_model, cfg.d_model, f"{p}.self_attn.k_proj.weight", None, device=device)
        self.v_proj = Linear(cfg.d_model, cfg.d_model, f"{p}.self_attn.v_proj.weight", f"{p}.self_attn.v_proj.bias", device=device)
        self.out_proj = Linear(cfg.d_model, cfg.d_model, f"{p}.self_attn.out_proj.weight", f"{p}.self_attn.out_proj.bias", device=device)

        self.final_ln = LayerNorm(cfg.d_model, f"{p}.final_layer_norm.weight", f"{p}.final_layer_norm.bias", device=device)
        self.fc1 = Linear(cfg.d_model, cfg.encoder_ffn_dim, f"{p}.fc1.weight", f"{p}.fc1.bias", device=device)
        self.fc2 = Linear(cfg.encoder_ffn_dim, cfg.d_model, f"{p}.fc2.weight", f"{p}.fc2.bias", device=device)

    def forward(self, x: TensorValue) -> TensorValue:
        h = self.self_attn_ln(x)
        attn = ops.custom(
            "aether.whisper_mha",
            values=[self.q_proj(h), self.k_proj(h), self.v_proj(h)],
            out_types=[x.type],
            parameters={
                "num_heads": self.cfg.encoder_attention_heads,
                "head_dim": self.cfg.head_dim,
                "is_causal": False,
            },
        )[0]
        x = x + self.out_proj(attn)
        h2 = self.final_ln(x)
        return x + self.fc2(ops.gelu(self.fc1(h2)))


class WhisperEncoder(Module):
    """音频编码器：Conv1d -> GELU -> Conv1d(stride=2) -> GELU -> Transpose -> + PosEmb -> N 层 Transformer。"""

    def __init__(self, cfg: WhisperConfig, device: DeviceRef | None = None):
        dev = device or DeviceRef.NPU(0)
        self.cfg = cfg
        self.conv1 = Conv1d(
            cfg.num_mel_bins, cfg.d_model, 3,
            "model.encoder.conv1.weight", "model.encoder.conv1.bias",
            stride=1, padding=1, device=dev,
        )
        self.conv2 = Conv1d(
            cfg.d_model, cfg.d_model, 3,
            "model.encoder.conv2.weight", "model.encoder.conv2.bias",
            stride=2, padding=1, device=dev,
        )
        self.embed_positions = Weight(
            "model.encoder.embed_positions.weight", DType.f32, (cfg.max_source_positions, cfg.d_model), device=dev
        )
        self.layers = [WhisperEncoderLayer(cfg, i, dev) for i in range(cfg.encoder_layers)]
        self.layer_norm = LayerNorm(
            cfg.d_model, "model.encoder.layer_norm.weight", "model.encoder.layer_norm.bias", device=dev
        )

    def forward(self, mel_features: TensorValue) -> TensorValue:
        # mel_features: [batch, 80, 3000] -> Conv1d+Conv1d(s=2) -> [batch, 384, 1500]
        h = ops.gelu(self.conv1(mel_features))
        h = ops.gelu(self.conv2(h))
        # [batch, 384, 1500] -> [batch, 1500, 384] + [1500, 384] (aether_r.add 自动展开广播！)
        h = ops.transpose(h, [0, 2, 1])
        h = h + ops.constant_external(self.embed_positions)
        for layer in self.layers:
            h = layer(h)
        return self.layer_norm(h)


class WhisperDecoderLayer(Module):
    """同时包含 Causal Self-Attention 与 Cross-Attention（跨符号维度 dec_len vs enc_len）。"""

    def __init__(self, cfg: WhisperConfig, idx: int, device: DeviceRef):
        p = f"model.decoder.layers.{idx}"
        self.cfg = cfg
        self.self_attn_ln = LayerNorm(cfg.d_model, f"{p}.self_attn_layer_norm.weight", f"{p}.self_attn_layer_norm.bias", device=device)
        self.sq = Linear(cfg.d_model, cfg.d_model, f"{p}.self_attn.q_proj.weight", f"{p}.self_attn.q_proj.bias", device=device)
        self.sk = Linear(cfg.d_model, cfg.d_model, f"{p}.self_attn.k_proj.weight", None, device=device)
        self.sv = Linear(cfg.d_model, cfg.d_model, f"{p}.self_attn.v_proj.weight", f"{p}.self_attn.v_proj.bias", device=device)
        self.so = Linear(cfg.d_model, cfg.d_model, f"{p}.self_attn.out_proj.weight", f"{p}.self_attn.out_proj.bias", device=device)

        self.cross_attn_ln = LayerNorm(cfg.d_model, f"{p}.encoder_attn_layer_norm.weight", f"{p}.encoder_attn_layer_norm.bias", device=device)
        self.cq = Linear(cfg.d_model, cfg.d_model, f"{p}.encoder_attn.q_proj.weight", f"{p}.encoder_attn.q_proj.bias", device=device)
        self.ck = Linear(cfg.d_model, cfg.d_model, f"{p}.encoder_attn.k_proj.weight", None, device=device)
        self.cv = Linear(cfg.d_model, cfg.d_model, f"{p}.encoder_attn.v_proj.weight", f"{p}.encoder_attn.v_proj.bias", device=device)
        self.co = Linear(cfg.d_model, cfg.d_model, f"{p}.encoder_attn.out_proj.weight", f"{p}.encoder_attn.out_proj.bias", device=device)

        self.final_ln = LayerNorm(cfg.d_model, f"{p}.final_layer_norm.weight", f"{p}.final_layer_norm.bias", device=device)
        self.fc1 = Linear(cfg.d_model, cfg.decoder_ffn_dim, f"{p}.fc1.weight", f"{p}.fc1.bias", device=device)
        self.fc2 = Linear(cfg.decoder_ffn_dim, cfg.d_model, f"{p}.fc2.weight", f"{p}.fc2.bias", device=device)

    def forward(self, x: TensorValue, encoder_hidden: TensorValue) -> TensorValue:
        # 1. Causal Self-Attention (dec_len x dec_len)
        h = self.self_attn_ln(x)
        sa = ops.custom(
            "aether.whisper_mha",
            values=[self.sq(h), self.sk(h), self.sv(h)],
            out_types=[x.type],
            parameters={"num_heads": self.cfg.decoder_attention_heads, "head_dim": self.cfg.head_dim, "is_causal": True},
        )[0]
        x = x + self.so(sa)

        # 2. Cross-Attention: Query 来自 Decoder [B, dec_len, D], K/V 来自 Encoder [B, enc_len, D]！
        hc = self.cross_attn_ln(x)
        ca = ops.custom(
            "aether.whisper_mha",
            values=[self.cq(hc), self.ck(encoder_hidden), self.cv(encoder_hidden)],
            out_types=[x.type],
            parameters={"num_heads": self.cfg.decoder_attention_heads, "head_dim": self.cfg.head_dim, "is_causal": False},
        )[0]
        x = x + self.co(ca)

        # 3. GELU FFN
        hf = self.final_ln(x)
        return x + self.fc2(ops.gelu(self.fc1(hf)))


class WhisperDecoder(Module):
    def __init__(self, cfg: WhisperConfig, device: DeviceRef | None = None):
        dev = device or DeviceRef.NPU(0)
        self.cfg = cfg
        self.embed_tokens = Embedding(cfg.vocab_size, cfg.d_model, "model.decoder.embed_tokens.weight", device=dev)
        self.embed_positions = Embedding(cfg.max_target_positions, cfg.d_model, "model.decoder.embed_positions.weight", device=dev)
        self.layers = [WhisperDecoderLayer(cfg, i, dev) for i in range(cfg.decoder_layers)]
        self.layer_norm = LayerNorm(cfg.d_model, "model.decoder.layer_norm.weight", "model.decoder.layer_norm.bias", device=dev)
        self.proj_out = Linear(cfg.d_model, cfg.vocab_size, "proj_out.weight", None, device=dev)

    def forward(self, decoder_input_ids: TensorValue, position_ids: TensorValue, encoder_hidden: TensorValue) -> TensorValue:
        x = self.embed_tokens(decoder_input_ids) + self.embed_positions(position_ids)
        for layer in self.layers:
            x = layer(x, encoder_hidden)
        return self.proj_out(self.layer_norm(x))
