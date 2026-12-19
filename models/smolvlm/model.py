"""SmolVLM-256M-Instruct (SigLIP Vision Encoder + 4x4 Pixel-Shuffle Connector + 30L Llama3 VLM Decoder)."""

from __future__ import annotations

import math

from aether.dtype import DType, DeviceRef
from aether.graph import BufferValue, TensorType, TensorValue, Weight, ops
import aether.models.granite_moe.custom_ops  # noqa: F401 - reuses aether.granite_rope_gqa
from aether.models.smolvlm.config import SmolVLMConfig
from aether.nn import (
    BidirectionalMHA,
    Embedding,
    LayerNorm,
    Linear,
    Module,
    PatchEmbedding2d,
    RMSNorm,
    SwiGLUMLP,
)


class SigLIPEncoderLayer(Module):
    def __init__(self, cfg: SmolVLMConfig, idx: int, dtype: DType = DType.f32, device: DeviceRef | None = None):
        dev = device or DeviceRef.NPU(0)
        p = f"model.vision_model.encoder.layers.{idx}"
        self.ln1 = LayerNorm(
            cfg.vision_hidden_size, f"{p}.layer_norm1.weight", f"{p}.layer_norm1.bias",
            eps=cfg.vision_ln_eps, dtype=dtype, device=dev,
        )
        self.attn = BidirectionalMHA(
            cfg.vision_hidden_size,
            cfg.vision_num_heads,
            q_weight=f"{p}.self_attn.q_proj.weight",
            k_weight=f"{p}.self_attn.k_proj.weight",
            v_weight=f"{p}.self_attn.v_proj.weight",
            o_weight=f"{p}.self_attn.out_proj.weight",
            q_bias=f"{p}.self_attn.q_proj.bias",
            k_bias=f"{p}.self_attn.k_proj.bias",
            v_bias=f"{p}.self_attn.v_proj.bias",
            o_bias=f"{p}.self_attn.out_proj.bias",
            is_causal=False,
            dtype=dtype,
            device=dev,
        )
        self.ln2 = LayerNorm(
            cfg.vision_hidden_size, f"{p}.layer_norm2.weight", f"{p}.layer_norm2.bias",
            eps=cfg.vision_ln_eps, dtype=dtype, device=dev,
        )
        self.fc1 = Linear(
            cfg.vision_hidden_size, cfg.vision_intermediate_size,
            f"{p}.mlp.fc1.weight", f"{p}.mlp.fc1.bias", dtype=dtype, device=dev,
        )
        self.fc2 = Linear(
            cfg.vision_intermediate_size, cfg.vision_hidden_size,
            f"{p}.mlp.fc2.weight", f"{p}.mlp.fc2.bias", dtype=dtype, device=dev,
        )

    def forward(self, x: TensorValue) -> TensorValue:
        x = x + self.attn(self.ln1(x))
        # SigLIP 官方激活函数为 gelu_pytorch_tanh
        return x + self.fc2(ops.gelu(self.fc1(self.ln2(x)), approximate="tanh"))


class SmolVLMVisionProjector(Module):
    """完整 SigLIP 视觉编码器 + 4x4 Pixel-Shuffle 空间压缩连接器（零自定义算子实现空间重排！）。

    [batch, 3, 512, 512] -> SigLIP 12L -> [batch, 1024, 768] -> PixelShuffle(4) -> [batch, 64, 576]
    """

    def __init__(self, cfg: SmolVLMConfig, dtype: DType = DType.f32, device: DeviceRef | None = None):
        dev = device or DeviceRef.NPU(0)
        self.cfg = cfg
        self.patch_embed = PatchEmbedding2d(
            3,
            cfg.vision_hidden_size,
            cfg.vision_patch_size,
            cfg.vision_num_patches,
            "model.vision_model.embeddings.patch_embedding.weight",
            "model.vision_model.embeddings.patch_embedding.bias",
            dtype=dtype,
            device=dev,
        )
        self.pos_embed = Weight(
            "model.vision_model.embeddings.position_embedding.weight",
            dtype,
            (cfg.vision_num_patches, cfg.vision_hidden_size),
            device=dev,
        )
        self.layers = [SigLIPEncoderLayer(cfg, i, dtype=dtype, device=dev) for i in range(cfg.vision_num_layers)]
        self.post_ln = LayerNorm(
            cfg.vision_hidden_size,
            "model.vision_model.post_layernorm.weight",
            "model.vision_model.post_layernorm.bias",
            eps=cfg.vision_ln_eps,
            dtype=dtype,
            device=dev,
        )
        self.proj = Linear(
            cfg.connector_in_dim,
            cfg.text_hidden_size,
            "model.connector.modality_projection.proj.weight",
            None,
            dtype=dtype,
            device=dev,
        )

    def forward(self, pixel_values: TensorValue) -> TensorValue:
        x = self.patch_embed(pixel_values) + ops.constant_external(self.pos_embed)
        for layer in self.layers:
            x = layer(x)
        x = self.post_ln(x)  # [B, 1024, 768]

        # 官方 Idefics3 4x4 Pixel-Shuffle：全由标准 Layer 1 reshape + transpose 表达！
        b = x.type.shape[0]
        g = self.cfg.vision_grid          # 32
        sf = self.cfg.scale_factor        # 4
        d = self.cfg.vision_hidden_size   # 768
        x = ops.reshape(x, [b, g, g, d])
        x = ops.reshape(x, [b, g, g // sf, d * sf])
        x = ops.transpose(x, [0, 2, 1, 3])
        x = ops.reshape(x, [b, g // sf, g // sf, d * sf * sf])
        x = ops.transpose(x, [0, 2, 1, 3])
        x = ops.reshape(x, [b, self.cfg.num_image_tokens, self.cfg.connector_in_dim])
        return self.proj(x)  # [B, 64, 576]


class SmolVLMTextLayer(Module):
    def __init__(self, cfg: SmolVLMConfig, idx: int, dtype: DType = DType.f32, device: DeviceRef | None = None):
        dev = device or DeviceRef.NPU(0)
        p = f"model.text_model.layers.{idx}"
        self.cfg = cfg
        self.input_ln = RMSNorm(cfg.text_hidden_size, f"{p}.input_layernorm.weight", cfg.text_rms_norm_eps, dtype=dtype, device=dev)
        self.q_proj = Linear(cfg.text_hidden_size, cfg.text_num_heads * cfg.text_head_dim, f"{p}.self_attn.q_proj.weight", dtype=dtype, device=dev)
        self.k_proj = Linear(cfg.text_hidden_size, cfg.text_num_kv_heads * cfg.text_head_dim, f"{p}.self_attn.k_proj.weight", dtype=dtype, device=dev)
        self.v_proj = Linear(cfg.text_hidden_size, cfg.text_num_kv_heads * cfg.text_head_dim, f"{p}.self_attn.v_proj.weight", dtype=dtype, device=dev)
        self.o_proj = Linear(cfg.text_num_heads * cfg.text_head_dim, cfg.text_hidden_size, f"{p}.self_attn.o_proj.weight", dtype=dtype, device=dev)
        self.post_ln = RMSNorm(cfg.text_hidden_size, f"{p}.post_attention_layernorm.weight", cfg.text_rms_norm_eps, dtype=dtype, device=dev)
        self.mlp = SwiGLUMLP(
            gate_proj=Linear(cfg.text_hidden_size, cfg.text_intermediate_size, f"{p}.mlp.gate_proj.weight", dtype=dtype, device=dev),
            up_proj=Linear(cfg.text_hidden_size, cfg.text_intermediate_size, f"{p}.mlp.up_proj.weight", dtype=dtype, device=dev),
            down_proj=Linear(cfg.text_intermediate_size, cfg.text_hidden_size, f"{p}.mlp.down_proj.weight", dtype=dtype, device=dev),
        )

    def forward(self, x: TensorValue, k_cache: BufferValue, v_cache: BufferValue, start_pos: TensorValue) -> TensorValue:
        h = self.input_ln(x)
        attn_out_ty = TensorType(
            x.type.dtype,
            (*x.type.shape[:-1], self.cfg.text_num_heads * self.cfg.text_head_dim),
            device=x.type.device,
        )
        attn = ops.custom(
            "aether.granite_rope_gqa",
            values=[self.q_proj(h), self.k_proj(h), self.v_proj(h), k_cache, v_cache, start_pos],
            out_types=[attn_out_ty],
            parameters={
                "num_heads": self.cfg.text_num_heads,
                "num_kv_heads": self.cfg.text_num_kv_heads,
                "head_dim": self.cfg.text_head_dim,
                "rope_theta": self.cfg.text_rope_theta,
                "attention_multiplier": 1.0 / math.sqrt(self.cfg.text_head_dim),
            },
            has_side_effect=True,
        )[0]
        x = x + self.o_proj(attn)
        return x + self.mlp(self.post_ln(x))


class SmolVLMMultimodalDecoder(Module):
    """跨模态图文融合解码器：直接消费 `[batch, seq_len, 576]` 融合嵌入（支持图文 Prefill 与纯文本 Decode）。"""

    def __init__(self, cfg: SmolVLMConfig, dtype: DType = DType.f32, device: DeviceRef | None = None):
        dev = device or DeviceRef.NPU(0)
        self.cfg = cfg
        self.embed_tokens = Embedding(cfg.vocab_size, cfg.text_hidden_size, "model.text_model.embed_tokens.weight", dtype=dtype, device=dev)
        self.layers = [SmolVLMTextLayer(cfg, i, dtype=dtype, device=dev) for i in range(cfg.text_num_layers)]
        self.norm = RMSNorm(cfg.text_hidden_size, "model.text_model.norm.weight", cfg.text_rms_norm_eps, dtype=dtype, device=dev)
        self.lm_head = Linear(cfg.text_hidden_size, cfg.vocab_size, "lm_head.weight", dtype=dtype, device=dev)

    def forward(
        self,
        prefix_ids: TensorValue,
        image_embeds: TensorValue,
        suffix_ids: TensorValue,
        start_pos: TensorValue,
        *kv_caches: BufferValue,
    ) -> TensorValue:
        # 跨模态图文拼接：[B, prefix_len, D] ++ [B, img_tokens, D] ++ [B, suffix_len, D]
        x = ops.concat(
            [self.embed_tokens(prefix_ids), image_embeds, self.embed_tokens(suffix_ids)],
            axis=1,
        )
        for idx, layer in enumerate(self.layers):
            x = layer(x, kv_caches[2 * idx], kv_caches[2 * idx + 1], start_pos)
        return self.lm_head(self.norm(x))
