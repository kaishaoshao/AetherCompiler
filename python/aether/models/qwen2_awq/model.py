"""Qwen2.5-0.5B-Instruct-AWQ (24-Layer W4A16 INT4 Quantized Causal LM) on Aether Graph IR."""

from __future__ import annotations

import math

from aether.dtype import DType, DeviceRef
from aether.graph import BufferValue, TensorType, TensorValue, ops
import aether.models.granite_moe.custom_ops  # noqa: F401 - reuses aether.granite_rope_gqa
from aether.models.qwen2_awq.config import Qwen2AWQConfig
from aether.nn import AWQInt4Linear, Embedding, Linear, Module, RMSNorm, SwiGLUMLP


class Qwen2AWQDecoderLayer(Module):
    """完整对齐 HuggingFace Qwen2.5 AWQ 层：INT4 QKV(含 bias) + NeoX RoPE GQA + INT4 SwiGLU。"""

    def __init__(
        self,
        cfg: Qwen2AWQConfig,
        layer_idx: int,
        dtype: DType = DType.f32,
        device: DeviceRef | None = None,
    ):
        dev = device or DeviceRef.NPU(0)
        p = f"model.layers.{layer_idx}"
        self.cfg = cfg

        self.input_layernorm = RMSNorm(
            cfg.hidden_size, f"{p}.input_layernorm.weight", cfg.rms_norm_eps, dtype=dtype, device=dev
        )
        # Qwen2 标志性特点：q/k/v_proj 有 bias，o_proj 与 MLP 无 bias！
        self.q_proj = AWQInt4Linear(
            cfg.hidden_size, cfg.num_attention_heads * cfg.head_dim,
            f"{p}.self_attn.q_proj", has_bias=True, group_size=cfg.group_size, act_dtype=dtype, device=dev,
        )
        self.k_proj = AWQInt4Linear(
            cfg.hidden_size, cfg.num_key_value_heads * cfg.head_dim,
            f"{p}.self_attn.k_proj", has_bias=True, group_size=cfg.group_size, act_dtype=dtype, device=dev,
        )
        self.v_proj = AWQInt4Linear(
            cfg.hidden_size, cfg.num_key_value_heads * cfg.head_dim,
            f"{p}.self_attn.v_proj", has_bias=True, group_size=cfg.group_size, act_dtype=dtype, device=dev,
        )
        self.o_proj = AWQInt4Linear(
            cfg.num_attention_heads * cfg.head_dim, cfg.hidden_size,
            f"{p}.self_attn.o_proj", has_bias=False, group_size=cfg.group_size, act_dtype=dtype, device=dev,
        )

        self.post_attention_layernorm = RMSNorm(
            cfg.hidden_size, f"{p}.post_attention_layernorm.weight", cfg.rms_norm_eps, dtype=dtype, device=dev
        )
        self.mlp = SwiGLUMLP(
            gate_proj=AWQInt4Linear(
                cfg.hidden_size, cfg.intermediate_size,
                f"{p}.mlp.gate_proj", has_bias=False, group_size=cfg.group_size, act_dtype=dtype, device=dev,
            ),
            up_proj=AWQInt4Linear(
                cfg.hidden_size, cfg.intermediate_size,
                f"{p}.mlp.up_proj", has_bias=False, group_size=cfg.group_size, act_dtype=dtype, device=dev,
            ),
            down_proj=AWQInt4Linear(
                cfg.intermediate_size, cfg.hidden_size,
                f"{p}.mlp.down_proj", has_bias=False, group_size=cfg.group_size, act_dtype=dtype, device=dev,
            ),
        )

    def forward(
        self,
        x: TensorValue,
        k_cache: BufferValue,
        v_cache: BufferValue,
        start_pos: TensorValue,
    ) -> TensorValue:
        h = self.input_layernorm(x)
        q, k, v = self.q_proj(h), self.k_proj(h), self.v_proj(h)
        attn_out_ty = TensorType(
            x.type.dtype,
            (*x.type.shape[:-1], self.cfg.num_attention_heads * self.cfg.head_dim),
            device=x.type.device,
        )
        # 复用通用 NeoX RoPE + KV Cache + Causal GQA custom 契约（标准 1/sqrt(head_dim) 缩放）
        attn_out = ops.custom(
            "aether.granite_rope_gqa",
            values=[q, k, v, k_cache, v_cache, start_pos],
            out_types=[attn_out_ty],
            parameters={
                "num_heads": self.cfg.num_attention_heads,
                "num_kv_heads": self.cfg.num_key_value_heads,
                "head_dim": self.cfg.head_dim,
                "rope_theta": self.cfg.rope_theta,
                "attention_multiplier": 1.0 / math.sqrt(self.cfg.head_dim),
            },
            has_side_effect=True,
        )[0]
        x = x + self.o_proj(attn_out)
        return x + self.mlp(self.post_attention_layernorm(x))


class Qwen2AWQForCausalLM(Module):
    def __init__(
        self,
        cfg: Qwen2AWQConfig,
        dtype: DType = DType.f32,
        device: DeviceRef | None = None,
    ):
        dev = device or DeviceRef.NPU(0)
        self.cfg = cfg
        self.embed_tokens = Embedding(
            cfg.vocab_size, cfg.hidden_size, "model.embed_tokens.weight", dtype=dtype, device=dev
        )
        self.layers = [
            Qwen2AWQDecoderLayer(cfg, i, dtype=dtype, device=dev)
            for i in range(cfg.num_hidden_layers)
        ]
        self.norm = RMSNorm(
            cfg.hidden_size, "model.norm.weight", cfg.rms_norm_eps, dtype=dtype, device=dev
        )
        self.lm_head = Linear(
            cfg.hidden_size, cfg.vocab_size, "lm_head.weight", dtype=dtype, device=dev
        )

    def forward(
        self,
        input_ids: TensorValue,
        start_pos: TensorValue,
        *kv_caches: BufferValue,
    ) -> TensorValue:
        x = self.embed_tokens(input_ids)
        for idx, layer in enumerate(self.layers):
            x = layer(x, kv_caches[2 * idx], kv_caches[2 * idx + 1], start_pos)
        return self.lm_head(self.norm(x))
