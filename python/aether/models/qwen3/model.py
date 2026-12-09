"""Qwen3 Causal LM architecture built cleanly on Aether NN & Layer 1 Graph IR."""

from __future__ import annotations

from aether.dtype import DType, DeviceRef
from aether.graph import BufferValue, TensorType, TensorValue, Weight, ops
from aether.models.qwen3.config import Qwen3Config
import aether.models.qwen3.custom_ops  # noqa: F401 - registers custom handler
from aether.nn import Embedding, Linear, Module, RMSNorm


class Qwen3DecoderLayer(Module):
    """完整对齐 HuggingFace Qwen3DecoderLayer（含 QK-Norm + GQA + SwiGLU）。"""

    def __init__(
        self,
        cfg: Qwen3Config,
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
        self.q_proj = Linear(
            cfg.hidden_size, cfg.num_attention_heads * cfg.head_dim, f"{p}.self_attn.q_proj.weight", dtype=dtype, device=dev
        )
        self.k_proj = Linear(
            cfg.hidden_size, cfg.num_key_value_heads * cfg.head_dim, f"{p}.self_attn.k_proj.weight", dtype=dtype, device=dev
        )
        self.v_proj = Linear(
            cfg.hidden_size, cfg.num_key_value_heads * cfg.head_dim, f"{p}.self_attn.v_proj.weight", dtype=dtype, device=dev
        )
        self.q_norm_w = Weight(f"{p}.self_attn.q_norm.weight", dtype, (cfg.head_dim,), device=dev)
        self.k_norm_w = Weight(f"{p}.self_attn.k_norm.weight", dtype, (cfg.head_dim,), device=dev)
        self.o_proj = Linear(
            cfg.num_attention_heads * cfg.head_dim, cfg.hidden_size, f"{p}.self_attn.o_proj.weight", dtype=dtype, device=dev
        )

        self.post_attention_layernorm = RMSNorm(
            cfg.hidden_size,
            f"{p}.post_attention_layernorm.weight",
            cfg.rms_norm_eps,
            dtype=dtype,
            device=dev,
        )
        self.gate_proj = Linear(
            cfg.hidden_size, cfg.intermediate_size, f"{p}.mlp.gate_proj.weight", dtype=dtype, device=dev
        )
        self.up_proj = Linear(
            cfg.hidden_size, cfg.intermediate_size, f"{p}.mlp.up_proj.weight", dtype=dtype, device=dev
        )
        self.down_proj = Linear(
            cfg.intermediate_size, cfg.hidden_size, f"{p}.mlp.down_proj.weight", dtype=dtype, device=dev
        )

    def forward(
        self,
        x: TensorValue,
        k_cache: BufferValue,
        v_cache: BufferValue,
        start_pos: TensorValue,
    ) -> TensorValue:
        # 1. Pre-Norm + QKV Projections
        h = self.input_layernorm(x)
        q = self.q_proj(h)
        k = self.k_proj(h)
        v = self.v_proj(h)
        q_nw = ops.constant_external(self.q_norm_w)
        k_nw = ops.constant_external(self.k_norm_w)

        # 2. QK-Norm + NeoX RoPE + KV Cache 原地更新 + Causal GQA Attention
        attn_out_ty = TensorType(
            x.type.dtype,
            (*x.type.shape[:-1], self.cfg.num_attention_heads * self.cfg.head_dim),
            device=x.type.device,
        )
        attn_out = ops.custom(
            "aether.qwen3_qk_norm_rope_gqa",
            values=[q, k, v, q_nw, k_nw, k_cache, v_cache, start_pos],
            out_types=[attn_out_ty],
            parameters={
                "num_heads": self.cfg.num_attention_heads,
                "num_kv_heads": self.cfg.num_key_value_heads,
                "head_dim": self.cfg.head_dim,
                "rms_norm_eps": self.cfg.rms_norm_eps,
                "rope_theta": self.cfg.rope_theta,
            },
            has_side_effect=True,
        )[0]
        x = x + self.o_proj(attn_out)

        # 3. Post-Norm + SwiGLU MLP
        h2 = self.post_attention_layernorm(x)
        ffn = self.down_proj(ops.silu(self.gate_proj(h2)) * self.up_proj(h2))
        return x + ffn


class Qwen3ForCausalLM(Module):
    """完整 Qwen3 因果语言模型（支持 0.6B / 1.7B / 4B / 8B / 32B 全系列稠密架构）。"""

    def __init__(
        self,
        cfg: Qwen3Config,
        dtype: DType = DType.f32,
        device: DeviceRef | None = None,
    ):
        dev = device or DeviceRef.NPU(0)
        self.cfg = cfg
        self.embed_tokens = Embedding(
            cfg.vocab_size, cfg.hidden_size, "model.embed_tokens.weight", dtype=dtype, device=dev
        )
        self.layers = [
            Qwen3DecoderLayer(cfg, i, dtype=dtype, device=dev)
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
