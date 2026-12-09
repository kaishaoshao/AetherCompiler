"""IBM Granite-3.1-1B-A400M-Instruct (24-Layer 32-Expert Top-8 Sparse MoE) on Aether Graph IR."""

from __future__ import annotations

from aether.dtype import DType, DeviceRef
from aether.graph import BufferValue, TensorType, TensorValue, Weight, ops
from aether.models.granite_moe.config import GraniteMoeConfig
import aether.models.granite_moe.custom_ops  # noqa: F401 - registers custom handlers
from aether.nn import Embedding, Linear, Module, RMSNorm


class GraniteMoeDecoderLayer(Module):
    """完整对齐 HuggingFace GraniteMoeDecoderLayer（MuP 残差缩放 + GQA + 32 专家 Top-8 MoE）。"""

    def __init__(
        self,
        cfg: GraniteMoeConfig,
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

        # 32-Expert 路由线性层 + 融合 3D 专家权重（零展开、零 IR 膨胀！）
        self.router = Linear(
            cfg.hidden_size,
            cfg.num_local_experts,
            f"{p}.block_sparse_moe.router.layer.weight",
            dtype=dtype,
            device=dev,
        )
        self.expert_input_w = Weight(
            f"{p}.block_sparse_moe.input_linear.weight",
            dtype,
            (cfg.num_local_experts, 2 * cfg.intermediate_size, cfg.hidden_size),
            device=dev,
        )
        self.expert_output_w = Weight(
            f"{p}.block_sparse_moe.output_linear.weight",
            dtype,
            (cfg.num_local_experts, cfg.hidden_size, cfg.intermediate_size),
            device=dev,
        )

    def forward(
        self,
        x: TensorValue,
        k_cache: BufferValue,
        v_cache: BufferValue,
        start_pos: TensorValue,
    ) -> TensorValue:
        # 1. Pre-Norm + QKV + NeoX RoPE + KV Cache + MuP-scaled GQA
        h = self.input_layernorm(x)
        q = self.q_proj(h)
        k = self.k_proj(h)
        v = self.v_proj(h)

        attn_out_ty = TensorType(
            x.type.dtype,
            (*x.type.shape[:-1], self.cfg.num_attention_heads * self.cfg.head_dim),
            device=x.type.device,
        )
        attn_out = ops.custom(
            "aether.granite_rope_gqa",
            values=[q, k, v, k_cache, v_cache, start_pos],
            out_types=[attn_out_ty],
            parameters={
                "num_heads": self.cfg.num_attention_heads,
                "num_kv_heads": self.cfg.num_key_value_heads,
                "head_dim": self.cfg.head_dim,
                "rope_theta": self.cfg.rope_theta,
                "attention_multiplier": self.cfg.attention_multiplier,
            },
            has_side_effect=True,
        )[0]
        # Granite MuP 残差缩放：x = x + o_proj(attn_out) * 0.22
        x = x + ops.scale(self.o_proj(attn_out), self.cfg.residual_multiplier)

        # 2. Post-Norm + Router + 32-Expert Top-8 Sparse MoE
        h2 = self.post_attention_layernorm(x)
        router_logits = self.router(h2)
        in_w = ops.constant_external(self.expert_input_w)
        out_w = ops.constant_external(self.expert_output_w)

        moe_out = ops.custom(
            "aether.granite_moe_topk_swiglu",
            values=[h2, router_logits, in_w, out_w],
            out_types=[x.type],
            parameters={"top_k": self.cfg.num_experts_per_tok},
        )[0]
        # Granite MuP 残差缩放：x = x + moe_out * 0.22
        return x + ops.scale(moe_out, self.cfg.residual_multiplier)


class GraniteMoeForCausalLM(Module):
    """完整 IBM Granite-3.1 MoE 因果语言模型（1B 总参数 / 400M 活跃参数，24 层 × 32 专家 Top-8）。"""

    def __init__(
        self,
        cfg: GraniteMoeConfig,
        dtype: DType = DType.f32,
        device: DeviceRef | None = None,
    ):
        dev = device or DeviceRef.NPU(0)
        self.cfg = cfg
        self.embed_tokens = Embedding(
            cfg.vocab_size, cfg.hidden_size, "model.embed_tokens.weight", dtype=dtype, device=dev
        )
        self.layers = [
            GraniteMoeDecoderLayer(cfg, i, dtype=dtype, device=dev)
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
        # Granite MuP Embedding 缩放：embed * 12.0
        x = ops.scale(self.embed_tokens(input_ids), self.cfg.embedding_multiplier)
        for idx, layer in enumerate(self.layers):
            x = layer(x, kv_caches[2 * idx], kv_caches[2 * idx + 1], start_pos)
        logits = self.lm_head(self.norm(x))
        # Granite MuP Logits 缩放：logits / 6.0
        return ops.scale(logits, 1.0 / self.cfg.logits_scaling)
