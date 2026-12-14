"""Qwen4-35B-A3B Hybrid (3:1 Gated DeltaNet / GQA) + 3D GroupedExpertSwiGLU MoE Reference Model."""

from __future__ import annotations

from aether.dtype import DType, DeviceRef
from aether.graph import TensorType, TensorValue, Weight, ops
from aether.models.qwen4_moe.config import Qwen4MoeConfig
from aether.models.qwen4_moe.custom_ops import register_qwen4_custom_ops
from aether.nn import Embedding, GroupedExpertSwiGLU, Linear, Module, RMSNorm


class Qwen4MoeLayer(Module):
    """Single Qwen4-35B-A3B hybrid decoder block (linear_attention or full_attention + 3D Grouped MoE)."""

    def __init__(
        self,
        cfg: Qwen4MoeConfig,
        layer_idx: int,
        layer_type: str,
        *,
        prefix: str = "model.language_model.layers",
        dtype: DType = DType.bf16,
        device: DeviceRef | None = None,
    ):
        dev = device or DeviceRef.NPU(0)
        self.cfg = cfg
        self.layer_idx = layer_idx
        self.layer_type = layer_type
        self.dtype = dtype
        self.device = dev
        p = f"{prefix}.{layer_idx}"

        self.in_norm = RMSNorm(cfg.hidden_size, f"{p}.attn_hyper_connection.hc_norm.weight", eps=cfg.rms_norm_eps, dtype=dtype, device=dev)
        if layer_type == "linear_attention":
            self.in_proj_qkv = Linear(cfg.hidden_size, cfg.linear_qkv_dim, f"{p}.linear_attn.in_proj_qkv.weight", None, dtype=dtype, device=dev)
            self.conv1d_w = Weight(f"{p}.linear_attn.conv1d.weight", dtype, (cfg.linear_qkv_dim, 1, cfg.linear_conv_kernel), device=dev)
            self.out_proj = Linear(cfg.linear_out_in_dim, cfg.hidden_size, f"{p}.linear_attn.out_proj.weight", None, dtype=dtype, device=dev)
        else:
            q_dim = cfg.num_attention_heads * cfg.head_dim
            kv_dim = cfg.num_key_value_heads * cfg.head_dim
            self.q_proj = Linear(cfg.hidden_size, q_dim, f"{p}.self_attn.q_proj.weight", None, dtype=dtype, device=dev)
            self.k_proj = Linear(cfg.hidden_size, kv_dim, f"{p}.self_attn.k_proj.weight", None, dtype=dtype, device=dev)
            self.v_proj = Linear(cfg.hidden_size, kv_dim, f"{p}.self_attn.v_proj.weight", None, dtype=dtype, device=dev)
            self.o_proj = Linear(q_dim, cfg.hidden_size, f"{p}.self_attn.o_proj.weight", None, dtype=dtype, device=dev)

        self.post_norm = RMSNorm(cfg.hidden_size, f"{p}.mlp_hyper_connection.hc_norm.weight", eps=cfg.rms_norm_eps, dtype=dtype, device=dev)
        self.router = Linear(cfg.hidden_size, cfg.num_experts, f"{p}.mlp.gate.weight", None, dtype=dtype, device=dev)
        self.experts = GroupedExpertSwiGLU(
            num_experts=cfg.num_experts,
            hidden_size=cfg.hidden_size,
            intermediate_size=cfg.moe_intermediate_size,
            gate_up_name=f"{p}.mlp.experts.gate_up_proj",
            down_name=f"{p}.mlp.experts.down_proj",
            dtype=dtype,
            transposed_weights=True,
            device=dev,
        )

    def forward(self, x: TensorValue) -> TensorValue:
        h = self.in_norm(x)
        if self.layer_type == "linear_attention":
            qkv = self.in_proj_qkv(h)
            cw = ops.constant_external(self.conv1d_w)
            out_ty = TensorType(self.dtype, (x.type.shape[0], x.type.shape[1], self.cfg.linear_out_in_dim), device=self.device)
            (lin_out,) = ops.custom(
                "aether.qwen4_gated_deltanet",
                [qkv, cw],
                [out_ty],
                parameters={"out_in_dim": self.cfg.linear_out_in_dim},
            )
            attn_out = self.out_proj(lin_out)
        else:
            q, k, v = self.q_proj(h), self.k_proj(h), self.v_proj(h)
            q_dim = self.cfg.num_attention_heads * self.cfg.head_dim
            out_ty = TensorType(self.dtype, (x.type.shape[0], x.type.shape[1], q_dim), device=self.device)
            (gqa_out,) = ops.custom(
                "aether.qwen4_full_gqa",
                [q, k, v],
                [out_ty],
                parameters={
                    "num_heads": self.cfg.num_attention_heads,
                    "num_kv_heads": self.cfg.num_key_value_heads,
                    "head_dim": self.cfg.head_dim,
                },
            )
            attn_out = self.o_proj(gqa_out)

        x = ops.add(x, attn_out)
        h2 = self.post_norm(x)
        logits = self.router(h2)
        m_sym = (x.type.shape[0] * x.type.shape[1]) * self.cfg.num_experts_per_tok
        routed_x, offsets, tok_idx, route_w = ops.custom(
            "aether.qwen4_moe_route_dispatch",
            [h2, logits],
            [
                TensorType(self.dtype, (m_sym, self.cfg.hidden_size), device=self.device),
                TensorType(DType.i32, (self.cfg.num_experts + 1,), device=self.device),
                TensorType(DType.i64, (m_sym,), device=self.device),
                TensorType(self.dtype, (m_sym,), device=self.device),
            ],
            parameters={
                "num_experts": self.cfg.num_experts,
                "top_k": self.cfg.num_experts_per_tok,
            },
        )
        expert_out = self.experts(routed_x, offsets)
        (moe_out,) = ops.custom(
            "aether.qwen4_moe_combine",
            [expert_out, tok_idx, route_w, x],
            [x.type],
        )
        return ops.add(x, moe_out)


class Qwen4MoeForCausalLM(Module):
    """Full Qwen4-35B-A3B Language Model using native `aether.grouped_matmul` for 3D fused experts."""

    def __init__(
        self,
        cfg: Qwen4MoeConfig,
        *,
        dtype: DType = DType.bf16,
        device: DeviceRef | None = None,
    ):
        register_qwen4_custom_ops()
        dev = device or DeviceRef.NPU(0)
        self.cfg = cfg
        self.embed = Embedding(cfg.vocab_size, cfg.hidden_size, "model.language_model.embed_tokens.weight", dtype=dtype, device=dev)
        self.layers = [
            Qwen4MoeLayer(cfg, i, ltype, dtype=dtype, device=dev)
            for i, ltype in enumerate(cfg.resolved_layer_types())
        ]
        self.norm = RMSNorm(cfg.hidden_size, "model.language_model.norm.weight", eps=cfg.rms_norm_eps, dtype=dtype, device=dev)
        self.lm_head = Linear(cfg.hidden_size, cfg.vocab_size, "lm_head.weight", None, dtype=dtype, device=dev)

    def forward(self, input_ids: TensorValue) -> TensorValue:
        ops.assume_ge(input_ids.type.shape[0], 1)
        x = self.embed(input_ids)
        for layer in self.layers:
            x = layer(x)
        return self.lm_head(self.norm(x))
