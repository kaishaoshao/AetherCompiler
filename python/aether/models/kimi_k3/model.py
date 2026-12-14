"""Kimi-K3.1-Pro Reference Model: 3:1 KDA / MLA+DSA Hybrid + Native MXFP4 (`fp4_e2m1fn` + `fp8_e8m0fnu`) Experts."""

from __future__ import annotations

from aether.dtype import DType, DeviceRef
from aether.graph import TensorValue, ops
from aether.models.kimi_k3.config import KimiK3Config
from aether.models.kimi_k3.custom_ops import register_kimi_k3_custom_ops
from aether.nn import Embedding, Linear, MXFP4Linear, Module, RMSNorm, SwiGLUMLP


class KimiK3DecoderLayer(Module):
    """Single Kimi-K3.1-Pro layer: 3:1 KDA/MLA-DSA + Native MXFP4 SwiGLU Expert Block."""

    def __init__(
        self,
        cfg: KimiK3Config,
        layer_idx: int,
        *,
        packed_u8: bool = True,
        act_dtype: DType = DType.bf16,
        device: DeviceRef | None = None,
    ):
        dev = device or DeviceRef.NPU(0)
        self.cfg = cfg
        self.layer_idx = layer_idx
        self.is_full = cfg.is_full_attn(layer_idx)
        p = f"language_model.model.layers.{layer_idx}"

        self.in_norm = RMSNorm(cfg.hidden_size, f"{p}.input_layernorm.weight", eps=cfg.rms_norm_eps, dtype=act_dtype, device=dev)
        self.post_norm = RMSNorm(cfg.hidden_size, f"{p}.post_attention_layernorm.weight", eps=cfg.rms_norm_eps, dtype=act_dtype, device=dev)
        # Representative MXFP4 SwiGLU expert contract matching Kimi-K3.1 w1/w3/w2 packed layout
        ep = f"{p}.block_sparse_moe.experts.0"
        self.mxfp4_expert = SwiGLUMLP(
            MXFP4Linear(cfg.hidden_size, cfg.moe_intermediate_size, f"{ep}.w1.weight_packed", f"{ep}.w1.weight_scale", group_size=cfg.mxfp4_group_size, packed_u8=packed_u8, act_dtype=act_dtype, device=dev),
            MXFP4Linear(cfg.hidden_size, cfg.moe_intermediate_size, f"{ep}.w3.weight_packed", f"{ep}.w3.weight_scale", group_size=cfg.mxfp4_group_size, packed_u8=packed_u8, act_dtype=act_dtype, device=dev),
            MXFP4Linear(cfg.moe_intermediate_size, cfg.hidden_size, f"{ep}.w2.weight_packed", f"{ep}.w2.weight_scale", group_size=cfg.mxfp4_group_size, packed_u8=packed_u8, act_dtype=act_dtype, device=dev),
        )

    def forward(self, x: TensorValue) -> TensorValue:
        h = self.in_norm(x)
        sym = "aether.kimi_mla_dsa_attn" if self.is_full else "aether.kimi_kda_linear_attn"
        (attn_out,) = ops.custom(
            sym,
            [h],
            [x.type],
            parameters={"num_heads": self.cfg.num_attention_heads, "head_dim": self.cfg.head_dim},
        )
        x = ops.add(x, attn_out)
        return ops.add(x, self.mxfp4_expert(self.post_norm(x)))


class KimiK3ForCausalLM(Module):
    """Full Kimi-K3.1-Pro Language Model (93L, 3:1 KDA/MLA-DSA, Native MXFP4 group=32)."""

    def __init__(
        self,
        cfg: KimiK3Config,
        *,
        packed_u8: bool = True,
        act_dtype: DType = DType.bf16,
        device: DeviceRef | None = None,
    ):
        register_kimi_k3_custom_ops()
        dev = device or DeviceRef.NPU(0)
        self.cfg = cfg
        self.embed = Embedding(cfg.vocab_size, cfg.hidden_size, "language_model.model.embed_tokens.weight", dtype=act_dtype, device=dev)
        self.layers = [
            KimiK3DecoderLayer(cfg, i, packed_u8=packed_u8, act_dtype=act_dtype, device=dev)
            for i in range(cfg.num_hidden_layers)
        ]
        self.norm = RMSNorm(cfg.hidden_size, "language_model.model.norm.weight", eps=cfg.rms_norm_eps, dtype=act_dtype, device=dev)
        self.lm_head = Linear(cfg.hidden_size, cfg.vocab_size, "language_model.lm_head.weight", None, dtype=act_dtype, device=dev)

    def forward(self, input_ids: TensorValue) -> TensorValue:
        ops.assume_ge(input_ids.type.shape[0], 1)
        x = self.embed(input_ids)
        for layer in self.layers:
            x = layer(x)
        return self.lm_head(self.norm(x))
