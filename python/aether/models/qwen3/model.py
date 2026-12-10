"""Qwen3 Causal LM architecture built cleanly on Aether NN (supports both Dense & FP8 Block Quantization)."""

from __future__ import annotations

from aether.dtype import DType, DeviceRef
from aether.graph import BufferValue, TensorType, TensorValue, Weight, ops
from aether.models.qwen3.config import Qwen3Config
import aether.models.qwen3.custom_ops  # noqa: F401 - registers custom handler
from aether.nn import Embedding, FP8BlockLinear, Linear, Module, RMSNorm, SwiGLUMLP


class Qwen3DecoderLayer(Module):
    """完整对齐 HuggingFace Qwen3DecoderLayer（同一份模型代码无缝支持 FP32/BF16 与官方 FP8-Block 量化！）。"""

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

        def make_lin(in_f: int, out_f: int, w_name: str) -> Module:
            if cfg.quant_method == "fp8":
                return FP8BlockLinear(
                    in_f,
                    out_f,
                    w_name,
                    f"{w_name}_scale_inv",
                    block_size=cfg.weight_block_size,
                    act_dtype=dtype,
                    device=dev,
                )
            return Linear(in_f, out_f, w_name, dtype=dtype, device=dev)

        self.input_layernorm = RMSNorm(
            cfg.hidden_size, f"{p}.input_layernorm.weight", cfg.rms_norm_eps, dtype=dtype, device=dev
        )
        self.q_proj = make_lin(cfg.hidden_size, cfg.num_attention_heads * cfg.head_dim, f"{p}.self_attn.q_proj.weight")
        self.k_proj = make_lin(cfg.hidden_size, cfg.num_key_value_heads * cfg.head_dim, f"{p}.self_attn.k_proj.weight")
        self.v_proj = make_lin(cfg.hidden_size, cfg.num_key_value_heads * cfg.head_dim, f"{p}.self_attn.v_proj.weight")
        self.q_norm_w = Weight(f"{p}.self_attn.q_norm.weight", dtype, (cfg.head_dim,), device=dev)
        self.k_norm_w = Weight(f"{p}.self_attn.k_norm.weight", dtype, (cfg.head_dim,), device=dev)
        self.o_proj = make_lin(cfg.num_attention_heads * cfg.head_dim, cfg.hidden_size, f"{p}.self_attn.o_proj.weight")

        self.post_attention_layernorm = RMSNorm(
            cfg.hidden_size,
            f"{p}.post_attention_layernorm.weight",
            cfg.rms_norm_eps,
            dtype=dtype,
            device=dev,
        )
        self.mlp = SwiGLUMLP(
            gate_proj=make_lin(cfg.hidden_size, cfg.intermediate_size, f"{p}.mlp.gate_proj.weight"),
            up_proj=make_lin(cfg.hidden_size, cfg.intermediate_size, f"{p}.mlp.up_proj.weight"),
            down_proj=make_lin(cfg.intermediate_size, cfg.hidden_size, f"{p}.mlp.down_proj.weight"),
        )

    def forward(
        self,
        x: TensorValue,
        k_cache: BufferValue,
        v_cache: BufferValue,
        start_pos: TensorValue,
    ) -> TensorValue:
        h = self.input_layernorm(x)
        q = self.q_proj(h)
        k = self.k_proj(h)
        v = self.v_proj(h)
        q_nw = ops.constant_external(self.q_norm_w)
        k_nw = ops.constant_external(self.k_norm_w)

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

        h2 = self.post_attention_layernorm(x)
        return x + self.mlp(h2)


class Qwen3ForCausalLM(Module):
    """完整 Qwen3 因果语言模型（自动支持 BF16/FP32 稠密与官方 FP8-Block 量化）。"""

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
