"""DeepSeek-V4 / V4.1-Flash Reference Model using Native FP8 UE8M0 (`fp8_e8m0fnu`) + Quant-Transpose Folding."""

from __future__ import annotations

from aether.dtype import DType, DeviceRef
from aether.graph import TensorType, TensorValue, ops
from aether.models.deepseek_v4.config import DeepSeekV4Config
from aether.models.deepseek_v4.custom_ops import register_deepseek_v4_custom_ops
from aether.nn import Embedding, FP8BlockLinear, Linear, Module, RMSNorm, SwiGLUMLP


class DeepSeekV4DecoderLayer(Module):
    """DeepSeek-V4 / V4.1 Layer: FP8 UE8M0 MLA Projections (`wq_a`/`wkv_a`/`wo`) + Shared FP8 SwiGLU + HC."""

    def __init__(
        self,
        cfg: DeepSeekV4Config,
        layer_idx: int,
        *,
        act_dtype: DType = DType.bf16,
        device: DeviceRef | None = None,
    ):
        dev = device or DeviceRef.NPU(0)
        self.cfg = cfg
        self.layer_idx = layer_idx
        self.act_dtype = act_dtype
        self.device = dev
        p = f"layers.{layer_idx}"

        self.attn_norm = RMSNorm(cfg.hidden_size, f"{p}.attn_norm.weight", eps=cfg.rms_norm_eps, dtype=act_dtype, device=dev)
        self.wq_a = FP8BlockLinear(
            cfg.hidden_size, cfg.q_lora_rank,
            f"{p}.attn.wq_a.weight", f"{p}.attn.wq_a.scale",
            block_size=cfg.fp8_block_size, act_dtype=act_dtype, scale_dtype=DType.fp8_e8m0fnu, device=dev,
        )
        self.q_norm = RMSNorm(cfg.q_lora_rank, f"{p}.attn.q_norm.weight", eps=cfg.rms_norm_eps, dtype=act_dtype, device=dev)
        self.wkv_a = FP8BlockLinear(
            cfg.hidden_size, cfg.kv_lora_rank,
            f"{p}.attn.wkv.weight", f"{p}.attn.wkv.scale",
            block_size=cfg.fp8_block_size, act_dtype=act_dtype, scale_dtype=DType.fp8_e8m0fnu, device=dev,
        )
        self.kv_norm = RMSNorm(cfg.kv_lora_rank, f"{p}.attn.kv_norm.weight", eps=cfg.rms_norm_eps, dtype=act_dtype, device=dev)
        self.wo = FP8BlockLinear(
            cfg.kv_lora_rank, cfg.hidden_size,
            f"{p}.attn.wo_b.weight", f"{p}.attn.wo_b.scale",
            block_size=cfg.fp8_block_size, act_dtype=act_dtype, scale_dtype=DType.fp8_e8m0fnu, device=dev,
        )

        self.ffn_norm = RMSNorm(cfg.hidden_size, f"{p}.ffn_norm.weight", eps=cfg.rms_norm_eps, dtype=act_dtype, device=dev)
        self.shared_mlp = SwiGLUMLP(
            FP8BlockLinear(cfg.hidden_size, cfg.moe_intermediate_size, f"{p}.ffn.shared_experts.w1.weight", f"{p}.ffn.shared_experts.w1.scale", block_size=cfg.fp8_block_size, act_dtype=act_dtype, scale_dtype=DType.fp8_e8m0fnu, device=dev),
            FP8BlockLinear(cfg.hidden_size, cfg.moe_intermediate_size, f"{p}.ffn.shared_experts.w3.weight", f"{p}.ffn.shared_experts.w3.scale", block_size=cfg.fp8_block_size, act_dtype=act_dtype, scale_dtype=DType.fp8_e8m0fnu, device=dev),
            FP8BlockLinear(cfg.moe_intermediate_size, cfg.hidden_size, f"{p}.ffn.shared_experts.w2.weight", f"{p}.ffn.shared_experts.w2.scale", block_size=cfg.fp8_block_size, act_dtype=act_dtype, scale_dtype=DType.fp8_e8m0fnu, device=dev),
        )

    def forward(self, x: TensorValue) -> TensorValue:
        h = self.attn_norm(x)
        q_lat = self.q_norm(self.wq_a(h))
        kv_lat = self.kv_norm(self.wkv_a(h))
        (mla_ctx,) = ops.custom(
            "aether.deepseek_v4_mla_attend",
            [q_lat, kv_lat],
            [kv_lat.type],
            parameters={"num_heads": self.cfg.num_attention_heads},
        )
        (x,) = ops.custom(
            "aether.deepseek_v4_hc_residual",
            [x, self.wo(mla_ctx)],
            [x.type],
            parameters={"hc_streams": self.cfg.hc_streams},
        )
        ffn_out = self.shared_mlp(self.ffn_norm(x))
        (x,) = ops.custom(
            "aether.deepseek_v4_hc_residual",
            [x, ffn_out],
            [x.type],
            parameters={"hc_streams": self.cfg.hc_streams},
        )
        return x


class DeepSeekV4ForCausalLM(Module):
    """Full DeepSeek-V4 / V4.1-Flash Model (`--aether-opt-pipeline` folds ALL FP8 UE8M0 transposes offline!)."""

    def __init__(
        self,
        cfg: DeepSeekV4Config,
        *,
        act_dtype: DType = DType.bf16,
        device: DeviceRef | None = None,
    ):
        register_deepseek_v4_custom_ops()
        dev = device or DeviceRef.NPU(0)
        self.cfg = cfg
        self.embed = Embedding(cfg.vocab_size, cfg.hidden_size, "embed.weight", dtype=act_dtype, device=dev)
        self.layers = [
            DeepSeekV4DecoderLayer(cfg, i, act_dtype=act_dtype, device=dev)
            for i in range(cfg.num_hidden_layers)
        ]
        self.norm = RMSNorm(cfg.hidden_size, "norm.weight", eps=cfg.rms_norm_eps, dtype=act_dtype, device=dev)
        self.lm_head = Linear(cfg.hidden_size, cfg.vocab_size, "head.weight", None, dtype=act_dtype, device=dev)

    def forward(self, input_ids: TensorValue) -> TensorValue:
        ops.assume_ge(input_ids.type.shape[0], 1)
        x = self.embed(input_ids)
        for layer in self.layers:
            x = layer(x)
        return self.lm_head(self.norm(x))
