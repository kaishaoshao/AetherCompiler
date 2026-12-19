"""DeepSeek-V4-Flash & DeepSeek-V4.1-Flash Config (FP8 UE8M0 MLA + Hyper-Connections + 256E MoE)."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path


@dataclass(frozen=True)
class DeepSeekV4Config:
    vocab_size: int = 129280
    hidden_size: int = 4096
    num_hidden_layers: int = 43
    q_lora_rank: int = 1024
    kv_lora_rank: int = 512
    o_lora_rank: int = 1024
    num_attention_heads: int = 64
    qk_nope_head_dim: int = 448
    qk_rope_head_dim: int = 64
    v_head_dim: int = 512
    n_routed_experts: int = 256
    num_experts_per_tok: int = 6
    moe_intermediate_size: int = 2048
    fp8_block_size: tuple[int, int] = (128, 128)
    hc_streams: int = 4
    rms_norm_eps: float = 1e-6

    @classmethod
    def v4_flash(cls) -> DeepSeekV4Config:
        return cls()

    @classmethod
    def v41_flash(cls) -> DeepSeekV4Config:
        return cls(
            hidden_size=5120,
            num_hidden_layers=40,
            q_lora_rank=1280,
            moe_intermediate_size=2304,
            fp8_block_size=(32, 32),
        )

    @classmethod
    def from_json(cls, path: str | Path) -> DeepSeekV4Config:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        tc = raw.get("text_config", raw)
        qcfg = tc.get("quantization_config", {})
        blk = qcfg.get("weight_block_size", [128, 128])
        return cls(
            vocab_size=int(tc.get("vocab_size", 129280)),
            hidden_size=int(tc.get("hidden_size", 4096)),
            num_hidden_layers=int(tc.get("num_hidden_layers", 43)),
            q_lora_rank=int(tc.get("q_lora_rank", 1024)),
            kv_lora_rank=int(tc.get("kv_lora_rank", 512)),
            o_lora_rank=int(tc.get("o_lora_rank", 1024)),
            num_attention_heads=int(tc.get("num_attention_heads", 64)),
            n_routed_experts=int(tc.get("n_routed_experts", 256)),
            num_experts_per_tok=int(tc.get("num_experts_per_tok", 6)),
            moe_intermediate_size=int(tc.get("moe_intermediate_size", 2048)),
            fp8_block_size=(int(blk[0]), int(blk[1])),
            rms_norm_eps=float(tc.get("rms_norm_eps", 1e-6)),
        )

    @classmethod
    def tiny(cls) -> DeepSeekV4Config:
        return cls(
            vocab_size=128,
            hidden_size=64,
            num_hidden_layers=2,
            q_lora_rank=32,
            kv_lora_rank=16,
            o_lora_rank=32,
            num_attention_heads=4,
            qk_nope_head_dim=8,
            qk_rope_head_dim=8,
            v_head_dim=16,
            n_routed_experts=4,
            num_experts_per_tok=2,
            moe_intermediate_size=32,
            fp8_block_size=(32, 32),
            hc_streams=4,
        )
