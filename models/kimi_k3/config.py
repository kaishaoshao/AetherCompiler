"""Kimi-K3.1-Pro Config (93L, 3:1 KDA Linear / MLA+DSA Full Attention + 896-Expert MXFP4 MoE)."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path


@dataclass(frozen=True)
class KimiK3Config:
    vocab_size: int = 163840
    hidden_size: int = 7168
    num_hidden_layers: int = 93
    num_attention_heads: int = 96
    head_dim: int = 128
    num_experts: int = 896
    num_experts_per_token: int = 16
    moe_intermediate_size: int = 3072
    mxfp4_group_size: int = 32
    full_attn_layers: tuple[int, ...] = ()
    rms_norm_eps: float = 1e-6

    def is_full_attn(self, layer_idx: int) -> bool:
        if self.full_attn_layers:
            return (layer_idx + 1) in self.full_attn_layers
        return (layer_idx + 1) % 4 == 0

    @classmethod
    def k31_pro(cls) -> KimiK3Config:
        return cls()

    @classmethod
    def from_json(cls, path: str | Path) -> KimiK3Config:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        tc = raw.get("text_config", raw)
        lac = tc.get("linear_attn_config", {})
        return cls(
            vocab_size=int(tc.get("vocab_size", 163840)),
            hidden_size=int(tc.get("hidden_size", 7168)),
            num_hidden_layers=int(tc.get("num_hidden_layers", 93)),
            num_attention_heads=int(tc.get("num_attention_heads", 96)),
            head_dim=int(tc.get("head_dim", 128)),
            num_experts=int(tc.get("num_experts", 896)),
            num_experts_per_token=int(tc.get("num_experts_per_token", 16)),
            moe_intermediate_size=int(tc.get("moe_intermediate_size", 3072)),
            full_attn_layers=tuple(int(i) for i in lac.get("full_attn_layers", ())),
            rms_norm_eps=float(tc.get("rms_norm_eps", 1e-6)),
        )

    @classmethod
    def tiny(cls) -> KimiK3Config:
        return cls(
            vocab_size=128,
            hidden_size=64,
            num_hidden_layers=4,
            num_attention_heads=4,
            head_dim=16,
            num_experts=4,
            num_experts_per_token=2,
            moe_intermediate_size=32,
            mxfp4_group_size=32,
            full_attn_layers=(4,),
        )
