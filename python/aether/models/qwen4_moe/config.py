"""Qwen4-35B-A3B Hybrid Linear-Attn (Gated DeltaNet) + Full GQA + 3D Grouped MoE Config."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path


@dataclass(frozen=True)
class Qwen4MoeConfig:
    vocab_size: int = 248320
    hidden_size: int = 2048
    num_hidden_layers: int = 40
    num_attention_heads: int = 16
    num_key_value_heads: int = 2
    head_dim: int = 256
    linear_qkv_dim: int = 8192
    linear_out_in_dim: int = 4096
    linear_conv_kernel: int = 4
    num_experts: int = 256
    num_experts_per_tok: int = 8
    moe_intermediate_size: int = 512
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1000000.0
    layer_types: tuple[str, ...] = ()

    def resolved_layer_types(self) -> tuple[str, ...]:
        if self.layer_types:
            return tuple(self.layer_types)
        # Default 3:1 hybrid cadence: 3 Gated DeltaNet linear_attention + 1 full_attention
        return tuple(
            "full_attention" if (i + 1) % 4 == 0 else "linear_attention"
            for i in range(self.num_hidden_layers)
        )

    @classmethod
    def from_json(cls, path: str | Path) -> Qwen4MoeConfig:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        tc = raw.get("text_config", raw)
        return cls(
            vocab_size=int(tc.get("vocab_size", 248320)),
            hidden_size=int(tc["hidden_size"]),
            num_hidden_layers=int(tc["num_hidden_layers"]),
            num_attention_heads=int(tc.get("num_attention_heads", 16)),
            num_key_value_heads=int(tc.get("num_key_value_heads", 2)),
            head_dim=int(tc.get("head_dim", 256)),
            num_experts=int(tc.get("num_experts", 256)),
            num_experts_per_tok=int(tc.get("num_experts_per_tok", 8)),
            moe_intermediate_size=int(tc.get("moe_intermediate_size", 512)),
            rms_norm_eps=float(tc.get("rms_norm_eps", 1e-6)),
            rope_theta=float(tc.get("rope_theta", 1000000.0)),
            layer_types=tuple(tc.get("layer_types", ())),
        )

    @classmethod
    def tiny(cls) -> Qwen4MoeConfig:
        """Fast functional config for unit testing & dual-interpreter parity."""
        return cls(
            vocab_size=128,
            hidden_size=32,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            linear_qkv_dim=64,
            linear_out_in_dim=32,
            linear_conv_kernel=4,
            num_experts=4,
            num_experts_per_tok=2,
            moe_intermediate_size=16,
        )
