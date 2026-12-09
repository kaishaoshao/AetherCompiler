"""IBM Granite-3.1 MoE configuration parser (compatible with HuggingFace config.json)."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path


@dataclass(frozen=True)
class GraniteMoeConfig:
    vocab_size: int = 49155
    hidden_size: int = 1024
    intermediate_size: int = 512
    num_hidden_layers: int = 24
    num_attention_heads: int = 16
    num_key_value_heads: int = 8
    num_local_experts: int = 32
    num_experts_per_tok: int = 8
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1500000.0
    max_position_embeddings: int = 131072
    embedding_multiplier: float = 12.0
    attention_multiplier: float = 0.015625
    residual_multiplier: float = 0.22
    logits_scaling: float = 6.0
    tie_word_embeddings: bool = True

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @classmethod
    def from_hf_json(cls, path: str | Path) -> GraniteMoeConfig:
        p = Path(path)
        if p.is_dir():
            p = p / "config.json"
        d = json.loads(p.read_text(encoding="utf-8"))
        return cls(
            vocab_size=int(d["vocab_size"]),
            hidden_size=int(d["hidden_size"]),
            intermediate_size=int(d["intermediate_size"]),
            num_hidden_layers=int(d["num_hidden_layers"]),
            num_attention_heads=int(d["num_attention_heads"]),
            num_key_value_heads=int(d["num_key_value_heads"]),
            num_local_experts=int(d["num_local_experts"]),
            num_experts_per_tok=int(d["num_experts_per_tok"]),
            rms_norm_eps=float(d.get("rms_norm_eps", 1e-6)),
            rope_theta=float(d.get("rope_theta", 1500000.0)),
            max_position_embeddings=int(d.get("max_position_embeddings", 131072)),
            embedding_multiplier=float(d.get("embedding_multiplier", 1.0)),
            attention_multiplier=float(d.get("attention_multiplier", (int(d["hidden_size"]) // int(d["num_attention_heads"])) ** -0.5)),
            residual_multiplier=float(d.get("residual_multiplier", 1.0)),
            logits_scaling=float(d.get("logits_scaling", 1.0)),
            tie_word_embeddings=bool(d.get("tie_word_embeddings", True)),
        )
