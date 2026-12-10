"""Qwen3 model configuration parser (supports both BF16/FP32 and official FP8 block-quantized checkpoints)."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path


@dataclass(frozen=True)
class Qwen3Config:
    vocab_size: int = 151936
    hidden_size: int = 1024
    intermediate_size: int = 3072
    num_hidden_layers: int = 28
    num_attention_heads: int = 16
    num_key_value_heads: int = 8
    head_dim: int = 128
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1_000_000.0
    max_position_embeddings: int = 40960
    tie_word_embeddings: bool = True
    quant_method: str | None = None
    weight_block_size: tuple[int, int] = (128, 128)

    @classmethod
    def from_hf_json(cls, path: str | Path) -> Qwen3Config:
        p = Path(path)
        if p.is_dir():
            p = p / "config.json"
        data = json.loads(p.read_text(encoding="utf-8"))
        hidden_size = int(data["hidden_size"])
        num_heads = int(data["num_attention_heads"])
        head_dim = int(data.get("head_dim", hidden_size // num_heads))
        qcfg = data.get("quantization_config") or {}
        qmethod = qcfg.get("quant_method")
        bs = qcfg.get("weight_block_size", [128, 128])
        return cls(
            vocab_size=int(data["vocab_size"]),
            hidden_size=hidden_size,
            intermediate_size=int(data["intermediate_size"]),
            num_hidden_layers=int(data["num_hidden_layers"]),
            num_attention_heads=num_heads,
            num_key_value_heads=int(data["num_key_value_heads"]),
            head_dim=head_dim,
            rms_norm_eps=float(data.get("rms_norm_eps", 1e-6)),
            rope_theta=float(data.get("rope_theta", 1_000_000.0)),
            max_position_embeddings=int(data.get("max_position_embeddings", 40960)),
            tie_word_embeddings=bool(data.get("tie_word_embeddings", True)),
            quant_method=str(qmethod) if qmethod else None,
            weight_block_size=(int(bs[0]), int(bs[1])),
        )
