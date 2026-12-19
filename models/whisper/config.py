"""Whisper Encoder-Decoder configuration parser (compatible with HuggingFace config.json)."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path


@dataclass(frozen=True)
class WhisperConfig:
    vocab_size: int = 51865
    num_mel_bins: int = 80
    d_model: int = 384
    encoder_layers: int = 4
    encoder_attention_heads: int = 6
    encoder_ffn_dim: int = 1536
    decoder_layers: int = 4
    decoder_attention_heads: int = 6
    decoder_ffn_dim: int = 1536
    max_source_positions: int = 1500
    max_target_positions: int = 448

    @property
    def head_dim(self) -> int:
        return self.d_model // self.encoder_attention_heads

    @classmethod
    def from_hf_json(cls, path: str | Path) -> WhisperConfig:
        p = Path(path)
        if p.is_dir():
            p = p / "config.json"
        d = json.loads(p.read_text(encoding="utf-8"))
        return cls(
            vocab_size=int(d["vocab_size"]),
            num_mel_bins=int(d["num_mel_bins"]),
            d_model=int(d["d_model"]),
            encoder_layers=int(d["encoder_layers"]),
            encoder_attention_heads=int(d["encoder_attention_heads"]),
            encoder_ffn_dim=int(d["encoder_ffn_dim"]),
            decoder_layers=int(d["decoder_layers"]),
            decoder_attention_heads=int(d["decoder_attention_heads"]),
            decoder_ffn_dim=int(d["decoder_ffn_dim"]),
            max_source_positions=int(d["max_source_positions"]),
            max_target_positions=int(d["max_target_positions"]),
        )
