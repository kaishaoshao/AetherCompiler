"""Vision Transformer (ViT) configuration parser (compatible with HuggingFace config.json)."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path


@dataclass(frozen=True)
class ViTConfig:
    image_size: int = 224
    patch_size: int = 16
    num_channels: int = 3
    hidden_size: int = 192
    num_hidden_layers: int = 12
    num_attention_heads: int = 3
    intermediate_size: int = 768
    num_labels: int = 1000
    layer_norm_eps: float = 1e-12

    @property
    def num_patches(self) -> int:
        return (self.image_size // self.patch_size) ** 2

    @classmethod
    def from_hf_json(cls, path: str | Path) -> ViTConfig:
        p = Path(path)
        if p.is_dir():
            p = p / "config.json"
        d = json.loads(p.read_text(encoding="utf-8"))
        id2label = d.get("id2label", {})
        return cls(
            image_size=int(d.get("image_size", 224)),
            patch_size=int(d.get("patch_size", 16)),
            num_channels=int(d.get("num_channels", 3)),
            hidden_size=int(d["hidden_size"]),
            num_hidden_layers=int(d["num_hidden_layers"]),
            num_attention_heads=int(d["num_attention_heads"]),
            intermediate_size=int(d["intermediate_size"]),
            num_labels=len(id2label) if id2label else int(d.get("num_labels", 1000)),
            layer_norm_eps=float(d.get("layer_norm_eps", 1e-12)),
        )
