"""SmolVLM-256M-Instruct (Idefics3: SigLIP Vision + 4x4 Pixel-Shuffle Connector + 30L Llama3) config."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path


@dataclass(frozen=True)
class SmolVLMConfig:
    # Vision (SigLIP-Base-Patch16-512)
    vision_image_size: int = 512
    vision_patch_size: int = 16
    vision_hidden_size: int = 768
    vision_intermediate_size: int = 3072
    vision_num_layers: int = 12
    vision_num_heads: int = 12
    vision_ln_eps: float = 1e-6
    scale_factor: int = 4

    # Text (SmolLM2 / Llama3 30L)
    vocab_size: int = 49280
    text_hidden_size: int = 576
    text_intermediate_size: int = 1536
    text_num_layers: int = 30
    text_num_heads: int = 9
    text_num_kv_heads: int = 3
    text_head_dim: int = 64
    text_rms_norm_eps: float = 1e-5
    text_rope_theta: float = 100_000.0
    image_token_id: int = 49190

    @property
    def vision_grid(self) -> int:
        return self.vision_image_size // self.vision_patch_size  # 32

    @property
    def vision_num_patches(self) -> int:
        return self.vision_grid ** 2  # 1024

    @property
    def num_image_tokens(self) -> int:
        return (self.vision_grid // self.scale_factor) ** 2  # 64

    @property
    def connector_in_dim(self) -> int:
        return self.vision_hidden_size * (self.scale_factor ** 2)  # 12288

    @classmethod
    def from_hf_json(cls, path: str | Path) -> SmolVLMConfig:
        p = Path(path)
        if p.is_dir():
            p = p / "config.json"
        d = json.loads(p.read_text(encoding="utf-8"))
        vc = d["vision_config"]
        tc = d["text_config"]
        return cls(
            vision_image_size=int(vc["image_size"]),
            vision_patch_size=int(vc["patch_size"]),
            vision_hidden_size=int(vc["hidden_size"]),
            vision_intermediate_size=int(vc["intermediate_size"]),
            vision_num_layers=int(vc["num_hidden_layers"]),
            vision_num_heads=int(vc["num_attention_heads"]),
            vision_ln_eps=float(vc.get("layer_norm_eps", 1e-6)),
            scale_factor=int(d.get("scale_factor", 4)),
            vocab_size=int(tc["vocab_size"]),
            text_hidden_size=int(tc["hidden_size"]),
            text_intermediate_size=int(tc["intermediate_size"]),
            text_num_layers=int(tc["num_hidden_layers"]),
            text_num_heads=int(tc["num_attention_heads"]),
            text_num_kv_heads=int(tc["num_key_value_heads"]),
            text_head_dim=int(tc.get("head_dim", int(tc["hidden_size"]) // int(tc["num_attention_heads"]))),
            text_rms_norm_eps=float(tc.get("rms_norm_eps", 1e-5)),
            text_rope_theta=float(tc.get("rope_theta", 100_000.0)),
            image_token_id=int(d.get("image_token_id", 49190)),
        )
