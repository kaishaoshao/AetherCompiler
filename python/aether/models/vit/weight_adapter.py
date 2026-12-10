"""HuggingFace SafeTensors -> Aether WeightRegistry adapter for ViT."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from aether.weights import WeightRegistry


def _is_vit_linear_weight(name: str) -> bool:
    return name.endswith(".weight") and ("projection.weight" not in name) and ("layernorm" not in name)


def load_vit_weights(model_dir: str | Path, *, dtype: Any = None, device: str = "cpu") -> WeightRegistry:
    return WeightRegistry.from_safetensors_dir(
        model_dir,
        dtype=dtype,
        device=device,
        transpose_2d_pred=_is_vit_linear_weight,
    )
