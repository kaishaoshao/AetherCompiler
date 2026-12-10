"""HuggingFace SafeTensors -> Aether WeightRegistry adapter for SmolVLM-256M-Instruct."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from aether.weights import WeightRegistry


def _is_smolvlm_linear(name: str) -> bool:
    if not name.endswith(".weight"):
        return False
    skip = ("embed_tokens", "patch_embedding", "position_embedding", "layernorm", "layer_norm", ".norm.")
    return not any(s in name for s in skip)


def load_smolvlm_weights(model_dir: str | Path, *, dtype: Any = None, device: str = "cpu") -> WeightRegistry:
    return WeightRegistry.from_safetensors_dir(
        model_dir,
        dtype=dtype,
        device=device,
        transpose_2d_pred=_is_smolvlm_linear,
    )
