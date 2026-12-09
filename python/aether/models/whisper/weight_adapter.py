"""HuggingFace SafeTensors -> Aether WeightRegistry adapter for Whisper."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from aether.weights import WeightRegistry


def _is_whisper_linear_weight(name: str) -> bool:
    """除 embed_tokens/embed_positions/conv/layer_norm 外，所有 2D proj/fc 权重转置为 [in, out]。"""
    if not name.endswith(".weight"):
        return False
    skip_substrings = ("embed_tokens", "embed_positions", "conv1", "conv2", "layer_norm")
    return not any(s in name for s in skip_substrings)


def load_whisper_weights(model_dir: str | Path, *, dtype: Any = None, device: str = "cpu") -> WeightRegistry:
    return WeightRegistry.from_safetensors_dir(
        model_dir,
        dtype=dtype,
        device=device,
        transpose_2d_pred=_is_whisper_linear_weight,
        aliases={"proj_out.weight": "model.decoder.embed_tokens.weight"},
    )
