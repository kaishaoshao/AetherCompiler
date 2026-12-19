"""HuggingFace SafeTensors -> Aether WeightRegistry adapter for Mamba-130M."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from aether.weights import WeightRegistry


def _is_mamba_lm_head(name: str) -> bool:
    """MambaMixer 内部全部线性权重由 custom op 使用 F.linear 直接消费，仅 lm_head 需要转置。"""
    return name == "lm_head.weight"


def load_mamba_weights(model_dir: str | Path, *, dtype: Any = None, device: str = "cpu") -> WeightRegistry:
    return WeightRegistry.from_safetensors_dir(
        model_dir,
        dtype=dtype,
        device=device,
        transpose_2d_pred=_is_mamba_lm_head,
        aliases={"lm_head.weight": "backbone.embeddings.weight"},
    )
