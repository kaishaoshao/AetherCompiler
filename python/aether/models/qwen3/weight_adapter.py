"""HuggingFace SafeTensors -> Aether WeightRegistry adapter for Qwen3."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from aether.models.qwen3.config import Qwen3Config
from aether.weights import WeightRegistry


def _is_linear_weight(name: str) -> bool:
    """除 embed_tokens.weight 外，其余 2D 权重（proj / lm_head）均需由 [out, in] 转置为 [in, out]。"""
    return name.endswith(".weight") and name != "model.embed_tokens.weight"


def load_qwen3_weights(
    model_dir: str | Path,
    cfg: Qwen3Config,
    *,
    dtype: Any = None,
    device: str = "cpu",
) -> WeightRegistry:
    aliases = {"lm_head.weight": "model.embed_tokens.weight"} if cfg.tie_word_embeddings else None
    return WeightRegistry.from_safetensors_dir(
        model_dir,
        dtype=dtype,
        device=device,
        transpose_2d_pred=_is_linear_weight,
        aliases=aliases,
    )
