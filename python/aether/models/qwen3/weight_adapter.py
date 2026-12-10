"""HuggingFace SafeTensors -> Aether WeightRegistry adapter for Qwen3 (Dense & FP8 Block)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from aether.models.qwen3.config import Qwen3Config
from aether.weights import WeightRegistry


def _is_dense_linear_weight(name: str) -> bool:
    return name.endswith(".weight") and name != "model.embed_tokens.weight"


def _is_fp8_non_quant_linear_weight(name: str) -> bool:
    """FP8 模式下各层 Linear 保持原生 [out, in] F8_E4M3 布局，仅转置未量化的 lm_head.weight。"""
    return name == "lm_head.weight"


def load_qwen3_weights(
    model_dir: str | Path,
    cfg: Qwen3Config,
    *,
    dtype: Any = None,
    device: str = "cpu",
) -> WeightRegistry:
    aliases = {"lm_head.weight": "model.embed_tokens.weight"} if cfg.tie_word_embeddings else None
    pred = _is_fp8_non_quant_linear_weight if cfg.quant_method == "fp8" else _is_dense_linear_weight
    return WeightRegistry.from_safetensors_dir(
        model_dir,
        dtype=dtype,
        device=device,
        transpose_2d_pred=pred,
        aliases=aliases,
        preserve_fp8=True,
    )
