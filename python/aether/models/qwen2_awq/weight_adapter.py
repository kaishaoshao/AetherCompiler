"""HuggingFace SafeTensors -> Aether WeightRegistry adapter for Qwen2.5 AWQ INT4."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from aether.weights import WeightRegistry


def _is_awq_non_quant_linear(name: str) -> bool:
    """qweight/qzeros/scales 保持原生 AWQ 打包布局，仅转置未量化的 lm_head.weight。"""
    return name == "lm_head.weight"


def load_qwen2_awq_weights(
    model_dir: str | Path,
    *,
    dtype: Any = None,
    device: str = "cpu",
) -> WeightRegistry:
    return WeightRegistry.from_safetensors_dir(
        model_dir,
        dtype=dtype,
        device=device,
        transpose_2d_pred=_is_awq_non_quant_linear,
        aliases={"lm_head.weight": "model.embed_tokens.weight"},
    )
