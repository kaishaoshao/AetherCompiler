"""HuggingFace SafeTensors -> Aether WeightRegistry adapter for Granite-3.1 MoE."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from aether.weights import WeightRegistry


def _is_granite_linear_weight(name: str) -> bool:
    """仅转置 2D Linear 权重（q/k/v/o_proj、router.layer、lm_head）。

    3D 专家张量 (input_linear.weight / output_linear.weight) 与 embed_tokens 保持原始布局！
    """
    return name.endswith(
        (
            "q_proj.weight",
            "k_proj.weight",
            "v_proj.weight",
            "o_proj.weight",
            "router.layer.weight",
            "lm_head.weight",
        )
    )


def load_granite_moe_weights(
    model_dir: str | Path,
    *,
    dtype: Any = None,
    device: str = "cpu",
) -> WeightRegistry:
    return WeightRegistry.from_safetensors_dir(
        model_dir,
        dtype=dtype,
        device=device,
        transpose_2d_pred=_is_granite_linear_weight,
        aliases={"lm_head.weight": "model.embed_tokens.weight"},
    )
