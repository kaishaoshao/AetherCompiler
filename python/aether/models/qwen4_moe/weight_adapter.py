"""SafeTensors weight adapter for Qwen4-35B-A3B (keeps 3D fused expert tensors intact!)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from aether.weights import WeightRegistry


def _is_qwen4_2d_linear(name: str) -> bool:
    return (
        name.endswith(".weight")
        and "embed_tokens" not in name
        and "norm" not in name
        and "conv1d" not in name
        and "experts." not in name
    )


def load_qwen4_moe_weights(
    model_dir: str | Path,
    *,
    dtype: Any = None,
    device: str = "cpu",
) -> WeightRegistry:
    return WeightRegistry.from_safetensors_dir(
        model_dir,
        dtype=dtype,
        device=device,
        transpose_2d_pred=_is_qwen4_2d_linear,
    )
