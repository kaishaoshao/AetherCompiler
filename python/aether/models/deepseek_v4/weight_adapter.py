"""Zero-copy SafeTensors loader for DeepSeek-V4 / V4.1-Flash preserving native F8_E4M3 & F8_E8M0."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from aether.weights import WeightRegistry


def load_deepseek_v4_weights(
    model_dir: str | Path,
    *,
    dtype: Any = None,
    device: str = "cpu",
) -> WeightRegistry:
    return WeightRegistry.from_safetensors_dir(
        model_dir,
        dtype=dtype,
        device=device,
        transpose_2d_pred=lambda k: k == "head.weight",
        preserve_fp8=True,
    )
