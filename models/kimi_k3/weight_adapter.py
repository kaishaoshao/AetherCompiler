"""Zero-copy SafeTensors loader for Kimi-K3.1-Pro MXFP4 checkpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from aether.weights import WeightRegistry


def load_kimi_k3_weights(
    model_dir: str | Path,
    *,
    dtype: Any = None,
    device: str = "cpu",
) -> WeightRegistry:
    return WeightRegistry.from_safetensors_dir(
        model_dir,
        dtype=dtype,
        device=device,
        transpose_2d_pred=lambda k: k == "language_model.lm_head.weight",
        preserve_fp8=True,
    )
