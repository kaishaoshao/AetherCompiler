"""State-Spaces Mamba (SSM) configuration parser (compatible with HuggingFace state-spaces/mamba-130m-hf)."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path


@dataclass(frozen=True)
class MambaConfig:
    vocab_size: int = 50280
    hidden_size: int = 768
    intermediate_size: int = 1536
    state_size: int = 16
    conv_kernel: int = 4
    time_step_rank: int = 48
    num_hidden_layers: int = 24
    layer_norm_epsilon: float = 1e-5

    @classmethod
    def from_hf_json(cls, path: str | Path) -> MambaConfig:
        p = Path(path)
        if p.is_dir():
            p = p / "config.json"
        d = json.loads(p.read_text(encoding="utf-8"))
        return cls(
            vocab_size=int(d["vocab_size"]),
            hidden_size=int(d["hidden_size"]),
            intermediate_size=int(d.get("intermediate_size", d.get("d_inner", int(d["hidden_size"]) * 2))),
            state_size=int(d["state_size"]),
            conv_kernel=int(d["conv_kernel"]),
            time_step_rank=int(d["time_step_rank"]),
            num_hidden_layers=int(d["num_hidden_layers"]),
            layer_norm_epsilon=float(d.get("layer_norm_epsilon", 1e-5)),
        )
