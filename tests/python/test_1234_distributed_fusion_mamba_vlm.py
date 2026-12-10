"""End-to-end verification for Items 1+2+3+4:
  - 2-NPU Tensor Parallel SwiGLU & 2-NPU Expert Parallel 32-Expert MoE
  - L3 Horizontal GEMM Fusion (`--aether-opt-pipeline`)
  - Real `state-spaces/mamba-130m-hf` (O(1) Recurrent SSM) generation + Golden parity + `.aetherbc`
  - Real `HuggingFaceTB/SmolVLM-256M-Instruct` (SigLIP + PixelShuffle + 30L Llama3 VLM) Golden parity + `.aetherbc`
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import pytest


def _load(rel_path: str, name: str):
    p = Path(__file__).resolve().parents[2] / rel_path
    spec = importlib.util.spec_from_file_location(name, p)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_distributed_tp_ep_and_l3_horizontal_fusion() -> None:
    pytest.importorskip("torch")
    mod = _load(
        "tutorials/ch10-distributed-and-fusion/run_distributed_tp_ep_and_fusion.py",
        "run_dist_fusion",
    )
    tp_cos, tp_bc = mod.run_tp_swiglu_demo()
    ep_cos, ep_bc = mod.run_ep_granite_moe_demo()
    fused_mlir = mod.run_l3_horizontal_fusion_demo()
    assert tp_cos > 0.999999 and tp_bc > 100
    assert ep_cos > 0.999999 and ep_bc > 100
    assert "fused::mlp.gate_proj.weight|mlp.up_proj.weight" in fused_mlir


def test_real_mamba_130m_ssm_if_downloaded() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    pytest.importorskip("tokenizers")
    model_dir = Path("/home/kaikai/learn/models/mamba-130m-hf")
    if not (model_dir / "model.safetensors").exists():
        pytest.skip("mamba-130m-hf not downloaded locally")

    mod = _load(
        "tutorials/ch11-mamba-ssm-and-smolvlm/run_mamba_and_smolvlm.py",
        "run_mamba_vlm",
    )
    text, p_cos, d_cos, bc_len = mod.run_mamba_130m_demo(model_dir, max_new_tokens=5)
    assert p_cos > 0.999999 and d_cos > 0.999999 and bc_len > 2000
    assert "Paris" in text


def test_real_smolvlm_256m_vlm_if_downloaded() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    model_dir = Path("/home/kaikai/learn/models/SmolVLM-256M-Instruct")
    if not (model_dir / "model.safetensors").exists():
        pytest.skip("SmolVLM-256M-Instruct not downloaded locally")

    mod = _load(
        "tutorials/ch11-mamba-ssm-and-smolvlm/run_mamba_and_smolvlm.py",
        "run_mamba_vlm",
    )
    v_cos, d_cos, v_bc, d_bc = mod.run_smolvlm_256m_demo(model_dir)
    assert v_cos > 0.999999 and d_cos > 0.999999 and v_bc > 2000 and d_bc > 2000
