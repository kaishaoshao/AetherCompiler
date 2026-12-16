"""End-to-end decoupled midend handoff verification:
Frontend `.aetherbc` + `weights_plan.json` -> standalone `backends/x86_cpu/` -> LLVM x86_64 `.so`
-> pure `ctypes + numpy` runtime numerical parity vs Frontend `AetherInterpreter`!
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
import shutil

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
DEMO_SCRIPT = REPO_ROOT / "backends" / "x86_cpu" / "demo_e2e_handoff.py"


def _has_llvm19_backend_tools() -> bool:
    for tool in ("mlir-opt", "mlir-translate", "clang-19"):
        if not (Path("/usr/lib/llvm-19/bin") / tool).is_file() and not shutil.which(tool):
            return False
    aether_opt = REPO_ROOT / "build" / "compiler" / "tools" / "aether-opt" / "aether-opt"
    return aether_opt.is_file() or shutil.which("aether-opt") is not None


def _load_demo_module():
    spec = importlib.util.spec_from_file_location("aether_midend_handoff_demo", DEMO_SCRIPT)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.skipif(not _has_llvm19_backend_tools(), reason="LLVM-19 mlir-opt/mlir-translate/clang-19 or aether-opt unavailable")
def test_midend_handoff_grouped_moe_to_native_llvm_so(tmp_path: Path):
    mod = _load_demo_module()
    cos, diff = mod.run_grouped_moe_handoff(tmp_path)
    assert cos > 0.999999 and diff < 1e-4


@pytest.mark.skipif(not _has_llvm19_backend_tools(), reason="LLVM-19 mlir-opt/mlir-translate/clang-19 or aether-opt unavailable")
def test_midend_handoff_ue8m0_quant_folded_to_native_llvm_so(tmp_path: Path):
    mod = _load_demo_module()
    cos, diff = mod.run_ue8m0_quant_handoff(tmp_path)
    assert cos > 0.999999 and diff < 1e-4
