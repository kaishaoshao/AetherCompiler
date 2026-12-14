"""End-to-end RISC-V 64-bit (`RV64GC` execution on QEMU + `RV64GCV` RVV 1.0 vector codegen) tests."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import shutil

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
DEMO_SCRIPT = REPO_ROOT / "midend-riscv" / "demo_riscv_e2e.py"


def _has_riscv_tools() -> bool:
    for tool in ("mlir-opt", "mlir-translate", "clang-19", "ld.lld-19", "llvm-objdump-19"):
        if not (Path("/usr/lib/llvm-19/bin") / tool).is_file() and not shutil.which(tool):
            return False
    if not (shutil.which("qemu-riscv64") or shutil.which("qemu-riscv64-static")):
        return False
    aether_opt = REPO_ROOT / "build" / "compiler" / "tools" / "aether-opt" / "aether-opt"
    return aether_opt.is_file() or shutil.which("aether-opt") is not None


def _load_rv_demo():
    spec = importlib.util.spec_from_file_location("aether_riscv_demo", DEMO_SCRIPT)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.skipif(not _has_riscv_tools(), reason="LLVM-19 RISC-V tools or qemu-riscv64 unavailable")
def test_riscv64_full_mini_transformer_llm_qemu_and_rvv10(tmp_path: Path):
    mod = _load_rv_demo()
    cos, diff, rvv_insns = mod.run_mini_transformer_riscv(tmp_path)
    assert cos > 0.999999 and diff < 1e-4 and rvv_insns >= 100


@pytest.mark.skipif(not _has_riscv_tools(), reason="LLVM-19 RISC-V tools or qemu-riscv64 unavailable")
def test_riscv64_grouped_moe_qemu_and_rvv10(tmp_path: Path):
    mod = _load_rv_demo()
    cos, diff, rvv_insns = mod.run_grouped_moe_riscv(tmp_path)
    assert cos > 0.999999 and diff < 1e-4 and rvv_insns >= 50


@pytest.mark.skipif(not _has_riscv_tools(), reason="LLVM-19 RISC-V tools or qemu-riscv64 unavailable")
def test_riscv64_ue8m0_quant_linear_qemu_and_rvv10(tmp_path: Path):
    mod = _load_rv_demo()
    cos, diff, rvv_insns = mod.run_ue8m0_quant_riscv(tmp_path)
    assert cos > 0.999999 and diff < 1e-4 and rvv_insns >= 20
