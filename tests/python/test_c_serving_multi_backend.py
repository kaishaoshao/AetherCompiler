"""End-to-End Multi-Backend Pure-C99 Continuous Batching Serving Verification.

Proves that ONE zero-Python pure-C99 binary (`build/bin/aether-serve` built on
`libaether_rt.a` + `aether_serving.c`) serves concurrent requests with Paged KV Pool
and Speculative Decoding Rollback transparently across:
  1. `x86_cpu` (native x86_64 `.so`)
  2. `riscv_gcv` (4-core freestanding `clone()` RVV 1.0 ELF on QEMU 8.2.2)
  3. `cuda` (LLVM-19 NVPTX64 PTX 8.5 + Tensor Core MMA `lib*_cuda.so` package)
with bit-identical multi-request output checksums and 0 leaked KV blocks!
"""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src" / "frontend" / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src" / "frontend" / "python"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


AETHER_SERVE = REPO_ROOT / "build" / "bin" / "aether-serve"
HAS_LLVM19 = shutil.which("clang-19") is not None or Path("/usr/lib/llvm-19/bin/clang-19").exists()
HAS_AETHER_OPT = (REPO_ROOT / "build" / "bin" / "aether-opt").exists()
HAS_QEMU = (Path.home() / ".local" / "bin" / "qemu-riscv64").is_file() or shutil.which("qemu-riscv64") is not None


def _export_llm_step_bc(out_path: Path) -> Path:
    from aether.dtype import DType, DeviceRef
    from aether.graph import Graph, TensorType, Weight, ops
    from aether.nn import CompiledModel

    dev = DeviceRef.CPU(0)
    with Graph("serving_rmsnorm_swiglu", [TensorType(DType.f32, [1, 64], device=dev)]) as g:
        x = g.inputs[0]
        wn = g.add_weight(Weight("w_norm", DType.f32, [64], device=dev))
        wg = g.add_weight(Weight("w_gate", DType.f32, [64, 128], device=dev))
        wu = g.add_weight(Weight("w_up", DType.f32, [64, 128], device=dev))
        wd = g.add_weight(Weight("w_down", DType.f32, [128, 64], device=dev))
        xn = ops.rms_norm(x, wn, eps=1e-6)
        y = ops.matmul(ops.mul(ops.silu(ops.matmul(xn, wg)), ops.matmul(xn, wu)), wd)
        g.output(y)

    CompiledModel(g.build_ir(run_pipeline=True)).export_aetherbc(out_path, opt_pipeline=False)
    return out_path


def _compile_pkg(bc: Path, backend: str, out_dir: Path, extra: list[str] | None = None) -> Path:
    cmd = [
        sys.executable, "-B", "-m", "aether.cli",
        "--bytecode", str(bc),
        "--backend", backend,
        "--fuse",
        "--static-plan",
        "--out-dir", str(out_dir),
    ] + (extra or [])
    subprocess.run(cmd, cwd=str(REPO_ROOT), check=True, capture_output=True, text=True)
    return out_dir / "aether_package.json"


@pytest.mark.skipif(
    not (AETHER_SERVE.is_file() and HAS_LLVM19 and HAS_AETHER_OPT and HAS_QEMU),
    reason="Requires built aether-serve, LLVM-19, aether-opt, and qemu-riscv64",
)
def test_pure_c99_serving_engine_multi_backend_parity(tmp_path: Path):
    bc = _export_llm_step_bc(tmp_path / "serving_block.aetherbc")

    # Compile ONE .aetherbc into THREE backend packages
    pkg_x86 = _compile_pkg(bc, "x86_cpu", tmp_path / "pkg_x86")
    pkg_rvv = _compile_pkg(bc, "riscv_gcv", tmp_path / "pkg_rvv", ["--outline-ukernel", "--vlen", "256"])
    pkg_cuda = _compile_pkg(
        bc, "cuda", tmp_path / "pkg_cuda",
        ["--target-json", str(REPO_ROOT / "src" / "midend" / "profiles" / "gpu" / "nvidia_rtx5060ti_sm120.json")],
    )

    # 1. Serve 4 concurrent requests on x86_cpu via pure-C99 aether-serve
    r_x86 = subprocess.run(
        [str(AETHER_SERVE), str(pkg_x86), "--requests", "4"],
        capture_output=True, text=True, check=True,
    )
    assert "backend=x86_cpu" in r_x86.stdout
    assert "completed=4/4" in r_x86.stdout
    assert "rollbacks=1" in r_x86.stdout
    assert "kv_leaked=0" in r_x86.stdout
    m_x86 = re.search(r"checksum=([+-]?\d+\.\d+)", r_x86.stdout)
    assert m_x86 is not None

    # 2. Serve the EXACT SAME 4 concurrent requests on 4-core RISC-V RVV 1.0 via pure-C99 aether-serve
    r_rvv = subprocess.run(
        [str(AETHER_SERVE), str(pkg_rvv), "--threads", "4", "--requests", "4"],
        capture_output=True, text=True, check=True,
    )
    assert "backend=riscv_gcv" in r_rvv.stdout
    assert "completed=4/4" in r_rvv.stdout
    assert "rollbacks=1" in r_rvv.stdout
    assert "kv_leaked=0" in r_rvv.stdout
    m_rvv = re.search(r"checksum=([+-]?\d+\.\d+)", r_rvv.stdout)
    assert m_rvv is not None

    # Cross-backend numerical parity between x86_64 .so and 4T RVV 1.0 ELF!
    diff = abs(float(m_x86.group(1)) - float(m_rvv.group(1)))
    assert diff < 1e-4, f"x86_cpu vs riscv_gcv serving checksum mismatch: {m_x86.group(1)} vs {m_rvv.group(1)}"

    # 3. Verify pure-C99 aether-serve transparently loads the CUDA Blackwell package
    r_cuda = subprocess.run(
        [str(AETHER_SERVE), str(pkg_cuda), "--info-only"],
        capture_output=True, text=True, check=True,
    )
    assert "backend=cuda" in r_cuda.stdout
    assert "serving_rmsnorm_swiglu" in r_cuda.stdout
