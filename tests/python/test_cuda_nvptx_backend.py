"""Offline & Cross-Compilation Verification for Aether NVIDIA CUDA NVPTX64 Backend.

Proves that AetherCompiler's pluggable CUDA backend:
1. Consumes Contract #2 (.mid.mlir + .midend_manifest.json) cleanly without
   modifying frontend or midend passes.
2. Uses LLVM-19 clang-19 --target=nvptx64-nvidia-cuda (no local nvcc needed)
   to generate genuine NVIDIA PTX 8.5 kernels (32x32 shared-memory FP32 GEMM
   and zero-materialization FP8 E4M3FN Block-128 GEMM).
3. Links lib<stem>_cuda.so with dynamic libcuda.so.1 driver API loader.
4. Integrates cleanly with unified `aether-compile --backend cuda` and pure-C
   `runtime/aether-run` package loading.
5. Contract #2 validator rejects leaked `@aether_cuda_*` symbols.
"""
from __future__ import annotations

import json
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


HAS_LLVM19 = (
    shutil.which("clang-19") is not None
    or Path("/usr/lib/llvm-19/bin/clang-19").exists()
)
HAS_AETHER_OPT = (REPO_ROOT / "build" / "bin" / "aether-opt").exists()
HAS_AETHER_RUN = (REPO_ROOT / "build" / "bin" / "aether-run").exists()


def _export_swiglu_bc(out_path: Path) -> Path:
    from aether.dtype import DType, DeviceRef
    from aether.graph import Graph, TensorType, Weight, ops
    from aether.nn import CompiledModel

    dev = DeviceRef.CPU(0)
    with Graph("cuda_swiglu_mlp", [TensorType(DType.f32, [32, 64], device=dev)]) as g:
        x = g.inputs[0]
        w_gate = g.add_weight(Weight("w_gate", DType.f32, [64, 128], device=dev))
        w_up = g.add_weight(Weight("w_up", DType.f32, [64, 128], device=dev))
        w_down = g.add_weight(Weight("w_down", DType.f32, [128, 64], device=dev))
        y = ops.matmul(ops.mul(ops.silu(ops.matmul(x, w_gate)), ops.matmul(x, w_up)), w_down)
        g.output(y)

    CompiledModel(g.build_ir(run_pipeline=True)).export_aetherbc(out_path, opt_pipeline=True)
    return out_path


def _export_fp8_gemm_bc(out_path: Path) -> Path:
    from aether.dtype import DType, DeviceRef
    from aether.graph import Graph, TensorType, Weight, ops
    from aether.nn import CompiledModel

    dev = DeviceRef.CPU(0)
    with Graph("cuda_fp8_b128_gemm", [TensorType(DType.f32, [32, 256], device=dev)]) as g:
        x = g.inputs[0]
        w_q = g.add_weight(Weight("w_q", DType.fp8_e4m3fn, [256, 128], device=dev))
        w_s = g.add_weight(Weight("w_s", DType.f32, [2, 1], device=dev))
        w_f32 = ops.quant_dequantize(
            w_q, w_s,
            scheme="fp8_block",
            bits=8,
            group_shape=[128, 128],
            out_shape=[256, 128],
            out_dtype=DType.f32,
        )
        y = ops.matmul(x, w_f32)
        g.output(y)

    CompiledModel(g.build_ir(run_pipeline=True)).export_aetherbc(out_path, opt_pipeline=False)
    return out_path


def test_cuda_target_specs_and_contract_guard(tmp_path: Path):
    from midend.run_midend import MIDEND_CONTRACT_VERSION, validate_midend_contract

    for fname in ("nvidia_rtx5060ti_sm120.json", "nvidia_rtx_pro6000_sm120.json"):
        p = REPO_ROOT / "src" / "midend" / "profiles" / "gpu" / fname
        assert p.is_file(), f"Missing target spec {p}"
        data = json.loads(p.read_text(encoding="utf-8"))
        assert "target_id" in data and "compute" in data and "memory_tiers" in data

    bad_cuda = tmp_path / "bad_cuda.mid.mlir"
    bad_cuda.write_text(
        "module {\n  func.func private @aether_cuda_gemm_f32(memref<?x?xf32>)\n}\n",
        encoding="utf-8",
    )
    m_cuda = tmp_path / "bad_cuda.midend_manifest.json"
    m_cuda.write_text(
        json.dumps({"midend_contract_version": MIDEND_CONTRACT_VERSION, "mid_mlir_path": str(bad_cuda)}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="leaked backend token"):
        validate_midend_contract(m_cuda)


@pytest.mark.skipif(not (HAS_LLVM19 and HAS_AETHER_OPT), reason="Requires LLVM-19 clang-19 and built aether-opt")
def test_cuda_nvptx_swiglu_and_fp8_compile(tmp_path: Path):
    from midend.run_midend import compile_aetherbc_to_midend
    from backends.cuda.compile_cuda import compile_midend_to_cuda

    # 1. FP32 SwiGLU MLP -> Midend Contract #2 -> CUDA NVPTX64 Backend
    bc_fp32 = _export_swiglu_bc(tmp_path / "swiglu.aetherbc")
    mid_fp32 = compile_aetherbc_to_midend(bc_fp32, tmp_path / "mid_fp32", fuse=True, static_plan=True)
    abi_fp32 = compile_midend_to_cuda(mid_fp32["midend_manifest_path"], tmp_path / "cuda_fp32")

    assert Path(abi_fp32["shared_library"]).is_file()
    ptx_path = Path(abi_fp32["ptx_path"])
    assert ptx_path.is_file()
    ptx_text = ptx_path.read_text(encoding="utf-8")
    assert ".version 8." in ptx_text
    assert ".target sm_89" in ptx_text
    assert ".visible .entry aether_ptx_gemm_f32" in ptx_text
    assert ".visible .entry aether_ptx_gemm_tf32_mma" in ptx_text
    assert ".visible .entry aether_ptx_fp8_e4m3_gemm_b128" in ptx_text
    assert ".visible .entry aether_ptx_rmsnorm_f32" in ptx_text
    assert ".visible .entry aether_ptx_swiglu_f32" in ptx_text
    assert ".visible .entry aether_ptx_softmax_f32" in ptx_text
    assert ".visible .entry aether_ptx_flash_attention_f32" in ptx_text
    assert "mma.sync.aligned.m16n8k8" in ptx_text
    assert abi_fp32["ptx_mma_insns"] >= 32
    assert "fma.rn.f32" in ptx_text
    assert "bar.sync" in ptx_text
    assert "st.shared.f32" in ptx_text
    assert abi_fp32["outlined_cuda_fp32_calls"] == 2  # gate+up horizontally fused + down
    assert abi_fp32["outlined_cuda_fp8_calls"] == 0
    assert abi_fp32["ptx_fma_insns"] >= 32

    # 2. FP8 E4M3FN Block-128 GEMM -> Midend Contract #2 -> CUDA NVPTX64 Backend
    bc_fp8 = _export_fp8_gemm_bc(tmp_path / "fp8_gemm.aetherbc")
    mid_fp8 = compile_aetherbc_to_midend(
        bc_fp8,
        tmp_path / "mid_fp8",
        fuse=True,
        fuse_dequant_matmul=True,
        static_plan=True,
    )
    abi_fp8 = compile_midend_to_cuda(mid_fp8["midend_manifest_path"], tmp_path / "cuda_fp8")
    assert Path(abi_fp8["shared_library"]).is_file()
    assert abi_fp8["outlined_cuda_fp8_calls"] == 1
    assert abi_fp8["outlined_cuda_fp32_calls"] == 0


@pytest.mark.skipif(not (HAS_LLVM19 and HAS_AETHER_OPT), reason="Requires LLVM-19 clang-19 and built aether-opt")
def test_unified_cli_cuda_package_and_c_runtime_inspect(tmp_path: Path):
    bc = _export_swiglu_bc(tmp_path / "cli_cuda.aetherbc")
    out_dir = tmp_path / "pkg_cuda"
    cmd = [
        sys.executable, "-B", "-m", "aether.cli",
        "--bytecode", str(bc),
        "--backend", "cuda",
        "--target-json", str(REPO_ROOT / "src" / "midend" / "profiles" / "gpu" / "nvidia_rtx5060ti_sm120.json"),
        "--fuse",
        "--static-plan",
        "--out-dir", str(out_dir),
    ]
    res = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, check=True)
    pkg_path = out_dir / "aether_package.json"
    assert pkg_path.is_file(), f"Missing package json; stdout={res.stdout}"
    pkg = json.loads(pkg_path.read_text(encoding="utf-8"))
    assert pkg["package_version"] == "aether.package.v1"
    assert pkg["backend"] == "cuda"
    assert (out_dir / pkg["artifact_path"]).is_file()
    assert (out_dir / pkg["ptx_path"]).is_file()

    if HAS_AETHER_RUN:
        aether_run = REPO_ROOT / "build" / "bin" / "aether-run"
        run_res = subprocess.run(
            [str(aether_run), str(pkg_path)],
            capture_output=True,
            text=True,
            check=True,
        )
        assert "backend          : cuda" in run_res.stdout
        assert "cuda_swiglu_mlp" in run_res.stdout
