"""Route F Verification: CUDA v3 Full-Graph Outlining, CSE Zero-Fill Fusion,
12-Kernel NVPTX64 PTX 8.5 Emission, CUDA Graph + Ragged PagedAttention ABI Symbols."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

HAS_LLVM19 = shutil.which("clang-19") is not None or Path("/usr/lib/llvm-19/bin/clang-19").exists()
HAS_AETHER_OPT = (REPO_ROOT / "build" / "compiler" / "tools" / "aether-opt" / "aether-opt").exists()


@pytest.mark.skipif(not (HAS_LLVM19 and HAS_AETHER_OPT), reason="Requires LLVM-19 and aether-opt")
def test_cuda_v3_full_graph_cse_zerofill_and_12_ptx_kernels(tmp_path: Path):
    from aether.dtype import DType, DeviceRef
    from aether.graph import Graph, TensorType, Weight, ops
    from aether.nn import CompiledModel

    dev = DeviceRef.CPU(0)
    with Graph("f_full_transformer_ffn", [TensorType(DType.f32, [4, 128], device=dev)]) as g:
        x = g.inputs[0]
        wn = g.add_weight(Weight("w_norm", DType.f32, [128], device=dev))
        wg = g.add_weight(Weight("w_gate", DType.f32, [128, 256], device=dev))
        wu = g.add_weight(Weight("w_up", DType.f32, [128, 256], device=dev))
        wd = g.add_weight(Weight("w_down", DType.f32, [256, 128], device=dev))
        h = ops.rms_norm(x, wn, eps=1e-6)
        gate = ops.matmul(h, wg)
        up = ops.matmul(h, wu)
        act = ops.mul(ops.silu(gate), up)
        down = ops.matmul(act, wd)
        out = ops.add(x, down)
        g.output(out)

    bc = tmp_path / "ffn.aetherbc"
    CompiledModel(g.build_ir(run_pipeline=True)).export_aetherbc(bc, opt_pipeline=False)

    pkg_dir = tmp_path / "pkg_cuda"
    subprocess.run(
        [
            sys.executable, "-B", "-m", "aether.cli",
            "--bytecode", str(bc),
            "--backend", "cuda",
            "--fuse",
            "--static-plan",
            "--out-dir", str(pkg_dir),
        ],
        cwd=str(REPO_ROOT),
        check=True,
        capture_output=True,
        text=True,
    )

    abi_path = next(pkg_dir.rglob("*.cuda.runtime_abi.json"))
    abi = json.loads(abi_path.read_text(encoding="utf-8"))
    assert abi["outlined_cuda_calls"] == 6
    assert abi["outlined_cuda_fp32_calls"] == 3
    assert abi["outlined_cuda_rmsnorm_calls"] == 1
    assert abi["outlined_cuda_swiglu_calls"] == 2  # SwiGLU + Residual Add
    assert abi["cuda_full_graph"] is True

    # Verify CSE zero-fill fusion eliminated all CPU linalg.fill and memref.copy ops!
    cuda_mlir = next(pkg_dir.rglob("*.cuda.mlir")).read_text(encoding="utf-8")
    assert "linalg.fill" not in cuda_mlir
    assert "memref.copy" not in cuda_mlir
    assert cuda_mlir.count("@aether_cuda_gemm_f32_zero") >= 3
    assert "@aether_cuda_add_f32" in cuda_mlir
    assert "@aether_cuda_copy_f32" in cuda_mlir
    assert "aether.cuda_full_graph = true" in cuda_mlir
    assert "aether.cuda_remaining_cpu_ops = 0" in cuda_mlir

    # Verify all 12 NVPTX64 PTX 8.5 kernels are emitted cleanly
    ptx = next(pkg_dir.rglob("*.ptx")).read_text(encoding="utf-8")
    for kernel in [
        "aether_ptx_gemm_tf32_mma",
        "aether_ptx_gemm_f32",
        "aether_ptx_gemv_f32",
        "aether_ptx_fp8_e4m3_gemm_b128",
        "aether_ptx_rmsnorm_f32",
        "aether_ptx_silu_f32",
        "aether_ptx_swiglu_f32",
        "aether_ptx_add_f32",
        "aether_ptx_mul_f32",
        "aether_ptx_softmax_f32",
        "aether_ptx_flash_attention_f32",
        "aether_ptx_ragged_paged_attention_f32",
        "aether_ptx_f32_to_bf16",
        "aether_ptx_f32_to_fp8_e4m3",
        "aether_ptx_gemm_bf16_mma",
        "aether_ptx_gemm_fp8_e4m3_mma",
        "aether_ptx_gemv_f32_bf16",
        "aether_ptx_gemv_f32_fp8_b128",
        "aether_ptx_rope_f32",
        "aether_ptx_kv_append_f32",
    ]:
        assert f".visible .entry {kernel}(" in ptx

    # Verify CUDA v3 Driver Runtime exports Graph + Chain + Ragged PagedAttention symbols
    so_path = next(pkg_dir.rglob("lib*_cuda.so"))
    nm_out = subprocess.run(["nm", "-D", str(so_path)], capture_output=True, text=True, check=True).stdout
    for sym in [
        "aether_cuda_begin_step",
        "aether_cuda_try_replay_graph",
        "aether_cuda_end_step",
        "aether_cuda_begin_chain",
        "aether_cuda_try_replay_chain",
        "aether_cuda_end_chain",
        "aether_cuda_kv_pool_sync",
        "aether_cuda_ragged_paged_attention_f32",
        "aether_cuda_get_stats",
        "aether_cuda_bench_bf16_gemm",
        "aether_cuda_bench_fp8_gemm",
        "aether_cuda_bench_bf16_gemv",
        "aether_cuda_bench_fp8_gemv",
        "aether_cuda_llm_create",
        "aether_cuda_llm_load_layer_weights",
        "aether_cuda_llm_bench_decode",
        "aether_cuda_llm_destroy",
    ]:
        assert sym in nm_out


@pytest.mark.skipif(not (HAS_LLVM19 and HAS_AETHER_OPT), reason="Requires LLVM-19 and aether-opt")
def test_cuda_v4_ptx_contains_bf16_fp8_mma_and_cp_async(tmp_path: Path):
    clang = shutil.which("clang-19") or "/usr/lib/llvm-19/bin/clang-19"
    ptx_out = tmp_path / "v4.ptx"
    subprocess.run(
        [clang, "--target=nvptx64-nvidia-cuda", "-march=sm_89", "-O3", "-S", "-x", "c",
         str(REPO_ROOT / "backends/cuda/runtime/aether_cuda_kernels.c"), "-o", str(ptx_out)],
        check=True,
    )
    ptx = ptx_out.read_text(encoding="utf-8")
    assert ptx.count(".visible .entry ") == 20
    assert "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32" in ptx
    assert "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32" in ptx
    assert "cp.async.cg.shared.global" in ptx
    assert "cvt.rn.satfinite.e4m3x2.f32" in ptx
