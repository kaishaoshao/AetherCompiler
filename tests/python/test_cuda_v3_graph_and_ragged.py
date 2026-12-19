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
if str(REPO_ROOT / "src" / "frontend" / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src" / "frontend" / "python"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

HAS_LLVM19 = shutil.which("clang-19") is not None or Path("/usr/lib/llvm-19/bin/clang-19").exists()
HAS_AETHER_OPT = (REPO_ROOT / "build" / "bin" / "aether-opt").exists()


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
        "aether_ptx_gemm_bf16_mma_m64",
        "aether_ptx_gemm_fp8_e4m3_mma_m64",
        "aether_ptx_add_rmsnorm_fused",
        "aether_ptx_swiglu_concat_fused",
        "aether_ptx_rope_and_kv_append_bf16",
        "aether_ptx_ragged_paged_attention_bf16",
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
    ]:
        assert sym in nm_out
    # Route I purity check: legacy Route G/G+ benchmark harness MUST NOT bloat compiled `.so`!
    for legacy_sym in [
        "aether_cuda_bench_bf16_gemm",
        "aether_cuda_llm_create",
        "aether_cuda_llm_bench_decode",
    ]:
        assert legacy_sym not in nm_out


@pytest.mark.skipif(not (HAS_LLVM19 and HAS_AETHER_OPT), reason="Requires LLVM-19 and aether-opt")
def test_cuda_v4_ptx_contains_bf16_fp8_mma_and_cp_async(tmp_path: Path):
    clang = shutil.which("clang-19") or "/usr/lib/llvm-19/bin/clang-19"
    ptx_out = tmp_path / "v4.ptx"
    subprocess.run(
        [clang, "--target=nvptx64-nvidia-cuda", "-march=sm_89", "-O3", "-S", "-x", "c",
         str(REPO_ROOT / "src/backends/cuda/runtime/aether_cuda_kernels.c"), "-o", str(ptx_out)],
        check=True,
    )
    ptx = ptx_out.read_text(encoding="utf-8")
    assert ptx.count(".visible .entry ") == 49
    for sym in (
        "aether_ptx_mlir_paged_attention_bf16_gqa128",
        "aether_ptx_gemm_fp8_mma_m64n32_f32in",
        "aether_ptx_gemm_fp8_mma_m64n16_swiglu_f32in",
        "aether_ptx_rmsnorm_d128_warp_f32",
        "aether_ptx_add_rmsnorm_out_f32_fp8",
        "aether_ptx_fused_qk_norm_rope_kv_write",
        "aether_ptx_reduce_splitk_add_rmsnorm_out_f32_fp8",
        "aether_ptx_gemm_bf16_mma_m64_argmax",
        "aether_ptx_reduce_argmax_f32_i32",
        "aether_ptx_grouped_gemm_f32",
        "aether_ptx_grouped_gemv_bf16_f32",
        "aether_ptx_grouped_fp8_e4m3_mma_b128",
    ):
        assert sym in ptx, f"Missing Blackwell B=64 / MoE optimized kernel {sym}"
    # Verify ZERO local stack frame spills across all 42 PTX 8.5 kernels
    spills = [
        seg.splitlines()[0].split("(")[0].strip()
        for seg in ptx.split(".visible .entry ")[1:]
        if ".local" in seg
    ]
    assert not spills, f"Found .local register spills in PTX kernels: {spills}"
    assert "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32" in ptx
    assert "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32" in ptx
    assert "cp.async.cg.shared.global" in ptx
    assert "cvt.rn.satfinite.e4m3x2.f32" in ptx
    assert "cvt.rn.f16x2.e4m3x2" in ptx
    for hp_kernel in [
        "aether_ptx_gemv_f32_fp8_b128_gate_up_swiglu",
        "aether_ptx_gemv_f32_fp8_b128_qkv",
        "aether_ptx_gemm_fp8_e4m3_mma_m64_splitk",
        "aether_ptx_reduce_splitk_f32",
        "aether_ptx_mlir_paged_kv_write_bf16",
        "aether_ptx_mlir_paged_attention_bf16",
        "aether_ptx_mlir_embed_f32",
        "aether_ptx_mlir_neox_rope_f32",
        "aether_ptx_argmax_f32_i32",
    ]:
        assert f".visible .entry {hp_kernel}(" in ptx



@pytest.mark.skipif(not (HAS_LLVM19 and HAS_AETHER_OPT), reason="Requires LLVM-19 and aether-opt")
def test_mlir_compiler_horizontal_mlp_and_add_rmsnorm_fusion(tmp_path: Path):
    """Prove MLIR compiler pass `--aether-outline-cuda-kernels` genuinely fuses
    Gate+Up+SwiGLU and Add+RMSNorm directly from `.mid.mlir` IR (no hardcoded models!)."""
    from aether.dtype import DType, DeviceRef
    from aether.graph import Graph, TensorType, Weight, ops
    from aether.nn import CompiledModel
    from midend.run_midend import compile_aetherbc_to_midend

    dev = DeviceRef.CPU(0)
    with Graph("compiler_fusion_2layer", [TensorType(DType.f32, [16, 128], device=dev)]) as g:
        x = g.inputs[0]
        wn1 = g.add_weight(Weight("wn1", DType.f32, [128], device=dev))
        wg1 = g.add_weight(Weight("wg1", DType.f32, [128, 256], device=dev))
        wu1 = g.add_weight(Weight("wu1", DType.f32, [128, 256], device=dev))
        wd1 = g.add_weight(Weight("wd1", DType.f32, [256, 128], device=dev))
        wn2 = g.add_weight(Weight("wn2", DType.f32, [128], device=dev))
        h1 = ops.rms_norm(x, wn1, eps=1e-6)
        act1 = ops.mul(ops.silu(ops.matmul(h1, wg1)), ops.matmul(h1, wu1))
        res1 = ops.add(x, ops.matmul(act1, wd1))
        h2 = ops.rms_norm(res1, wn2, eps=1e-6)
        g.output(h2)

    bc = tmp_path / "fusion2l.aetherbc"
    CompiledModel(g.build_ir(run_pipeline=True)).export_aetherbc(bc, opt_pipeline=False)
    manifest = compile_aetherbc_to_midend(bc, tmp_path / "mid", fuse=True, static_plan=True)

    aether_opt = str(REPO_ROOT / "build" / "bin" / "aether-opt")
    res = subprocess.run(
        [
            aether_opt,
            manifest["mid_mlir_path"],
            "--aether-outline-cuda-kernels=fuse-horizontal-mlp=true fuse-add-rmsnorm=true",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    ir = res.stdout
    assert "aether.outlined_cuda_fused_gate_up_swiglu_calls = 1 : i64" in ir
    assert "aether.outlined_cuda_fused_add_rmsnorm_calls = 1 : i64" in ir
    assert "call @aether_cuda_fused_gate_up_swiglu_f32(" in ir
    assert "call @aether_cuda_add_rmsnorm_f32(" in ir
    assert "aether.cuda_full_graph = true" in ir


@pytest.mark.skipif(not (HAS_LLVM19 and HAS_AETHER_OPT), reason="Requires LLVM-19 and aether-opt")
def test_mlir_compiler_moe_grouped_matmul_cuda_outlining(tmp_path: Path):
    """Prove 3-layer compilation of sparse 3D MoE `aether.grouped_matmul` lowers cleanly
    to 100% GPU-outlined `@aether_cuda_grouped_matmul_i32_f32` calls with zero CPU fallback."""
    from aether.dtype import DType, DeviceRef
    from aether.graph import Graph, SymbolicDim, TensorType, Weight, ops
    from aether.nn import CompiledModel
    from midend.run_midend import compile_aetherbc_to_midend
    from backends.cuda.compile_cuda import compile_midend_to_cuda

    dev = DeviceRef.CPU(0)
    M = SymbolicDim("M")
    wg = Weight("moe.w_gate", DType.f32, [8, 64, 32], device=dev)
    wu = Weight("moe.w_up", DType.f32, [8, 64, 32], device=dev)
    wd = Weight("moe.w_down", DType.f32, [8, 32, 64], device=dev)
    with Graph(
        "moe_cuda_unit",
        [TensorType(DType.f32, [M, 64], device=dev), TensorType(DType.i32, [9], device=dev)],
    ) as g:
        ops.assume(M, "le", 32)
        x, off = g.inputs
        gate = ops.grouped_matmul(x, g.add_weight(wg), off)
        up = ops.grouped_matmul(x, g.add_weight(wu), off)
        act = ops.silu(gate) * up
        out = ops.grouped_matmul(act, g.add_weight(wd), off)
        g.output(out)

    bc = tmp_path / "moe_unit.aetherbc"
    CompiledModel(g.build_ir(run_pipeline=True)).export_aetherbc(bc, opt_pipeline=True)
    mid = compile_aetherbc_to_midend(bc, tmp_path / "mid", fuse=True, static_plan=True)
    abi = compile_midend_to_cuda(
        mid["midend_manifest_path"], tmp_path / "cu",
        fuse_horizontal_mlp=True, fuse_horizontal_qkv=True, fuse_add_rmsnorm=True,
    )
    assert abi["cuda_full_graph"] is True
    assert abi["cuda_remaining_cpu_ops"] == 0
    assert abi["outlined_cuda_grouped_matmul_calls"] == 3
    ir = (tmp_path / "cu" / "moe_unit.cuda.mlir").read_text(encoding="utf-8")
    assert ir.count("call @aether_cuda_grouped_matmul_i32_f32(") == 3
    assert "call @aether_cuda_swiglu_f32(" in ir
    assert "linalg.fill" not in ir


@pytest.mark.skipif(not (HAS_LLVM19 and HAS_AETHER_OPT), reason="Requires LLVM-19 and aether-opt")
def test_mlir_gpu_auto_codegen_arbitrary_untemplated_ops_to_ptx85(tmp_path: Path):
    """Prove `--aether-gpu-auto-codegen` lowers arbitrary un-templated ops (GELU, Sub, Sigmoid,
    ReLU, Tanh) directly from MLIR `linalg.generic -> gpu.module -> NVVM -> PTX 8.5` with
    ZERO handwritten kernels, ZERO `.extern` libdevice calls, ZERO `.local` spills, and full-graph GPU lowering."""
    from aether.dtype import DType, DeviceRef
    from aether.graph import Graph, SymbolicDim, TensorType, Weight, ops
    from aether.nn import CompiledModel
    from midend.run_midend import compile_aetherbc_to_midend
    from backends.cuda.compile_cuda import compile_midend_to_cuda

    dev = DeviceRef.CPU(0)
    M = SymbolicDim("M")
    w = Weight("auto.w", DType.f32, [64, 128], device=dev)
    with Graph(
        "auto_cg_unit",
        [TensorType(DType.f32, [M, 64], device=dev), TensorType(DType.f32, [M, 128], device=dev)],
    ) as g:
        ops.assume(M, "le", 32)
        x, b = g.inputs
        h = x @ g.add_weight(w)
        out = ops.add(ops.sigmoid(ops.sub(ops.gelu(h), b)), ops.tanh(ops.relu(h)))
        g.output(out)

    bc = tmp_path / "auto_cg.aetherbc"
    CompiledModel(g.build_ir(run_pipeline=True)).export_aetherbc(bc, opt_pipeline=True)
    mid = compile_aetherbc_to_midend(bc, tmp_path / "mid", fuse=True, static_plan=True)
    abi = compile_midend_to_cuda(mid["midend_manifest_path"], tmp_path / "cu", auto_codegen=True)

    assert abi["cuda_full_graph"] is True
    assert abi["cuda_remaining_cpu_ops"] == 0
    assert abi["auto_codegen_gpu_kernels"] >= 1
    assert abi["outlined_cuda_fp32_calls"] == 1

    ptx = Path(abi["ptx_path"]).read_text(encoding="utf-8")
    assert ".visible .entry aether_auto_kernel_0(" in ptx
    assert ".extern" not in ptx, "Auto-codegen PTX must be 100% self-contained (zero libdevice .extern)"
    spills = [
        seg.splitlines()[0].split("(")[0].strip()
        for seg in ptx.split(".visible .entry ")[1:]
        if ".local" in seg
    ]
    assert not spills, f"Found .local spills in auto-codegen PTX: {spills}"

    nm_out = subprocess.run(["nm", "-D", abi["shared_library"]], capture_output=True, text=True, check=True).stdout
    assert "_mlir_ciface_aether_cuda_launch_auto_kernel" in nm_out
