"""Backend Alignment & Cleanliness Verification Suite (CUDA / RISC-V / NPU / x86):
1. Zero stale historical path references inside `src/backends/`.
2. CUDA alignment on dynamic `qwen4_dyn`: 0 `.local` spills, 0 `.extern`, exact
   `outlined_cuda_custom_calls` & `custom_symbols` surfaced in `.cuda.runtime_abi.json`.
3. CUDA auto-codegen on `aether_conv_reduce_transfer.mlir`: emits 5 auto kernels
   (including 2 warp-shuffle reductions).
4. NPU ISA alignment on `qwen4_dyn` + minimal manifest without `"abi"` key.
5. RISC-V RVV microkernel outlining & NPU cmdstream passes run cleanly on both
   `aether_conv_reduce_transfer.mlir` and `aether_midend_complete_ops.mlir`.
"""
from __future__ import annotations

import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
MOPT = "/usr/lib/llvm-19/bin/mlir-opt"


def _aether_opt() -> str | None:
    cand = REPO_ROOT / "build" / "bin" / "aether-opt"
    return str(cand) if cand.is_file() else shutil.which("aether-opt")


def _has_tools() -> bool:
    return bool(_aether_opt() and Path(MOPT).is_file() and shutil.which("clang-19"))


def test_backends_zero_stale_path_comments():
    stale_pat = re.compile(
        r"midend-riscv/|(?<!src/)backends/(?:cuda|riscv|x86_cpu|npu_sim|npu_isa)"
        r"|(?<!src/frontend/)python/aether/|(?<!src/midend/)(?<!\w)targets/"
    )
    hits = []
    for f in sorted((REPO_ROOT / "src" / "backends").rglob("*")):
        if f.is_file() and f.suffix in (".cpp", ".c", ".inc", ".h", ".td", ".py"):
            for idx, line in enumerate(f.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
                if stale_pat.search(line):
                    hits.append(f"{f.relative_to(REPO_ROOT)}:{idx}: {line.strip()}")
    assert not hits, "Stale path references found in src/backends/:\n" + "\n".join(hits)


@pytest.mark.skipif(not _has_tools(), reason="LLVM-19 tools or aether-opt unavailable")
def test_cuda_and_npu_custom_symbol_and_zero_spill_alignment(tmp_path: Path):
    src_dir = str(REPO_ROOT / "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    from aether.dtype import DType, DeviceRef
    from aether.graph import Graph, SymbolicDim, TensorType
    from aether.models.qwen4_moe import Qwen4MoeConfig, Qwen4MoeForCausalLM
    from aether.nn import CompiledModel
    from midend.run_midend import compile_aetherbc_to_midend
    from backends.cuda.compile_cuda import compile_midend_to_cuda
    from backends.npu.isa.compile_npu_isa import compile_midend_to_npu_isa

    dev = DeviceRef.NPU(0)
    B, S = SymbolicDim("B"), SymbolicDim("S")
    m = Qwen4MoeForCausalLM(Qwen4MoeConfig.tiny(), dtype=DType.f32, device=dev)
    with Graph("qwen4_dyn_align", [TensorType(DType.i64, [B, S], device=dev)]) as g:
        g.output(m(g.inputs[0]))

    bc = tmp_path / "qwen4_dyn_align.aetherbc"
    CompiledModel(g.build_ir(run_pipeline=True)).export_aetherbc(bc, opt_pipeline=True)
    mid = compile_aetherbc_to_midend(bc, tmp_path / "mid", fuse=True, static_plan=True)

    # CUDA backend alignment
    abi = compile_midend_to_cuda(
        mid["midend_manifest_path"], tmp_path / "cu",
        fuse_horizontal_mlp=True, fuse_horizontal_qkv=True, fuse_add_rmsnorm=True,
        auto_codegen=True,
    )
    assert abi["outlined_cuda_custom_calls"] == 12
    assert set(abi["custom_symbols"]) == {
        "aether.qwen4_gated_deltanet",
        "aether.qwen4_full_gqa",
        "aether.qwen4_moe_route_dispatch",
        "aether.qwen4_moe_combine",
    }
    assert abi["auto_codegen_gpu_kernels"] > 0
    ptx = Path(abi["ptx_path"]).read_text(encoding="utf-8")
    assert ".extern" not in ptx
    spills = [seg.split("(")[0].strip() for seg in ptx.split(".visible .entry ")[1:] if ".local" in seg]
    assert not spills, f"Unexpected PTX register spills: {spills}"

    # NPU ISA backend alignment
    npu_res = compile_midend_to_npu_isa(mid["midend_manifest_path"], tmp_path / "npu")
    assert set(npu_res["custom_symbols"]) == set(abi["custom_symbols"])

    # Minimal manifest without "abi" key must not raise KeyError
    min_man = tmp_path / "min_manifest.json"
    min_man.write_text(json.dumps({
        "func_name": "qwen4_dyn_align",
        "mid_mlir_path": mid["mid_mlir_path"],
        "num_user_inputs": 1,
    }), encoding="utf-8")
    npu_min = compile_midend_to_npu_isa(min_man, tmp_path / "npu_min")
    assert Path(npu_min["firmware_path"]).is_file()


@pytest.mark.skipif(not _has_tools(), reason="LLVM-19 tools or aether-opt unavailable")
def test_all_backend_mlir_passes_accept_new_midend_ops(tmp_path: Path):
    aopt = _aether_opt()
    for name in ("aether_midend_complete_ops.mlir", "aether_conv_reduce_transfer.mlir"):
        src = REPO_ROOT / "tests" / "mlir" / "Conversion" / name
        lin = tmp_path / f"{name}.lin.mlir"
        buf = tmp_path / f"{name}.buf.mlir"
        subprocess.run([aopt, str(src), "--aether-to-linalg", "-o", str(lin)], check=True)
        subprocess.run([
            MOPT, str(lin),
            "--one-shot-bufferize=bufferize-function-boundaries function-boundary-type-conversion=identity-layout-map",
            "-o", str(buf),
        ], check=True)
        for flag in (
            "--aether-outline-cuda-kernels",
            "--aether-gpu-auto-codegen",
            "--aether-outline-rvv-microkernel",
            "--aether-emit-npu-cmdstream",
        ):
            r = subprocess.run([aopt, str(buf), flag], capture_output=True, text=True)
            assert r.returncode == 0, f"{name} failed {flag}:\n{r.stderr}"
            if name == "aether_conv_reduce_transfer.mlir" and flag == "--aether-gpu-auto-codegen":
                assert r.stdout.count("gpu.func @aether_auto_kernel_") == 5
