#!/usr/bin/env python3
"""AetherCompiler Pluggable NVIDIA GPU (CUDA / LLVM-19 NVPTX64) Backend.

Strictly separated from Frontend and Midend:
  - Primary Backend API `compile_midend_to_cuda(midend_manifest_path, out_dir, ...)`:
    Consumes ONLY Contract #2 (`<stem>.mid.mlir` + `<stem>.midend_manifest.json`),
    runs `--aether-outline-cuda-kernels` (`libAetherBackendCUDA.a`), compiles
    `runtime/aether_cuda_kernels.c` directly to genuine NVIDIA PTX 8.5 via LLVM-19
    `clang-19 --target=nvptx64-nvidia-cuda -march=sm_89` (ZERO CUDA Toolkit needed!),
    and links host LLVM IR + embedded PTX + `cuda_driver_rt.c` (`dlopen("libcuda.so.1")`)
    into a self-contained `lib<stem>_cuda.so` runnable on any Ada / Hopper / Blackwell GPU!
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys

CUDA_DIR = Path(__file__).resolve().parent
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from midend.run_midend import (  # noqa: E402
    compile_aetherbc_to_midend,
    find_aether_opt,
    find_llvm_tool,
    validate_midend_contract,
)

KERNELS_C = CUDA_DIR / "runtime" / "aether_cuda_kernels.c"
DRIVER_RT_C = CUDA_DIR / "runtime" / "cuda_driver_rt.c"


def _emit_embedded_ptx_header(ptx_text: str, header_path: Path) -> None:
    lines = ["/* Auto-generated embedded NVIDIA PTX 8.5 kernel payload */",
             "static const char g_aether_cuda_ptx[] ="]
    for raw_line in ptx_text.splitlines():
        esc = raw_line.replace("\\", "\\\\").replace('"', '\\"')
        lines.append(f'  "{esc}\\n"')
    lines.append(";\n")
    header_path.write_text("\n".join(lines), encoding="utf-8")


def compile_midend_to_cuda(
    midend_manifest_path: str | Path,
    out_dir: str | Path,
    *,
    sm_arch: str = "sm_89",
    opt_level: str = "O3",
    aether_opt: str | None = None,
) -> dict:
    """Pure NVIDIA GPU Backend: Contract #2 (`.mid.mlir` + manifest) -> `lib<stem>_cuda.so` + `.ptx`."""
    manifest = validate_midend_contract(midend_manifest_path)
    mid_mlir_path = Path(manifest["mid_mlir_path"]).resolve()
    out_root = Path(out_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    stem = Path(manifest["bytecode_source"]).stem

    aether_opt_bin = find_aether_opt(aether_opt)
    mlir_opt_bin = find_llvm_tool("mlir-opt")
    mlir_translate_bin = find_llvm_tool("mlir-translate")
    clang_bin = find_llvm_tool("clang-19")

    # Stage B1: Outlining eligible FP32 & FP8 GEMMs -> CUDA GPU launch calls (`libAetherBackendCUDA.a`)
    cuda_mlir_path = out_root / f"{stem}.cuda.mlir"
    res_cuda = subprocess.run(
        [aether_opt_bin, str(mid_mlir_path), "--aether-outline-cuda-kernels"],
        capture_output=True, text=True, check=True,
    )
    cuda_mlir_path.write_text(res_cuda.stdout, encoding="utf-8")
    m_tot = re.search(r"aether\.outlined_cuda_calls\s*=\s*(\d+)", res_cuda.stdout)
    m_f32 = re.search(r"aether\.outlined_cuda_fp32_calls\s*=\s*(\d+)", res_cuda.stdout)
    m_fp8 = re.search(r"aether\.outlined_cuda_fp8_calls\s*=\s*(\d+)", res_cuda.stdout)
    cuda_full_graph = bool(re.search(r"aether\.cuda_full_graph\s*=\s*true", res_cuda.stdout))

    # Stage B2: Compile Device Kernels -> Genuine NVIDIA PTX 8.5 via LLVM-19 NVPTX64 (ZERO nvcc needed!)
    ptx_path = out_root / f"{stem}.{sm_arch}.ptx"
    subprocess.run(
        [
            clang_bin,
            "--target=nvptx64-nvidia-cuda",
            f"-march={sm_arch}",
            "-O3",
            "-S",
            "-x", "c",
            str(KERNELS_C),
            "-o", str(ptx_path),
        ],
        check=True,
    )
    ptx_text = ptx_path.read_text(encoding="utf-8")
    _emit_embedded_ptx_header(ptx_text, out_root / "aether_embedded_ptx.h")

    # Stage B3: Lower remaining host glue (RMSNorm / RoPE / SiLU / Softmax / FlashAttn) -> Host LLVM IR
    llvm_mlir_path = out_root / f"{stem}.cuda.llvm.mlir"
    subprocess.run(
        [
            mlir_opt_bin,
            str(cuda_mlir_path),
            "--convert-linalg-to-loops",
            "--expand-strided-metadata",
            "--lower-affine",
            "--convert-scf-to-cf",
            "--arith-expand",
            "--convert-math-to-llvm",
            "--convert-arith-to-llvm",
            "--finalize-memref-to-llvm",
            "--llvm-request-c-wrappers",
            "--convert-func-to-llvm",
            "--reconcile-unrealized-casts",
            "-o", str(llvm_mlir_path),
        ],
        check=True,
    )
    ll_path = out_root / f"{stem}.cuda.ll"
    subprocess.run(
        [mlir_translate_bin, "--mlir-to-llvmir", str(llvm_mlir_path), "-o", str(ll_path)],
        check=True,
    )

    # Stage B4: Link Host LLVM IR + Embedded PTX + Zero-Toolkit CUDA Driver RT (`dlopen("libcuda.so.1")`) -> `.so`
    so_path = out_root / f"lib{stem}_cuda.so"
    subprocess.run(
        [
            clang_bin,
            f"-{opt_level}",
            "-Wno-override-module",
            "-fPIC",
            "-shared",
            f"-I{out_root}",
            str(ll_path),
            str(DRIVER_RT_C),
            "-ldl",
            "-lm",
            "-o", str(so_path),
        ],
        check=True,
    )

    abi = dict(manifest["abi"])
    abi.update(manifest["memory_plan"])
    abi.update(manifest.get("flash_attention", {}))
    abi["backend"] = "cuda"
    abi["sm_arch"] = sm_arch
    abi["bytecode_source"] = manifest["bytecode_source"]
    abi["midend_manifest_path"] = str(Path(midend_manifest_path).resolve())
    abi["mid_mlir_path"] = str(mid_mlir_path)
    abi["ptx_path"] = str(ptx_path)
    abi["ptx_lines"] = len(ptx_text.splitlines())
    m_rms = re.search(r"aether\.outlined_cuda_rmsnorm_calls\s*=\s*(\d+)", res_cuda.stdout)
    m_swi = re.search(r"aether\.outlined_cuda_swiglu_calls\s*=\s*(\d+)", res_cuda.stdout)
    m_sm = re.search(r"aether\.outlined_cuda_softmax_calls\s*=\s*(\d+)", res_cuda.stdout)
    m_fa = re.search(r"aether\.outlined_cuda_flash_attn_calls\s*=\s*(\d+)", res_cuda.stdout)
    abi["ptx_fma_insns"] = sum(1 for l in ptx_text.splitlines() if "fma.rn.f32" in l)
    abi["ptx_mma_insns"] = sum(1 for l in ptx_text.splitlines() if "mma.sync.aligned.m16n8k8" in l)
    abi["shared_library"] = str(so_path)
    abi["outlined_cuda_calls"] = int(m_tot.group(1)) if m_tot else 0
    abi["outlined_cuda_fp32_calls"] = int(m_f32.group(1)) if m_f32 else 0
    abi["outlined_cuda_fp8_calls"] = int(m_fp8.group(1)) if m_fp8 else 0
    abi["outlined_cuda_rmsnorm_calls"] = int(m_rms.group(1)) if m_rms else 0
    abi["outlined_cuda_swiglu_calls"] = int(m_swi.group(1)) if m_swi else 0
    abi["outlined_cuda_softmax_calls"] = int(m_sm.group(1)) if m_sm else 0
    abi["outlined_cuda_flash_attn_calls"] = int(m_fa.group(1)) if m_fa else 0
    abi["cuda_full_graph"] = cuda_full_graph

    abi_path = out_root / f"{stem}.cuda.runtime_abi.json"
    abi_path.write_text(json.dumps(abi, indent=2), encoding="utf-8")
    abi["runtime_abi_path"] = str(abi_path)
    return abi


def compile_aetherbc_to_cuda(
    bytecode_path: str | Path,
    out_dir: str | Path,
    *,
    sm_arch: str = "sm_89",
    opt_level: str = "O3",
    fuse: bool = True,
    fuse_dequant_matmul: bool = False,
    flash_attention: bool = False,
    schedule_min_peak: bool = True,
    static_plan: bool = True,
    target_json: str | Path | None = None,
    aether_opt: str | None = None,
) -> dict:
    """2-Stage Facade: Stage 1 Midend (Contract #2) -> Stage 2 NVIDIA CUDA GPU Backend."""
    manifest = compile_aetherbc_to_midend(
        bytecode_path,
        out_dir,
        fuse=fuse,
        fuse_dequant_matmul=fuse_dequant_matmul,
        flash_attention=flash_attention,
        schedule_min_peak=schedule_min_peak,
        static_plan=static_plan,
        target_json=target_json,
        aether_opt=aether_opt,
    )
    return compile_midend_to_cuda(
        manifest["midend_manifest_path"],
        out_dir,
        sm_arch=sm_arch,
        opt_level=opt_level,
        aether_opt=aether_opt,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="AetherCompiler NVIDIA GPU (NVPTX64 + libcuda.so.1) Backend")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--midend-manifest")
    src.add_argument("--bytecode")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--sm-arch", default="sm_89")
    parser.add_argument("--opt-level", default="O3", choices=["O0", "O1", "O2", "O3"])
    parser.add_argument("--fuse-dequant-matmul", action="store_true")
    parser.add_argument("--flash-attention", action="store_true")
    args = parser.parse_args()
    if args.midend_manifest:
        abi = compile_midend_to_cuda(args.midend_manifest, args.out_dir, sm_arch=args.sm_arch, opt_level=args.opt_level)
    else:
        abi = compile_aetherbc_to_cuda(
            args.bytecode, args.out_dir, sm_arch=args.sm_arch, opt_level=args.opt_level,
            fuse_dequant_matmul=args.fuse_dequant_matmul, flash_attention=args.flash_attention,
        )
    print(json.dumps(abi, indent=2))


if __name__ == "__main__":
    main()
