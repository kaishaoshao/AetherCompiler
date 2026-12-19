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
REPO_ROOT = Path(__file__).resolve().parents[3]
for _p in (str(REPO_ROOT / "src"), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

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



def _emit_packed_entry_thunk(manifest: dict, out_path: Path) -> Path:
    """Generate a tiny C99 packed-argument thunk `aether_entry_packed(void **a)` so
    `libaether_rt.a` can invoke compiled `.aetherbc` graphs of ANY arity (1..384+ args,
    e.g., an entire 28-layer Transformer compiled into ONE `.aetherbc`) with zero libffi!"""
    abi = manifest["abi"]
    mp = manifest.get("memory_plan", {})
    c_sym = abi["c_symbol"]
    n_args = (
        len(abi.get("user_inputs", []))
        + len(abi.get("weight_args", []))
        + len(abi.get("outputs", []))
        + (1 if mp.get("sram_workspace_bytes", mp.get("workspace_bytes", 0)) > 0 else 0)
        + (1 if mp.get("ddr_workspace_bytes", 0) > 0 else 0)
    )
    params = ", ".join("void *" for _ in range(n_args))
    calls = ", ".join(f"a[{i}]" for i in range(n_args))
    code = (
        f"extern void {c_sym}({params});\n"
        f"void aether_entry_packed(void **a) {{\n"
        f"  {c_sym}({calls});\n"
        f"}}\n"
    )
    out_path.write_text(code, encoding="utf-8")
    return out_path



def _extract_and_lower_auto_gpu_module(
    cuda_mlir_text: str,
    out_root: Path,
    stem: str,
    sm_arch: str,
    mlir_opt_bin: str,
    mlir_translate_bin: str,
) -> tuple[str, str]:
    """If `--aether-gpu-auto-codegen` emitted `gpu.module @aether_auto_gpu_kernels`,
    compile it via MLIR NVVM -> LLVM-19 NVPTX64 -> PTX 8.5 (zero nvcc/libdevice)
    and return `(host_only_mlir, auto_ptx_entries)`."""
    marker = "gpu.module @aether_auto_gpu_kernels {"
    if marker not in cuda_mlir_text:
        return cuda_mlir_text, ""

    full_path = out_root / f"{stem}.with_gpu.mlir"
    full_path.write_text(cuda_mlir_text, encoding="utf-8")
    nvvm_path = out_root / f"{stem}.auto_nvvm.mlir"
    subprocess.run(
        [
            mlir_opt_bin,
            str(full_path),
            "--pass-pipeline=builtin.module(gpu.module(convert-scf-to-cf,expand-strided-metadata,lower-affine,convert-gpu-to-nvvm{use-bare-ptr-memref-call-conv=true},reconcile-unrealized-casts))",
            "-o",
            str(nvvm_path),
        ],
        check=True,
    )
    nvvm_text = nvvm_path.read_text(encoding="utf-8")
    # Extract balanced block of `gpu.module @aether_auto_gpu_kernels { ... }`
    start_idx = nvvm_text.index(marker)
    brace_start = nvvm_text.index("{", start_idx)
    depth = 0
    end_idx = brace_start
    for i in range(brace_start, len(nvvm_text)):
        ch = nvvm_text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                end_idx = i
                break
    inner_body = nvvm_text[brace_start + 1 : end_idx]

    dev_mlir = out_root / f"{stem}.auto_dev.mlir"
    dev_mlir.write_text("module {\n" + inner_body + "\n}\n", encoding="utf-8")
    dev_ll = out_root / f"{stem}.auto_dev.ll"
    subprocess.run(
        [mlir_translate_bin, "--mlir-to-llvmir", str(dev_mlir), "-o", str(dev_ll)],
        check=True,
    )
    llc_bin = find_llvm_tool("llc")
    dev_ptx = out_root / f"{stem}.auto_dev.{sm_arch}.ptx"
    subprocess.run(
        [llc_bin, "-march=nvptx64", f"-mcpu={sm_arch}", "-mattr=+ptx85", "-O3", str(dev_ll), "-o", str(dev_ptx)],
        check=True,
    )
    # Strip PTX prologue headers (.version/.target/.address_size) so entries merge cleanly
    entry_lines: list[str] = []
    for line in dev_ptx.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s.startswith((".version ", ".target ", ".address_size ")):
            continue
        entry_lines.append(line)
    auto_ptx = "\n".join(entry_lines) + "\n"

    # Strip `gpu.module @aether_auto_gpu_kernels { ... }` and `gpu.container_module` from host MLIR
    h_start = cuda_mlir_text.index(marker)
    h_brace = cuda_mlir_text.index("{", h_start)
    h_depth = 0
    h_end = h_brace
    for i in range(h_brace, len(cuda_mlir_text)):
        ch = cuda_mlir_text[i]
        if ch == "{":
            h_depth += 1
        elif ch == "}":
            h_depth -= 1
            if h_depth == 0:
                h_end = i
                break
    host_mlir = cuda_mlir_text[:h_start] + cuda_mlir_text[h_end + 1 :]
    host_mlir = host_mlir.replace("module attributes {gpu.container_module} {", "module {", 1)
    return host_mlir, auto_ptx


def compile_midend_to_cuda(
    midend_manifest_path: str | Path,
    out_dir: str | Path,
    *,
    sm_arch: str = "sm_89",
    opt_level: str = "O3",
    fuse_horizontal_mlp: bool = False,
    fuse_add_rmsnorm: bool = False,
    fuse_horizontal_qkv: bool = False,
    auto_codegen: bool = True,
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

    # Stage B1: Outlining hot LLM ops + Generic MLIR GPU Auto-Codegen fallback (`libAetherBackendCUDA.a`)
    cuda_mlir_path = out_root / f"{stem}.cuda.mlir"
    opt_cmd = [
        aether_opt_bin,
        str(mid_mlir_path),
        f"--aether-outline-cuda-kernels=fuse-horizontal-mlp={str(fuse_horizontal_mlp).lower()} fuse-add-rmsnorm={str(fuse_add_rmsnorm).lower()} fuse-horizontal-qkv={str(fuse_horizontal_qkv).lower()}",
    ]
    if auto_codegen:
        opt_cmd.append("--aether-gpu-auto-codegen")
    res_cuda = subprocess.run(opt_cmd, capture_output=True, text=True, check=True)
    host_cuda_mlir, auto_ptx = _extract_and_lower_auto_gpu_module(
        res_cuda.stdout, out_root, stem, sm_arch, mlir_opt_bin, mlir_translate_bin
    )
    cuda_mlir_path.write_text(host_cuda_mlir, encoding="utf-8")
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
    if auto_ptx:
        ptx_text = ptx_text + "\n// === AetherGPUAutoCodegen MLIR->NVVM->PTX 8.5 Kernels ===\n" + auto_ptx
        ptx_path.write_text(ptx_text, encoding="utf-8")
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
    thunk_c = _emit_packed_entry_thunk(manifest, out_root / f"{stem}.entry_thunk.c")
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
            str(thunk_c),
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
    m_pkv = re.search(r"aether\.outlined_cuda_paged_kv_calls\s*=\s*(\d+)", res_cuda.stdout)
    m_pa = re.search(r"aether\.outlined_cuda_paged_attn_calls\s*=\s*(\d+)", res_cuda.stdout)
    m_fgu = re.search(r"aether\.outlined_cuda_fused_gate_up_swiglu_calls\s*=\s*(\d+)", res_cuda.stdout)
    m_far = re.search(r"aether\.outlined_cuda_fused_add_rmsnorm_calls\s*=\s*(\d+)", res_cuda.stdout)
    abi["outlined_cuda_paged_kv_calls"] = int(m_pkv.group(1)) if m_pkv else 0
    abi["outlined_cuda_paged_attn_calls"] = int(m_pa.group(1)) if m_pa else 0
    abi["outlined_cuda_fused_gate_up_swiglu_calls"] = int(m_fgu.group(1)) if m_fgu else 0
    abi["outlined_cuda_fused_add_rmsnorm_calls"] = int(m_far.group(1)) if m_far else 0
    m_emb = re.search(r"aether\.outlined_cuda_embed_calls\s*=\s*(\d+)", res_cuda.stdout)
    m_rop = re.search(r"aether\.outlined_cuda_rope_calls\s*=\s*(\d+)", res_cuda.stdout)
    m_f8m = re.search(r"aether\.outlined_cuda_fused_fp8_gate_up_swiglu_calls\s*=\s*(\d+)", res_cuda.stdout)
    m_f8q = re.search(r"aether\.outlined_cuda_fused_fp8_qkv_calls\s*=\s*(\d+)", res_cuda.stdout)
    abi["outlined_cuda_embed_calls"] = int(m_emb.group(1)) if m_emb else 0
    abi["outlined_cuda_rope_calls"] = int(m_rop.group(1)) if m_rop else 0
    m_arg = re.search(r"aether\.outlined_cuda_argmax_calls\s*=\s*(\d+)", res_cuda.stdout)
    abi["outlined_cuda_argmax_calls"] = int(m_arg.group(1)) if m_arg else 0
    m_gmm = re.search(r"aether\.outlined_cuda_grouped_matmul_calls\s*=\s*(\d+)", res_cuda.stdout)
    abi["outlined_cuda_grouped_matmul_calls"] = int(m_gmm.group(1)) if m_gmm else 0
    abi["outlined_cuda_fused_fp8_gate_up_swiglu_calls"] = int(m_f8m.group(1)) if m_f8m else 0
    abi["outlined_cuda_fused_fp8_qkv_calls"] = int(m_f8q.group(1)) if m_f8q else 0
    abi["cuda_full_graph"] = cuda_full_graph
    m_rem = re.search(r"aether\.cuda_remaining_cpu_ops\s*=\s*(\d+)", res_cuda.stdout)
    abi["cuda_remaining_cpu_ops"] = int(m_rem.group(1)) if m_rem else 0
    m_auto = re.search(r"aether\.auto_codegen_gpu_kernels\s*=\s*(\d+)", res_cuda.stdout)
    abi["auto_codegen_gpu_kernels"] = int(m_auto.group(1)) if m_auto else 0
    m_red = re.search(r"aether\.auto_codegen_gpu_reductions\s*=\s*(\d+)", res_cuda.stdout)
    abi["auto_codegen_gpu_reductions"] = int(m_red.group(1)) if m_red else 0
    m_cust = re.search(r"aether\.cuda_custom_calls\s*=\s*(\d+)", res_cuda.stdout)
    cust_syms = sorted(set(re.findall(r'aether\.custom_symbol\s*=\s*"([^"]+)"', res_cuda.stdout)))
    abi["outlined_cuda_custom_calls"] = int(m_cust.group(1)) if m_cust else len(re.findall(r"call @aether_custom_", res_cuda.stdout))
    abi["custom_symbols"] = cust_syms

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
    fuse_horizontal_mlp: bool = False,
    fuse_add_rmsnorm: bool = False,
    fuse_horizontal_qkv: bool = False,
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
        fuse_horizontal_mlp=fuse_horizontal_mlp,
        fuse_add_rmsnorm=fuse_add_rmsnorm,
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
