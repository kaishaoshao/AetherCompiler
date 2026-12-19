#!/usr/bin/env python3
"""AetherCompiler Pluggable RISC-V 64-bit (`rv64gc` & `rv64gcv` RVV 1.0) Backend.

Strictly separated from the Frontend and Midend:
  - Primary Backend API `compile_midend_to_riscv(midend_manifest_path, out_dir, ...)`:
    Consumes ONLY Contract #2 (`<stem>.mid.mlir` + `<stem>.midend_manifest.json`),
    runs RISC-V backend lowering (`--aether-outline-rvv-microkernel` + LLVM RV64 codegen),
    and links freestanding runtime + handwritten RVV 1.0 microkernel into a static ELF.
  - Convenience 2-Stage Facade `compile_aetherbc_to_riscv(bytecode_path, out_dir, ...)`:
    Stage 1 -> `midend.run_midend.compile_aetherbc_to_midend()` (Contract #1 -> Contract #2)
    Stage 2 -> `compile_midend_to_riscv()` (Contract #2 -> RISC-V ELF)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys

RV_DIR = Path(__file__).resolve().parent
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

_find_tool = find_llvm_tool
_find_aether_opt = find_aether_opt

RT_C = RV_DIR / "runtime" / "riscv_freestanding_rt.c"
UKERNEL_C = RV_DIR / "runtime" / "rvv_microkernel.c"

_C_DTYPE = {
    "f32": "float",
    "f64": "double",
    "i64": "int64_t",
    "i32": "int32_t",
    "i8": "int8_t",
    "i1": "uint8_t",
}


def _generate_c_harness(abi: dict) -> str:
    """Generate a freestanding C harness that reads shapes & binary tensors from stdin (fd=0),
    invokes `_mlir_ciface_<fn>(...)`, and writes binary output tensors to stdout (fd=1)."""
    all_args = abi["user_inputs"] + abi["weight_args"] + abi["outputs"]
    num_in_and_w = len(abi["user_inputs"]) + len(abi["weight_args"])

    lines = [
        "#include <stddef.h>",
        "#include <stdint.h>",
        "extern void rv_read_exact(int fd, void *buf, size_t n);",
        "extern void rv_write_exact(int fd, const void *buf, size_t n);",
        "extern void *malloc(size_t size);",
        "extern void aether_rv_begin_model(void);",
        "extern void aether_rv_end_model(void);",
        "",
    ]

    defined = set()
    struct_names = []
    for spec in all_args:
        dt = spec["dtype"]
        rk = len(spec["dims"])
        sname = f"MemRef_{dt}_{rk}D"
        struct_names.append(sname)
        if sname not in defined:
            defined.add(sname)
            ct = _C_DTYPE[dt]
            lines.append(f"typedef struct {{")
            lines.append(f"  {ct} *allocated;")
            lines.append(f"  {ct} *aligned;")
            lines.append(f"  int64_t offset;")
            if rk > 0:
                lines.append(f"  int64_t sizes[{rk}];")
                lines.append(f"  int64_t strides[{rk}];")
            lines.append(f"}} {sname};")
            lines.append("")

    ws_bytes = int(abi.get("workspace_bytes", 0))
    sram_ws_bytes = int(abi.get("sram_workspace_bytes", ws_bytes))
    ddr_ws_bytes = int(abi.get("ddr_workspace_bytes", 0))
    ws_align = int(abi.get("workspace_alignment", 64))
    has_static_ws = (sram_ws_bytes > 0) or (ddr_ws_bytes > 0)
    if has_static_ws:
        if "MemRef_i8_1D" not in defined:
            defined.add("MemRef_i8_1D")
            lines.extend([
                "typedef struct {",
                "  int8_t *allocated;",
                "  int8_t *aligned;",
                "  int64_t offset;",
                "  int64_t sizes[1];",
                "  int64_t strides[1];",
                "} MemRef_i8_1D;",
                "",
            ])
        if sram_ws_bytes > 0:
            lines.append(f"static int8_t g_static_sram_workspace[{sram_ws_bytes}] __attribute__((aligned({ws_align})));")
        if ddr_ws_bytes > 0:
            lines.append(f"static int8_t g_static_ddr_workspace[{ddr_ws_bytes}] __attribute__((aligned({ws_align})));")
        lines.append("")

    sig_list = [f"{sn} *arg{i}" for i, sn in enumerate(struct_names)]
    if sram_ws_bytes > 0:
        sig_list.append("MemRef_i8_1D *ws_sram_arg")
    if ddr_ws_bytes > 0:
        sig_list.append("MemRef_i8_1D *ws_ddr_arg")
    lines.append(f"extern void {abi['c_symbol']}({', '.join(sig_list)});")
    lines.append("")
    lines.append("int aether_rv_main(void) {")

    for i, (spec, sname) in enumerate(zip(all_args, struct_names)):
        dt = spec["dtype"]
        ct = _C_DTYPE[dt]
        rk = len(spec["dims"])
        is_output = i >= num_in_and_w
        lines.append(f"  {sname} mr{i};")
        lines.append(f"  mr{i}.offset = 0;")
        lines.append(f"  int64_t numel{i} = 1;")
        if rk > 0:
            lines.append(f"  rv_read_exact(0, mr{i}.sizes, {rk} * sizeof(int64_t));")
            lines.append(f"  for (int d = {rk - 1}; d >= 0; --d) {{")
            lines.append(f"    mr{i}.strides[d] = numel{i};")
            lines.append(f"    numel{i} *= mr{i}.sizes[d];")
            lines.append(f"  }}")
        lines.append(f"  {ct} *buf{i} = ({ct} *)malloc((size_t)numel{i} * sizeof({ct}));")
        lines.append(f"  mr{i}.allocated = buf{i}; mr{i}.aligned = buf{i};")
        if not is_output:
            lines.append(f"  rv_read_exact(0, buf{i}, (size_t)numel{i} * sizeof({ct}));")
        else:
            lines.append(f"  for (int64_t k = 0; k < numel{i}; ++k) buf{i}[k] = 0;")

    call_list = [f"&mr{i}" for i in range(len(all_args))]
    if sram_ws_bytes > 0:
        lines.extend([
            "  MemRef_i8_1D mr_ws_sram;",
            "  mr_ws_sram.allocated = g_static_sram_workspace;",
            "  mr_ws_sram.aligned = g_static_sram_workspace;",
            "  mr_ws_sram.offset = 0;",
            f"  mr_ws_sram.sizes[0] = {sram_ws_bytes};",
            "  mr_ws_sram.strides[0] = 1;",
        ])
        call_list.append("&mr_ws_sram")
    if ddr_ws_bytes > 0:
        lines.extend([
            "  MemRef_i8_1D mr_ws_ddr;",
            "  mr_ws_ddr.allocated = g_static_ddr_workspace;",
            "  mr_ws_ddr.aligned = g_static_ddr_workspace;",
            "  mr_ws_ddr.offset = 0;",
            f"  mr_ws_ddr.sizes[0] = {ddr_ws_bytes};",
            "  mr_ws_ddr.strides[0] = 1;",
        ])
        call_list.append("&mr_ws_ddr")

    lines.append("  aether_rv_begin_model();")
    lines.append(f"  {abi['c_symbol']}({', '.join(call_list)});")
    lines.append("  aether_rv_end_model();")

    for i in range(num_in_and_w, len(all_args)):
        ct = _C_DTYPE[all_args[i]["dtype"]]
        lines.append(f"  rv_write_exact(1, buf{i}, (size_t)numel{i} * sizeof({ct}));")
    for i in range(len(abi["user_inputs"])):
        if abi["user_inputs"][i].get("is_buffer", False):
            ct = _C_DTYPE[abi["user_inputs"][i]["dtype"]]
            lines.append(f"  rv_write_exact(1, buf{i}, (size_t)numel{i} * sizeof({ct}));")

    lines.append("  return 0;")
    lines.append("}")
    return "\n".join(lines) + "\n"


def compile_midend_to_riscv(
    midend_manifest_path: str | Path,
    out_dir: str | Path,
    *,
    arch: str = "rv64gc",
    vlen_bits: int = 256,
    opt_level: str = "O3",
    outline_ukernel: bool = False,
    aether_opt: str | None = None,
) -> dict:
    """Pure RISC-V Backend: consume Contract #2 (`.mid.mlir` + `.midend_manifest.json`) -> static ELF."""
    if arch not in ("rv64gc", "rv64gcv"):
        raise ValueError(f"Unsupported RISC-V arch '{arch}', expected 'rv64gc' or 'rv64gcv'")

    manifest = validate_midend_contract(midend_manifest_path)
    mid_mlir_path = Path(manifest["mid_mlir_path"]).resolve()
    out_root = Path(out_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    stem = Path(manifest["bytecode_source"]).stem

    aether_opt_bin = find_aether_opt(aether_opt)
    mlir_opt_bin = find_llvm_tool("mlir-opt")
    mlir_translate_bin = find_llvm_tool("mlir-translate")
    clang_bin = find_llvm_tool("clang-19")
    objdump_bin = find_llvm_tool("llvm-objdump-19")

    # Assemble flat runtime ABI dict preserving full backward compatibility with all telemetry fields
    abi = dict(manifest["abi"])
    abi.update(manifest["memory_plan"])
    abi.update({k: v for k, v in manifest["dma_staging"].items() if k != "enabled"})
    abi.update(manifest["schedule"])
    abi.update(manifest["ir_stats"])
    abi.update({k: v for k, v in manifest.get("flash_attention", {}).items() if k != "enabled"})
    abi["target_profile"] = manifest.get("target_profile")
    abi["midend_manifest_path"] = str(Path(midend_manifest_path).resolve())
    abi["mid_mlir_path"] = str(mid_mlir_path)
    abi["outlined_ukernel_calls"] = 0
    abi["outlined_fp8_ukernel_calls"] = 0

    # Backend Stage B1: Optional RISC-V UKernel Outlining (`libAetherBackendRISCV.a`)
    lowering_input = mid_mlir_path
    if outline_ukernel:
        res_uk = subprocess.run(
            [aether_opt_bin, str(mid_mlir_path), "--aether-outline-rvv-microkernel"],
            capture_output=True,
            text=True,
            check=True,
        )
        uk_mlir_path = out_root / f"{stem}.{arch}.uk.mlir"
        uk_mlir_path.write_text(res_uk.stdout, encoding="utf-8")
        um = re.search(r"aether\.outlined_ukernel_calls\s*=\s*(\d+)", res_uk.stdout)
        abi["outlined_ukernel_calls"] = int(um.group(1)) if um else 0
        fm = re.search(r"aether\.outlined_fp8_ukernel_calls\s*=\s*(\d+)", res_uk.stdout)
        abi["outlined_fp8_ukernel_calls"] = int(fm.group(1)) if fm else 0
        lowering_input = uk_mlir_path

    # Backend Stage B2: MemRef/Linalg/SCF -> LLVM Dialect + C ABI
    llvm_mlir_path = out_root / f"{stem}.{arch}.llvm.mlir"
    subprocess.run(
        [
            mlir_opt_bin,
            str(lowering_input),
            "--convert-linalg-to-loops",
            "--expand-strided-metadata",
            "--lower-affine",
            "--convert-scf-to-cf",
            "--arith-expand",
            "--convert-math-to-llvm",
            "--convert-arith-to-llvm",
            "--finalize-memref-to-llvm",
            "--llvm-request-c-wrappers",
            "--convert-math-to-libm",
            "--convert-func-to-llvm",
            "--reconcile-unrealized-casts",
            "-o",
            str(llvm_mlir_path),
        ],
        check=True,
    )

    # Backend Stage B3: MLIR LLVM Dialect -> LLVM IR (.ll)
    ll_path = out_root / f"{stem}.{arch}.ll"
    subprocess.run(
        [mlir_translate_bin, "--mlir-to-llvmir", str(llvm_mlir_path), "-o", str(ll_path)],
        check=True,
    )

    # Backend Stage B4: LLVM IR -> RISC-V Assembly, Object & Freestanding Static ELF
    harness_c = out_root / f"{stem}_{arch}_harness.c"
    harness_c.write_text(_generate_c_harness(abi), encoding="utf-8")

    asm_path = out_root / f"{stem}.{arch}.s"
    obj_path = out_root / f"{stem}.{arch}.o"
    elf_path = out_root / f"{stem}.{arch}.elf"

    rv_flags = [
        "--target=riscv64-unknown-linux-gnu",
        f"-march={arch}",
        "-mabi=lp64d",
        f"-{opt_level}",
        "-Wno-override-module",
    ]
    if arch == "rv64gcv":
        rv_flags.extend(["-mllvm", f"-riscv-v-vector-bits-min={vlen_bits}"])

    subprocess.run([clang_bin, *rv_flags, "-S", str(ll_path), "-o", str(asm_path)], check=True)
    subprocess.run([clang_bin, *rv_flags, "-c", str(ll_path), "-o", str(obj_path)], check=True)
    subprocess.run(
        [
            clang_bin,
            *rv_flags,
            "-ffreestanding",
            "-nostdlib",
            "-static",
            "-fuse-ld=lld-19",
            str(obj_path),
            str(harness_c),
            str(RT_C),
            *([str(UKERNEL_C)] if outline_ukernel else []),
            "-o",
            str(elf_path),
        ],
        check=True,
    )

    # Disassembly audit
    dis = subprocess.check_output(
        [
            objdump_bin,
            "-d",
            "--mattr=+v" if arch == "rv64gcv" else "--mattr=+m,+a,+f,+d,+c",
            str(elf_path if outline_ukernel else obj_path),
        ],
        text=True,
    )
    rvv_ops = [
        l.strip()
        for l in dis.splitlines()
        if re.search(r"\b(vsetvli|vle32|vse32|vfmacc|vfadd|vfmul|vfred|vmv)\b", l)
    ]
    fp_ops = [
        l.strip()
        for l in dis.splitlines()
        if re.search(r"\b(fmadd\.s|fadd\.s|fmul\.s|fdiv\.s|fsqrt\.s|flw|fsw)\b", l)
    ]

    abi["target_arch"] = arch
    abi["vlen_bits"] = vlen_bits if arch == "rv64gcv" else 0
    abi["bytecode_source"] = manifest["bytecode_source"]
    abi["asm_path"] = str(asm_path)
    abi["elf_path"] = str(elf_path)
    abi["elf_bytes"] = elf_path.stat().st_size
    abi["rvv_vector_insn_count"] = len(rvv_ops)
    abi["rvv_sample_insns"] = rvv_ops[:6]
    abi["scalar_fp_insn_count"] = len(fp_ops)

    abi_path = out_root / f"{stem}.{arch}.runtime_abi.json"
    abi_path.write_text(json.dumps(abi, indent=2), encoding="utf-8")
    abi["runtime_abi_path"] = str(abi_path)
    return abi


def compile_aetherbc_to_riscv(
    bytecode_path: str | Path,
    out_dir: str | Path,
    *,
    arch: str = "rv64gc",
    vlen_bits: int = 256,
    opt_level: str = "O3",
    fuse: bool = False,
    fuse_dequant_matmul: bool = False,
    flash_attention: bool = False,
    flash_br: int = 32,
    flash_bc: int = 32,
    schedule_min_peak: bool = False,
    tile_sizes: tuple[int, int, int] | None = None,
    enable_microkernel: bool = False,
    dealloc_buffers: bool = False,
    target_profile: str | None = None,
    target_json: str | Path | None = None,
    static_plan: bool = False,
    enable_tier_spill: bool = False,
    sym_upper_bounds: str | None = None,
    dma_staging: bool = False,
    dma_materialize_copies: bool = False,
    outline_ukernel: bool = False,
    aether_opt: str | None = None,
) -> dict:
    """2-Stage Facade: Stage 1 Midend (Contract #2) -> Stage 2 RISC-V Backend."""
    manifest = compile_aetherbc_to_midend(
        bytecode_path,
        out_dir,
        fuse=fuse,
        fuse_dequant_matmul=fuse_dequant_matmul,
        flash_attention=flash_attention,
        flash_br=flash_br,
        flash_bc=flash_bc,
        schedule_min_peak=schedule_min_peak,
        tile_sizes=tile_sizes,
        enable_microkernel=enable_microkernel,
        dealloc_buffers=dealloc_buffers,
        target_profile=target_profile,
        target_json=target_json,
        static_plan=static_plan,
        enable_tier_spill=enable_tier_spill,
        sym_upper_bounds=sym_upper_bounds,
        dma_staging=dma_staging,
        dma_materialize_copies=dma_materialize_copies,
        aether_opt=aether_opt,
    )
    return compile_midend_to_riscv(
        manifest["midend_manifest_path"],
        out_dir,
        arch=arch,
        vlen_bits=vlen_bits,
        opt_level=opt_level,
        outline_ukernel=outline_ukernel,
        aether_opt=aether_opt,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="AetherCompiler RISC-V Backend: Contract #2 (.midend_manifest.json) or Contract #1 (.aetherbc) -> static ELF"
    )
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--midend-manifest", help="Contract #2 `.midend_manifest.json` (pure backend mode)")
    src.add_argument("--bytecode", help="Contract #1 `.aetherbc` (runs Midend + RISC-V Backend)")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--arch", default="rv64gc", choices=["rv64gc", "rv64gcv"])
    parser.add_argument("--vlen", type=int, default=256)
    parser.add_argument("--opt-level", default="O3", choices=["O0", "O1", "O2", "O3"])
    parser.add_argument("--outline-ukernel", action="store_true", help="Outline FP32 matmuls into handwritten RVV 1.0 UKernel")
    # Optional Midend flags (only used with --bytecode)
    parser.add_argument("--fuse", action="store_true")
    parser.add_argument("--dealloc", action="store_true")
    parser.add_argument("--schedule-min-peak", action="store_true")
    parser.add_argument("--target", default="")
    parser.add_argument("--target-json", default="")
    parser.add_argument("--static-plan", action="store_true")
    parser.add_argument("--fuse-dequant-matmul", action="store_true")
    parser.add_argument("--flash-attention", action="store_true")
    parser.add_argument("--microkernel", action="store_true")
    parser.add_argument("--enable-tier-spill", action="store_true")
    parser.add_argument("--sym-upper-bounds", default="")
    parser.add_argument("--dma-staging", action="store_true")
    parser.add_argument("--tile-sizes", default="")
    args = parser.parse_args()

    if args.midend_manifest:
        abi = compile_midend_to_riscv(
            args.midend_manifest,
            args.out_dir,
            arch=args.arch,
            vlen_bits=args.vlen,
            opt_level=args.opt_level,
            outline_ukernel=args.outline_ukernel,
        )
    else:
        ts = tuple(int(x) for x in args.tile_sizes.split(",")) if args.tile_sizes.strip() else None
        abi = compile_aetherbc_to_riscv(
            args.bytecode,
            args.out_dir,
            arch=args.arch,
            vlen_bits=args.vlen,
            opt_level=args.opt_level,
            fuse=args.fuse,
            fuse_dequant_matmul=args.fuse_dequant_matmul,
            flash_attention=args.flash_attention,
            schedule_min_peak=args.schedule_min_peak,
            tile_sizes=ts,
            enable_microkernel=args.microkernel,
            dealloc_buffers=args.dealloc,
            target_profile=args.target or None,
            target_json=args.target_json or None,
            static_plan=args.static_plan,
            enable_tier_spill=args.enable_tier_spill,
            sym_upper_bounds=args.sym_upper_bounds or None,
            dma_staging=args.dma_staging,
            outline_ukernel=args.outline_ukernel,
        )
    print(json.dumps(abi, indent=2))


if __name__ == "__main__":
    main()
