#!/usr/bin/env python3
"""Standalone RISC-V 64-bit (`rv64gc` & `rv64gcv` RVV 1.0) Midend Compiler Driver.

ZERO dependency on Python `aether` SDK or PyTorch!
Consumes ONLY a frozen `.aetherbc` (ABI v1.0) contract and compiles it all the way to:
  1. `<name>.linalg.mlir`       : Standard MLIR `func + tensor + linalg + scf`
  2. `<name>.llvm.mlir`         : Bufferized LLVM Dialect with `_mlir_ciface_*`
  3. `<name>.ll`                : Standard LLVM IR
  4. `<name>.<arch>.s`          : Human-readable RISC-V 64-bit Assembly (w/ RVV 1.0 vector insns when arch=rv64gcv)
  5. `<name>.<arch>.elf`        : Static self-contained RISC-V 64-bit Linux ELF executable (runnable on `qemu-riscv64`!)
  6. `<name>.runtime_abi.json`  : Machine-readable ABI + ELF disassembly vector-instruction telemetry
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess

RV_DIR = Path(__file__).resolve().parent
RT_C = RV_DIR / "runtime" / "riscv_freestanding_rt.c"

_C_DTYPE = {
    "f32": "float",
    "f64": "double",
    "i64": "int64_t",
    "i32": "int32_t",
    "i8": "int8_t",
    "i1": "uint8_t",
}


def _find_tool(name: str, fallback_dir: str = "/usr/lib/llvm-19/bin") -> str:
    cand = Path(fallback_dir) / name
    if cand.is_file():
        return str(cand)
    found = shutil.which(name)
    if found:
        return found
    raise FileNotFoundError(f"Required LLVM-19 tool '{name}' not found")


def _find_aether_opt(explicit: str | None = None) -> str:
    if explicit:
        return explicit
    repo_opt = RV_DIR.parent / "build" / "compiler" / "tools" / "aether-opt" / "aether-opt"
    if repo_opt.is_file():
        return str(repo_opt)
    found = shutil.which("aether-opt")
    if found:
        return found
    raise FileNotFoundError("aether-opt not found")


def _parse_func_abi(linalg_mlir: str) -> dict:
    m = re.search(
        r"func\.func\s+@([A-Za-z0-9_]+)\((.*?)\)\s*->\s*(.*?)\s*attributes\s*\{(.*?)\}\s*\{",
        linalg_mlir,
        re.S,
    )
    if not m:
        raise ValueError("Could not locate lowered func.func in linalg MLIR")
    fn_name, args_str, ret_str, attrs_str = m.group(1), m.group(2), m.group(3).strip(), m.group(4)

    def _parse_ty(s: str) -> dict:
        tm = re.search(r"(tensor|memref)<([^>]+)>", s)
        kind, body = tm.group(1), tm.group(2)
        parts = body.split("x")
        return {
            "dims": [-1 if d == "?" else int(d) for d in parts[:-1]],
            "dtype": parts[-1],
            "is_buffer": kind == "memref",
        }

    arg_types = [_parse_ty(a) for a in re.findall(r"(?:tensor|memref)<[^>]+>", args_str)]
    ret_types = [_parse_ty(r) for r in re.findall(r"(?:tensor|memref)<[^>]+>", ret_str)]

    weight_args: list[str] = []
    wm = re.search(r"aether\.weight_args\s*=\s*\[(.*?)\]", attrs_str, re.S)
    if wm:
        weight_args = re.findall(r'"([^"]+)"', wm.group(1))
    nm = re.search(r"aether\.num_user_inputs\s*=\s*(\d+)", attrs_str)
    num_user = int(nm.group(1)) if nm else (len(arg_types) - len(weight_args))

    return {
        "func_name": fn_name,
        "c_symbol": f"_mlir_ciface_{fn_name}",
        "num_user_inputs": num_user,
        "user_inputs": arg_types[:num_user],
        "weight_args": [
            {"name": wname, **wty} for wname, wty in zip(weight_args, arg_types[num_user:])
        ],
        "outputs": ret_types,
    }


def _generate_c_harness(abi: dict) -> str:
    """Generate a tiny freestanding C harness that reads shapes & binary tensors from stdin (fd=0),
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

    # Define unique StridedMemRef structs per (dtype, rank)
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

    sram_ws_bytes = int(abi.get("sram_workspace_bytes", abi.get("workspace_bytes", 0)))
    ddr_ws_bytes = int(abi.get("ddr_workspace_bytes", 0))
    ws_align = int(abi.get("workspace_alignment", 64))
    if sram_ws_bytes > 0 or ddr_ws_bytes > 0:
        if "MemRef_i8_1D" not in defined:
            defined.add("MemRef_i8_1D")
            lines.append("typedef struct {")
            lines.append("  int8_t *allocated;")
            lines.append("  int8_t *aligned;")
            lines.append("  int64_t offset;")
            lines.append("  int64_t sizes[1];")
            lines.append("  int64_t strides[1];")
            lines.append("} MemRef_i8_1D;")
            lines.append("")
        if sram_ws_bytes > 0:
            lines.append(f"static int8_t g_static_sram_workspace[{sram_ws_bytes}] __attribute__((aligned({ws_align})));")
        if ddr_ws_bytes > 0:
            lines.append(f"static int8_t g_static_ddr_workspace[{ddr_ws_bytes}] __attribute__((aligned({ws_align})));")
        lines.append("")

    # Declare _mlir_ciface_<fn>
    sig_list = [f"{sn} *arg{i}" for i, sn in enumerate(struct_names)]
    if sram_ws_bytes > 0:
        sig_list.append("MemRef_i8_1D *ws_sram_arg")
    if ddr_ws_bytes > 0:
        sig_list.append("MemRef_i8_1D *ws_ddr_arg")
    sig_params = ", ".join(sig_list)
    lines.append(f"extern void {abi['c_symbol']}({sig_params});")
    lines.append("")
    lines.append("int aether_rv_main(void) {")

    # Helper macro to read shape + allocate + (if input/weight) read raw payload from stdin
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
        lines.append("  MemRef_i8_1D mr_ws_sram;")
        lines.append("  mr_ws_sram.allocated = g_static_sram_workspace;")
        lines.append("  mr_ws_sram.aligned = g_static_sram_workspace;")
        lines.append("  mr_ws_sram.offset = 0;")
        lines.append(f"  mr_ws_sram.sizes[0] = {sram_ws_bytes};")
        lines.append("  mr_ws_sram.strides[0] = 1;")
        call_list.append("&mr_ws_sram")
    if ddr_ws_bytes > 0:
        lines.append("  MemRef_i8_1D mr_ws_ddr;")
        lines.append("  mr_ws_ddr.allocated = g_static_ddr_workspace;")
        lines.append("  mr_ws_ddr.aligned = g_static_ddr_workspace;")
        lines.append("  mr_ws_ddr.offset = 0;")
        lines.append(f"  mr_ws_ddr.sizes[0] = {ddr_ws_bytes};")
        lines.append("  mr_ws_ddr.strides[0] = 1;")
        call_list.append("&mr_ws_ddr")
    call_args = ", ".join(call_list)
    lines.append("  aether_rv_begin_model();")
    lines.append(f"  {abi['c_symbol']}({call_args});")
    lines.append("  aether_rv_end_model();")

    for i in range(num_in_and_w, len(all_args)):
        ct = _C_DTYPE[all_args[i]["dtype"]]
        lines.append(f"  rv_write_exact(1, buf{i}, (size_t)numel{i} * sizeof({ct}));")
    # Write back any mutated in-place `!aether.buffer` (memref) arguments!
    for i in range(len(abi["user_inputs"])):
        if abi["user_inputs"][i].get("is_buffer", False):
            ct = _C_DTYPE[abi["user_inputs"][i]["dtype"]]
            lines.append(f"  rv_write_exact(1, buf{i}, (size_t)numel{i} * sizeof({ct}));")

    lines.append("  return 0;")
    lines.append("}")
    return "\n".join(lines) + "\n"


def compile_aetherbc_to_riscv(
    bytecode_path: str | Path,
    out_dir: str | Path,
    *,
    arch: str = "rv64gc",
    vlen_bits: int = 256,
    opt_level: str = "O3",
    fuse: bool = False,
    fuse_dequant_matmul: bool = False,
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
    """Compile frozen `.aetherbc` into a static RISC-V 64-bit ELF (`rv64gc` or `rv64gcv`)."""
    if arch not in ("rv64gc", "rv64gcv"):
        raise ValueError(f"Unsupported RISC-V arch '{arch}', expected 'rv64gc' or 'rv64gcv'")

    bc_path = Path(bytecode_path).resolve()
    out_root = Path(out_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    stem = bc_path.stem

    aether_opt_bin = _find_aether_opt(aether_opt)
    mlir_opt_bin = _find_tool("mlir-opt")
    mlir_translate_bin = _find_tool("mlir-translate")
    clang_bin = _find_tool("clang-19")
    objdump_bin = _find_tool("llvm-objdump-19")

    # Stage 1: .aetherbc -> Standard MLIR Linalg (+ optional Elementwise Fusion & L1/SRAM Tiling)
    linalg_path = out_root / f"{stem}.linalg.mlir"
    a2l_pass = "--aether-to-linalg=fuse-dequant-matmul=true" if fuse_dequant_matmul else "--aether-to-linalg"
    stage1_cmd = [aether_opt_bin, str(bc_path), a2l_pass]
    if fuse:
        stage1_cmd.extend(["--aether-linalg-fuse", "--canonicalize", "--cse"])
    if schedule_min_peak:
        stage1_cmd.append("--aether-schedule-min-peak")
    if tile_sizes is not None or target_profile or target_json or enable_microkernel:
        tile_opts = []
        if target_json:
            tile_opts.append(f"target-json={Path(target_json).resolve()}")
        elif target_profile:
            tile_opts.append(f"target={target_profile}")
        if tile_sizes is not None:
            ts_str = ",".join(str(int(x)) for x in tile_sizes)
            tile_opts.append(f"tile-sizes={ts_str}")
        if enable_microkernel:
            tile_opts.append("enable-microkernel=true")
        stage1_cmd.append(f"--aether-linalg-tile={' '.join(tile_opts)}")
    res1 = subprocess.run(
        stage1_cmd,
        capture_output=True,
        text=True,
        check=True,
    )
    linalg_path.write_text(res1.stdout, encoding="utf-8")
    abi = _parse_func_abi(res1.stdout)

    # Stage 2: MLIR-19 Bufferization + Out-Params (+ optional Static Memory Plan / Dealloc) + Loops + LLVM Dialect + C ABI
    llvm_mlir_path = out_root / f"{stem}.llvm.mlir"
    ws_meta: dict = {
        "static_plan": bool(static_plan),
        "target_profile": target_profile,
        "workspace_bytes": 0,
        "workspace_unplanned_bytes": 0,
        "workspace_alignment": 64,
        "workspace_num_buffers": 0,
        "workspace_fits_sram": None,
        "remaining_dynamic_allocs": None,
        "outlined_ukernel_calls": 0,
    }
    if static_plan:
        buf_mlir_path = out_root / f"{stem}.bufferized.mlir"
        planned_mlir_path = out_root / f"{stem}.planned.mlir"
        subprocess.run(
            [
                mlir_opt_bin,
                str(linalg_path),
                "--one-shot-bufferize=bufferize-function-boundaries function-boundary-type-conversion=identity-layout-map allow-return-allocs-from-loops=true",
                "--buffer-results-to-out-params=hoist-static-allocs=false",
                "-o",
                str(buf_mlir_path),
            ],
            check=True,
        )
        plan_opts = []
        if target_json:
            plan_opts.append(f"target-json={Path(target_json).resolve()}")
        elif target_profile:
            plan_opts.append(f"target={target_profile}")
        else:
            plan_opts.append("alignment=64")
        if enable_tier_spill:
            plan_opts.append("enable-tier-spill=true")
        if sym_upper_bounds:
            plan_opts.append(f"sym-upper-bounds={sym_upper_bounds}")
        plan_cmd = [aether_opt_bin, str(buf_mlir_path), f"--aether-static-memory-plan={' '.join(plan_opts)}"]
        if dma_staging:
            dma_opts = []
            if target_json:
                dma_opts.append(f"target-json={Path(target_json).resolve()}")
            elif target_profile:
                dma_opts.append(f"target={target_profile}")
            dma_opts.append(f"materialize-copies={'true' if dma_materialize_copies else 'false'}")
            plan_cmd.append(f"--aether-dma-staging={' '.join(dma_opts)}")
        if outline_ukernel:
            plan_cmd.append("--aether-outline-rvv-microkernel")
        res_plan = subprocess.run(
            plan_cmd,
            capture_output=True,
            text=True,
            check=True,
        )
        planned_mlir_path.write_text(res_plan.stdout, encoding="utf-8")

        def _extract_i64(attr: str, default: int = 0) -> int:
            m = re.search(rf"aether\.{attr}\s*=\s*(\d+)", res_plan.stdout)
            return int(m.group(1)) if m else default

        ws_meta["workspace_bytes"] = _extract_i64("workspace_bytes", 0)
        ws_meta["sram_workspace_bytes"] = _extract_i64("sram_workspace_bytes", ws_meta["workspace_bytes"])
        ws_meta["ddr_workspace_bytes"] = _extract_i64("ddr_workspace_bytes", 0)
        ws_meta["spilled_buffer_count"] = _extract_i64("spilled_buffer_count", 0)
        ws_meta["workspace_unplanned_bytes"] = _extract_i64("workspace_unplanned_bytes", 0)
        ws_meta["workspace_alignment"] = _extract_i64("workspace_alignment", 64)
        ws_meta["workspace_num_buffers"] = _extract_i64("workspace_num_buffers", 0)
        ws_meta["workspace_symbolic_buffers"] = _extract_i64("workspace_symbolic_buffers", 0)
        ws_meta["dma_staged_ops"] = _extract_i64("dma_staged_ops", 0)
        ws_meta["dma_total_bytes"] = _extract_i64("dma_total_bytes", 0)
        ws_meta["dma_compute_flops"] = _extract_i64("dma_compute_flops", 0)
        ws_meta["dma_pingpong_hiding_pct"] = _extract_i64("dma_pingpong_hiding_pct", 0)
        mb = re.search(r'aether\.dma_bottleneck\s*=\s*"([^"]+)"', res_plan.stdout)
        ws_meta["dma_bottleneck"] = mb.group(1) if mb else None
        mf = re.search(r"aether\.workspace_fits_sram\s*=\s*(true|false)", res_plan.stdout)
        ws_meta["workspace_fits_sram"] = (mf.group(1) == "true") if mf else None
        ws_meta["remaining_dynamic_allocs"] = len(re.findall(r"\bmemref\.alloc\b", res_plan.stdout))
        ws_meta["outlined_ukernel_calls"] = _extract_i64("outlined_ukernel_calls", 0)
        abi.update(ws_meta)

        mlir_stage2b = [
            mlir_opt_bin,
            str(planned_mlir_path),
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
        ]
        subprocess.run(mlir_stage2b, check=True)
    else:
        abi.update(ws_meta)
        mlir_stage2 = [
            mlir_opt_bin,
            str(linalg_path),
            "--one-shot-bufferize=bufferize-function-boundaries function-boundary-type-conversion=identity-layout-map allow-return-allocs-from-loops=true",
            "--buffer-results-to-out-params=hoist-static-allocs=false",
        ]
        if dealloc_buffers:
            mlir_stage2.extend([
                "--buffer-deallocation-pipeline",
                "--convert-bufferization-to-memref",
            ])
        if outline_ukernel:
            buf_only_path = out_root / f"{stem}.buf_uk.mlir"
            subprocess.run(mlir_stage2 + ["-o", str(buf_only_path)], check=True)
            res_uk = subprocess.run(
                [aether_opt_bin, str(buf_only_path), "--aether-outline-rvv-microkernel"],
                check=True, capture_output=True, text=True,
            )
            uk_mlir_path = out_root / f"{stem}.uk.mlir"
            uk_mlir_path.write_text(res_uk.stdout, encoding="utf-8")
            um = re.search(r"aether\.outlined_ukernel_calls\s*=\s*(\d+)", res_uk.stdout)
            if um:
                abi["outlined_ukernel_calls"] = int(um.group(1))
            mlir_stage2 = [mlir_opt_bin, str(uk_mlir_path)]
        mlir_stage2.extend([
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
        ])
        subprocess.run(mlir_stage2, check=True)

    # Stage 3: MLIR LLVM Dialect -> LLVM IR (.ll)
    ll_path = out_root / f"{stem}.ll"
    subprocess.run(
        [mlir_translate_bin, "--mlir-to-llvmir", str(llvm_mlir_path), "-o", str(ll_path)],
        check=True,
    )

    # Stage 4: LLVM IR -> RISC-V Assembly (.s) & Object (.o) + Static ELF linked with freestanding runtime!
    harness_c = out_root / f"{stem}_harness.c"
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

    # Emit RISC-V assembly for inspection / RVV telemetry
    subprocess.run([clang_bin, *rv_flags, "-S", str(ll_path), "-o", str(asm_path)], check=True)
    # Compile model LLVM IR to RISC-V object
    subprocess.run([clang_bin, *rv_flags, "-c", str(ll_path), "-o", str(obj_path)], check=True)
    # Link static RISC-V 64-bit Linux ELF (zero glibc / zero cross-gcc!)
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
            *([str(RV_DIR / "runtime" / "rvv_microkernel.c")] if outline_ukernel else []),
            "-o",
            str(elf_path),
        ],
        check=True,
    )

    # Inspect disassembly for RVV 1.0 vector instruction telemetry
    dis = subprocess.check_output(
        [objdump_bin, "-d", "--mattr=+v" if arch == "rv64gcv" else "--mattr=+m,+a,+f,+d,+c", str(elf_path if outline_ukernel else obj_path)],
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
    abi["fused"] = bool(fuse)
    abi["schedule_min_peak"] = bool(schedule_min_peak)
    m_sb = re.search(r"aether\.schedule_peak_before_bytes\s*=\s*(\d+)", res1.stdout)
    m_sa = re.search(r"aether\.schedule_peak_after_bytes\s*=\s*(\d+)", res1.stdout)
    m_sr = re.search(r"aether\.schedule_reordered_ops\s*=\s*(\d+)", res1.stdout)
    abi["schedule_peak_before_bytes"] = int(m_sb.group(1)) if m_sb else 0
    abi["schedule_peak_after_bytes"] = int(m_sa.group(1)) if m_sa else 0
    abi["schedule_reordered_ops"] = int(m_sr.group(1)) if m_sr else 0
    abi["dealloc_buffers"] = bool(dealloc_buffers)
    abi["tile_sizes"] = list(tile_sizes) if tile_sizes is not None else None
    abi["linalg_generic_count"] = res1.stdout.count("linalg.generic")
    abi["scf_for_loop_count"] = res1.stdout.count("scf.for")
    abi["buffer_arg_indices"] = [i for i, a in enumerate(abi["user_inputs"]) if a.get("is_buffer", False)]
    abi["vlen_bits"] = vlen_bits if arch == "rv64gcv" else 0
    abi["bytecode_source"] = str(bc_path)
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Compile frozen `.aetherbc` to RISC-V 64-bit (RV64GC / RV64GCV) static ELF")
    parser.add_argument("--bytecode", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--arch", default="rv64gc", choices=["rv64gc", "rv64gcv"])
    parser.add_argument("--vlen", type=int, default=256)
    parser.add_argument("--opt-level", default="O3", choices=["O0", "O1", "O2", "O3"])
    parser.add_argument("--fuse", action="store_true", help="Enable --aether-linalg-fuse elementwise fusion")
    parser.add_argument("--dealloc", action="store_true", help="Enable MLIR buffer-deallocation-pipeline for heap reuse")
    parser.add_argument("--schedule-min-peak", action="store_true", help="Enable --aether-schedule-min-peak Sethi-Ullman DAG scheduler")
    parser.add_argument("--target", default="", help="Hardware-agnostic TargetProfile preset (rv64gc | rv64gcv-v256 | generic-npu-sram256k | generic-npu-sram2m)")
    parser.add_argument("--target-json", default="", help="External JSON TargetProfile file path")
    parser.add_argument("--static-plan", action="store_true", help="Enable --aether-static-memory-plan (zero model malloc/free via .bss workspace)")
    parser.add_argument("--fuse-dequant-matmul", action="store_true", help="Enable zero-materialization quant.dequantize+matmul fusion")
    parser.add_argument("--microkernel", action="store_true", help="Enable Level-2 register microkernel tiling (Mr, Nr, Kr=1)")
    parser.add_argument("--enable-tier-spill", action="store_true", help="Split overflowing buffers into %sram_workspace + %ddr_workspace")
    parser.add_argument("--sym-upper-bounds", default="", help="Optional symbolic upper bounds e.g. seq_len=64,batch=4")
    parser.add_argument("--dma-staging", action="store_true", help="Enable --aether-dma-staging Ping-Pong analysis")
    parser.add_argument("--tile-sizes", default="", help="Optional M,N,K tile sizes override for --aether-linalg-tile, e.g. 16,16,16")
    args = parser.parse_args()
    ts = tuple(int(x) for x in args.tile_sizes.split(",")) if args.tile_sizes.strip() else None
    abi = compile_aetherbc_to_riscv(args.bytecode, args.out_dir, arch=args.arch, vlen_bits=args.vlen, opt_level=args.opt_level, fuse=args.fuse, fuse_dequant_matmul=args.fuse_dequant_matmul, schedule_min_peak=args.schedule_min_peak, tile_sizes=ts, enable_microkernel=args.microkernel, dealloc_buffers=args.dealloc, target_profile=args.target or None, target_json=args.target_json or None, static_plan=args.static_plan, enable_tier_spill=args.enable_tier_spill, sym_upper_bounds=args.sym_upper_bounds or None, dma_staging=args.dma_staging)
    print(json.dumps(abi, indent=2))


if __name__ == "__main__":
    main()
