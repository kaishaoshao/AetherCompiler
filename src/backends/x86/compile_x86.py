#!/usr/bin/env python3
"""AetherCompiler Pluggable x86_64 LLVM CPU Backend (`.mid.mlir` -> native `.so`).

Strictly separated from the Frontend and Midend:
  - Primary Backend API `compile_midend_to_so(midend_manifest_path, out_dir, ...)`:
    Consumes ONLY Contract #2 (`<stem>.mid.mlir` + `<stem>.midend_manifest.json`)
    and compiles it to a native x86_64 shared library (`lib<stem>.so`).
  - Convenience 2-Stage Facade `compile_aetherbc_to_so(bytecode_path, out_dir, ...)`:
    Stage 1 -> `midend.run_midend.compile_aetherbc_to_midend()` (Contract #1 -> Contract #2)
    Stage 2 -> `compile_midend_to_so()` (Contract #2 -> native `.so`)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

X86_DIR = Path(__file__).resolve().parent
REPO_ROOT = Path(__file__).resolve().parents[3]
for _p in (str(REPO_ROOT / "src"), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from midend.run_midend import (  # noqa: E402
    compile_aetherbc_to_midend,
    find_llvm_tool,
    validate_midend_contract,
)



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


def compile_midend_to_so(
    midend_manifest_path: str | Path,
    out_dir: str | Path,
    *,
    opt_level: str = "O2",
) -> dict:
    """Pure x86_64 CPU Backend: consume Contract #2 -> native shared library `.so`."""
    manifest = validate_midend_contract(midend_manifest_path)
    mid_mlir_path = Path(manifest["mid_mlir_path"]).resolve()
    out_root = Path(out_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    stem = Path(manifest["bytecode_source"]).stem

    mlir_opt_bin = find_llvm_tool("mlir-opt")
    mlir_translate_bin = find_llvm_tool("mlir-translate")
    clang_bin = find_llvm_tool("clang-19")

    # Backend Stage B1: MemRef/Linalg/SCF -> LLVM Dialect + C ABI wrappers
    llvm_mlir_path = out_root / f"{stem}.x86.llvm.mlir"
    subprocess.run(
        [
            mlir_opt_bin,
            str(mid_mlir_path),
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
            "-o",
            str(llvm_mlir_path),
        ],
        check=True,
    )

    # Backend Stage B2: MLIR LLVM Dialect -> LLVM IR (.ll)
    ll_path = out_root / f"{stem}.x86.ll"
    subprocess.run(
        [mlir_translate_bin, "--mlir-to-llvmir", str(llvm_mlir_path), "-o", str(ll_path)],
        check=True,
    )

    # Backend Stage B3: LLVM IR -> Native x86_64 Shared Library (lib<stem>.so)
    thunk_c = _emit_packed_entry_thunk(manifest, out_root / f"{stem}.entry_thunk.c")
    so_path = out_root / f"lib{stem}.so"
    x86_memref_rt = Path(__file__).resolve().parent / "runtime" / "x86_memref_rt.c"
    clang_cmd = [
        clang_bin,
        f"-{opt_level}",
        "-Wno-override-module",
        "-fPIC",
        "-shared",
        str(ll_path),
        str(thunk_c),
        str(x86_memref_rt),
        "-lm",
        "-o",
        str(so_path),
    ]
    subprocess.run(clang_cmd, check=True)

    abi = dict(manifest["abi"])
    abi["bytecode_source"] = manifest["bytecode_source"]
    abi["linalg_mlir"] = manifest["linalg_mlir_path"]
    abi["mid_mlir_path"] = str(mid_mlir_path)
    abi["midend_manifest_path"] = str(Path(midend_manifest_path).resolve())
    abi["llvm_ir"] = str(ll_path)
    abi["shared_library"] = str(so_path)
    abi["workspace_bytes"] = manifest["memory_plan"].get("workspace_bytes", 0)
    abi["sram_workspace_bytes"] = manifest["memory_plan"].get("sram_workspace_bytes", 0)
    abi["ddr_workspace_bytes"] = manifest["memory_plan"].get("ddr_workspace_bytes", 0)
    abi_path = out_root / f"{stem}.runtime_abi.json"
    abi_path.write_text(json.dumps(abi, indent=2), encoding="utf-8")
    abi["runtime_abi_path"] = str(abi_path)
    return abi


def compile_aetherbc_to_so(
    bytecode_path: str | Path,
    out_dir: str | Path,
    *,
    aether_opt: str | None = None,
    opt_level: str = "O2",
    static_plan: bool = False,
    flash_attention: bool = False,
    flash_br: int = 32,
    flash_bc: int = 32,
) -> dict:
    """2-Stage Facade: Stage 1 Midend (Contract #2) -> Stage 2 x86_64 `.so` Backend."""
    manifest = compile_aetherbc_to_midend(
        bytecode_path,
        out_dir,
        static_plan=static_plan,
        flash_attention=flash_attention,
        flash_br=flash_br,
        flash_bc=flash_bc,
        aether_opt=aether_opt,
    )
    return compile_midend_to_so(
        manifest["midend_manifest_path"],
        out_dir,
        opt_level=opt_level,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="AetherCompiler x86_64 CPU Backend: Contract #2 (.midend_manifest.json) or Contract #1 (.aetherbc) -> `.so`"
    )
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--midend-manifest", help="Contract #2 `.midend_manifest.json` (pure backend mode)")
    src.add_argument("--bytecode", help="Contract #1 `.aetherbc` (runs Midend + x86_64 Backend)")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--aether-opt", default=None)
    parser.add_argument("--opt-level", default="O2", choices=["O0", "O1", "O2", "O3"])
    args = parser.parse_args()

    if args.midend_manifest:
        abi = compile_midend_to_so(args.midend_manifest, args.out_dir, opt_level=args.opt_level)
    else:
        abi = compile_aetherbc_to_so(args.bytecode, args.out_dir, aether_opt=args.aether_opt, opt_level=args.opt_level)
    print(json.dumps(abi, indent=2))


if __name__ == "__main__":
    main()
