#!/usr/bin/env python3
"""Standalone Midend/Backend Compiler Driver (ZERO dependency on Python `aether` SDK or PyTorch).

Consumes ONLY a frozen `.aetherbc` (ABI v1.0) binary file and compiles it into:
  1. `<name>.linalg.mlir`      : Standard MLIR `func + tensor + linalg + scf` IR (zero `aether.*` ops)
  2. `<name>.llvm.mlir`        : Bufferized LLVM Dialect IR with C ABI wrappers (`_mlir_ciface_*`)
  3. `<name>.ll`               : Standard LLVM IR
  4. `lib<name>.so`            : Native x86_64 shared library compiled by `clang-19 -O2 -shared`
  5. `<name>.runtime_abi.json` : Machine-readable C ABI metadata (user input count, ordered weight arg names, dtypes)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess


def _find_tool(name: str, fallback_dir: str = "/usr/lib/llvm-19/bin") -> str:
    cand = Path(fallback_dir) / name
    if cand.is_file():
        return str(cand)
    found = shutil.which(name)
    if found:
        return found
    raise FileNotFoundError(f"Required LLVM/MLIR-19 tool '{name}' not found in PATH or {fallback_dir}")


def _find_aether_opt(explicit: str | None = None) -> str:
    if explicit:
        return explicit
    repo_opt = Path(__file__).resolve().parents[1] / "build" / "compiler" / "tools" / "aether-opt" / "aether-opt"
    if repo_opt.is_file():
        return str(repo_opt)
    found = shutil.which("aether-opt")
    if found:
        return found
    raise FileNotFoundError("aether-opt not found; build C++ targets or pass --aether-opt")


def _parse_func_abi(linalg_mlir: str) -> dict:
    """Parse lowered `func.func @<name>(...) -> (...) attributes {...}` directly from standard MLIR."""
    m = re.search(r"func\.func\s+@([A-Za-z0-9_]+)\((.*?)\)\s*->\s*(.*?)\s*attributes\s*\{(.*?)\}\s*\{", linalg_mlir, re.S)
    if not m:
        raise ValueError("Could not locate lowered func.func with attributes in linalg MLIR")
    fn_name = m.group(1)
    args_str = m.group(2)
    ret_str = m.group(3).strip()
    attrs_str = m.group(4)

    def _parse_tensor_type(ty_s: str) -> dict:
        tm = re.search(r"tensor<([^>]+)>", ty_s)
        if not tm:
            return {"dims": [], "dtype": ty_s.strip()}
        parts = tm.group(1).split("x")
        dtype = parts[-1]
        dims = [-1 if d == "?" else int(d) for d in parts[:-1]]
        return {"dims": dims, "dtype": dtype}

    arg_types = [_parse_tensor_type(a) for a in re.findall(r"tensor<[^>]+>", args_str)]
    ret_types = [_parse_tensor_type(r) for r in re.findall(r"tensor<[^>]+>", ret_str)]

    weight_args: list[str] = []
    wm = re.search(r"aether\.weight_args\s*=\s*\[(.*?)\]", attrs_str, re.S)
    if wm:
        weight_args = re.findall(r'"([^"]+)"', wm.group(1))

    nm = re.search(r"aether\.num_user_inputs\s*=\s*(\d+)", attrs_str)
    num_user_inputs = int(nm.group(1)) if nm else (len(arg_types) - len(weight_args))

    return {
        "func_name": fn_name,
        "c_symbol": f"_mlir_ciface_{fn_name}",
        "num_user_inputs": num_user_inputs,
        "user_inputs": arg_types[:num_user_inputs],
        "weight_args": [
            {"name": wname, **wty}
            for wname, wty in zip(weight_args, arg_types[num_user_inputs:])
        ],
        "outputs": ret_types,
    }


def compile_aetherbc_to_so(
    bytecode_path: str | Path,
    out_dir: str | Path,
    *,
    aether_opt: str | None = None,
    opt_level: str = "O2",
) -> dict:
    bc_path = Path(bytecode_path).resolve()
    out_root = Path(out_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    stem = bc_path.stem

    aether_opt_bin = _find_aether_opt(aether_opt)
    mlir_opt_bin = _find_tool("mlir-opt")
    mlir_translate_bin = _find_tool("mlir-translate")
    clang_bin = _find_tool("clang-19")

    # Stage 1: Frozen .aetherbc -> Standard MLIR `func + tensor + linalg + scf`
    linalg_path = out_root / f"{stem}.linalg.mlir"
    res1 = subprocess.run(
        [aether_opt_bin, str(bc_path), "--aether-to-linalg"],
        capture_output=True,
        text=True,
        check=True,
    )
    linalg_mlir = res1.stdout
    linalg_path.write_text(linalg_mlir, encoding="utf-8")
    abi = _parse_func_abi(linalg_mlir)

    # Stage 2: One-Shot Bufferize + Out-Params + Loops + LLVM Dialect + C ABI Wrappers
    llvm_mlir_path = out_root / f"{stem}.llvm.mlir"
    mlir_pipeline = [
        mlir_opt_bin,
        str(linalg_path),
        "--one-shot-bufferize=bufferize-function-boundaries function-boundary-type-conversion=identity-layout-map",
        "--buffer-results-to-out-params=hoist-static-allocs=false",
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
    ]
    subprocess.run(mlir_pipeline, check=True)

    # Stage 3: MLIR LLVM Dialect -> Standard LLVM IR (.ll)
    ll_path = out_root / f"{stem}.ll"
    subprocess.run(
        [mlir_translate_bin, "--mlir-to-llvmir", str(llvm_mlir_path), "-o", str(ll_path)],
        check=True,
    )

    # Stage 4: LLVM IR -> Native x86_64 Shared Library (lib<name>.so)
    so_path = out_root / f"lib{stem}.so"
    llvm_lib_dir = str(Path(clang_bin).resolve().parents[1] / "lib")
    clang_cmd = [
        clang_bin,
        f"-{opt_level}",
        "-Wno-override-module",
        "-fPIC",
        "-shared",
        str(ll_path),
        "-lm",
        "-o",
        str(so_path),
    ]
    if (Path(llvm_lib_dir) / "libmlir_c_runner_utils.so").exists():
        clang_cmd.extend([f"-L{llvm_lib_dir}", f"-Wl,-rpath,{llvm_lib_dir}", "-lmlir_c_runner_utils"])
    subprocess.run(clang_cmd, check=True)

    abi["bytecode_source"] = str(bc_path)
    abi["linalg_mlir"] = str(linalg_path)
    abi["llvm_ir"] = str(ll_path)
    abi["shared_library"] = str(so_path)
    abi_path = out_root / f"{stem}.runtime_abi.json"
    abi_path.write_text(json.dumps(abi, indent=2), encoding="utf-8")
    return abi


def main() -> None:
    parser = argparse.ArgumentParser(description="Compile frozen `.aetherbc` to native LLVM CPU `.so`")
    parser.add_argument("--bytecode", required=True, help="Path to `.aetherbc` binary contract")
    parser.add_argument("--out-dir", required=True, help="Output directory for `.so` & runtime ABI")
    parser.add_argument("--aether-opt", default=None, help="Optional explicit path to `aether-opt`")
    parser.add_argument("--opt-level", default="O2", choices=["O0", "O1", "O2", "O3"])
    args = parser.parse_args()

    abi = compile_aetherbc_to_so(
        args.bytecode,
        args.out_dir,
        aether_opt=args.aether_opt,
        opt_level=args.opt_level,
    )
    print(json.dumps(abi, indent=2))


if __name__ == "__main__":
    main()
