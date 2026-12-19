#!/usr/bin/env python3
"""AetherCompiler Hardware-Parametric Midend Driver (Contract #2: `aether.midend.v1`).

ZERO dependency on Python `aether` frontend SDK, PyTorch, or ANY specific backend!
Consumes ONLY Contract #1 (`.aetherbc` + `TargetProfile`), runs hardware-parametric
MLIR Midend passes (`libAetherMidend.a` + standard MLIR bufferization), and emits
Contract #2 artifacts consumable by ANY pluggable backend (`backends/riscv`,
`backends/x86_cpu`, `backends/npu_sim`, or future `backends/npu_v1`):

  1. `<stem>.linalg.mlir`          : Tensor-level Linalg IR (fused, scheduled, tiled)
  2. `<stem>.mid.mlir`             : Canonical Bufferized MemRef/Linalg/SCF IR
                                     (static workspace planned + DMA staged, ZERO backend ops)
  3. `<stem>.midend_manifest.json` : Versioned Contract #2 manifest (`aether.midend.v1`)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess

REPO_ROOT = Path(__file__).resolve().parents[2]
MIDEND_CONTRACT_VERSION = "aether.midend.v1"


def find_llvm_tool(name: str, fallback_dir: str = "/usr/lib/llvm-19/bin") -> str:
    cand = Path(fallback_dir) / name
    if cand.is_file():
        return str(cand)
    found = shutil.which(name)
    if found:
        return found
    raise FileNotFoundError(f"Required LLVM-19 tool '{name}' not found")


def find_aether_opt(explicit: str | None = None) -> str:
    if explicit:
        return explicit
    for cand in (
        REPO_ROOT / "build" / "bin" / "aether-opt",
        REPO_ROOT / "build" / "src" / "tools" / "aether-opt" / "aether-opt",
    ):
        if cand.is_file():
            return str(cand)
    found = shutil.which("aether-opt")
    if found:
        return found
    raise FileNotFoundError("aether-opt not found (expected build/bin/aether-opt)")


def parse_func_abi(linalg_mlir: str) -> dict:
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
        "buffer_arg_indices": [i for i, a in enumerate(arg_types[:num_user]) if a.get("is_buffer", False)],
    }


def _extract_i64_attr(mlir_text: str, attr: str, default: int = 0) -> int:
    m = re.search(rf"aether\.{attr}\s*=\s*(\d+)", mlir_text)
    return int(m.group(1)) if m else default


def validate_midend_contract(manifest_path: str | Path) -> dict:
    """Validate Contract #2 (`aether.midend.v1`) integrity & strict layer isolation."""
    mp = Path(manifest_path).resolve()
    manifest = json.loads(mp.read_text(encoding="utf-8"))
    if manifest.get("midend_contract_version") != MIDEND_CONTRACT_VERSION:
        raise ValueError(
            f"Unsupported midend contract version: {manifest.get('midend_contract_version')} "
            f"(expected {MIDEND_CONTRACT_VERSION})"
        )
    mid_mlir = Path(manifest["mid_mlir_path"])
    if not mid_mlir.is_file():
        raise FileNotFoundError(f"Midend IR file missing: {mid_mlir}")
    ir_text = mid_mlir.read_text(encoding="utf-8")

    # 1. Zero frontend `aether.*` ops may remain (function metadata attrs like `aether.workspace_bytes` are allowed)
    leaked_frontend_ops = re.findall(r"(?:^|\s|=)\s*(aether\.[a-z0-9_]+)\s*(?:\(|\s+%|\s+\")", ir_text, re.M)
    if leaked_frontend_ops:
        raise ValueError(f"Midend Contract #2 violation: leaked frontend ops {leaked_frontend_ops[:5]}")

    # 2. Zero backend-specific symbols / LLVM dialect ops may leak into Midend IR
    forbidden_backend_tokens = ("aether_ukernel_", "aether_cuda_", "aether.npu_cmdstream", "llvm.func", "llvm.call")
    for tok in forbidden_backend_tokens:
        if tok in ir_text:
            raise ValueError(f"Midend Contract #2 violation: leaked backend token '{tok}' in {mid_mlir.name}")

    # 3. Bufferized IR must use memref boundaries
    if "memref<" not in ir_text:
        raise ValueError(f"Midend Contract #2 violation: expected bufferized memref IR in {mid_mlir.name}")

    return manifest


def compile_aetherbc_to_midend(
    bytecode_path: str | Path,
    out_dir: str | Path,
    *,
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
    aether_opt: str | None = None,
) -> dict:
    """Run ONLY hardware-parametric Midend passes and emit Contract #2 (`.mid.mlir` + `.midend_manifest.json`)."""
    bc_path = Path(bytecode_path).resolve()
    out_root = Path(out_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    stem = bc_path.stem

    aether_opt_bin = find_aether_opt(aether_opt)
    mlir_opt_bin = find_llvm_tool("mlir-opt")

    # Stage M1: Contract #1 (.aetherbc) -> Tensor-level Linalg (+ Fuse, Schedule, Target-Driven Tile)
    linalg_path = out_root / f"{stem}.linalg.mlir"
    a2l_opts = []
    if fuse_dequant_matmul:
        a2l_opts.append("fuse-dequant-matmul=true")
    if flash_attention:
        a2l_opts.extend(["flash-attention=true", f"flash-br={int(flash_br)}", f"flash-bc={int(flash_bc)}"])
    a2l_pass = f"--aether-to-linalg={' '.join(a2l_opts)}" if a2l_opts else "--aether-to-linalg"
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
            tile_opts.append(f"tile-sizes={','.join(str(int(x)) for x in tile_sizes)}")
        if enable_microkernel:
            tile_opts.append("enable-microkernel=true")
        stage1_cmd.append(f"--aether-linalg-tile={' '.join(tile_opts)}")

    res1 = subprocess.run(stage1_cmd, capture_output=True, text=True, check=True)
    linalg_text = res1.stdout
    linalg_path.write_text(linalg_text, encoding="utf-8")
    abi = parse_func_abi(linalg_text)

    # Stage M2: One-Shot Bufferization + Out-Params (+ optional Dealloc when not using static planning)
    buf_path = out_root / f"{stem}.bufferized.mlir"
    buf_cmd = [
        mlir_opt_bin,
        str(linalg_path),
        "--one-shot-bufferize=bufferize-function-boundaries function-boundary-type-conversion=identity-layout-map allow-return-allocs-from-loops=true",
        "--buffer-results-to-out-params=hoist-static-allocs=false",
    ]
    if dealloc_buffers and not static_plan:
        buf_cmd.extend([
            "--buffer-deallocation-pipeline",
            "--convert-bufferization-to-memref",
        ])
    buf_cmd.extend(["-o", str(buf_path)])
    subprocess.run(buf_cmd, check=True)

    # Stage M3: Hardware-Parametric Static Memory Planning & DMA Staging (ZERO backend passes!)
    mid_mlir_path = out_root / f"{stem}.mid.mlir"
    if static_plan or dma_staging:
        m3_cmd = [aether_opt_bin, str(buf_path)]
        if static_plan:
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
            m3_cmd.append(f"--aether-static-memory-plan={' '.join(plan_opts)}")
        if dma_staging:
            dma_opts = []
            if target_json:
                dma_opts.append(f"target-json={Path(target_json).resolve()}")
            elif target_profile:
                dma_opts.append(f"target={target_profile}")
            dma_opts.append(f"materialize-copies={'true' if dma_materialize_copies else 'false'}")
            m3_cmd.append(f"--aether-dma-staging={' '.join(dma_opts)}")
        res_m3 = subprocess.run(m3_cmd, capture_output=True, text=True, check=True)
        mid_text = res_m3.stdout
        mid_mlir_path.write_text(mid_text, encoding="utf-8")
    else:
        mid_text = buf_path.read_text(encoding="utf-8")
        mid_mlir_path.write_text(mid_text, encoding="utf-8")

    # Collect hardware-parametric midend telemetry into Contract #2 manifest
    ws_bytes = _extract_i64_attr(mid_text, "workspace_bytes", 0)
    mb = re.search(r'aether\.dma_bottleneck\s*=\s*"([^"]+)"', mid_text)
    mf = re.search(r"aether\.workspace_fits_sram\s*=\s*(true|false)", mid_text)

    manifest = {
        "midend_contract_version": MIDEND_CONTRACT_VERSION,
        "bytecode_source": str(bc_path),
        "linalg_mlir_path": str(linalg_path),
        "mid_mlir_path": str(mid_mlir_path),
        "target_profile": target_profile,
        "target_json": str(Path(target_json).resolve()) if target_json else None,
        "abi": abi,
        "memory_plan": {
            "static_plan": bool(static_plan),
            "dealloc_buffers": bool(dealloc_buffers),
            "workspace_bytes": ws_bytes,
            "sram_workspace_bytes": _extract_i64_attr(mid_text, "sram_workspace_bytes", ws_bytes),
            "ddr_workspace_bytes": _extract_i64_attr(mid_text, "ddr_workspace_bytes", 0),
            "spilled_buffer_count": _extract_i64_attr(mid_text, "spilled_buffer_count", 0),
            "workspace_unplanned_bytes": _extract_i64_attr(mid_text, "workspace_unplanned_bytes", 0),
            "workspace_alignment": _extract_i64_attr(mid_text, "workspace_alignment", 64),
            "workspace_num_buffers": _extract_i64_attr(mid_text, "workspace_num_buffers", 0),
            "workspace_symbolic_buffers": _extract_i64_attr(mid_text, "workspace_symbolic_buffers", 0),
            "workspace_fits_sram": (mf.group(1) == "true") if mf else None,
            "remaining_dynamic_allocs": len(re.findall(r"\bmemref\.alloc\b", mid_text)) if static_plan else None,
        },
        "dma_staging": {
            "enabled": bool(dma_staging),
            "dma_staged_ops": _extract_i64_attr(mid_text, "dma_staged_ops", 0),
            "dma_total_bytes": _extract_i64_attr(mid_text, "dma_total_bytes", 0),
            "dma_compute_flops": _extract_i64_attr(mid_text, "dma_compute_flops", 0),
            "dma_pingpong_hiding_pct": _extract_i64_attr(mid_text, "dma_pingpong_hiding_pct", 0),
            "dma_bottleneck": mb.group(1) if mb else None,
        },
        "schedule": {
            "fused": bool(fuse),
            "fuse_dequant_matmul": bool(fuse_dequant_matmul),
            "schedule_min_peak": bool(schedule_min_peak),
            "schedule_peak_before_bytes": _extract_i64_attr(linalg_text, "schedule_peak_before_bytes", 0),
            "schedule_peak_after_bytes": _extract_i64_attr(linalg_text, "schedule_peak_after_bytes", 0),
            "schedule_reordered_ops": _extract_i64_attr(linalg_text, "schedule_reordered_ops", 0),
            "tile_sizes": list(tile_sizes) if tile_sizes is not None else None,
            "enable_microkernel": bool(enable_microkernel),
        },
        "flash_attention": {
            "enabled": bool(flash_attention),
            "flash_attention_ops": _extract_i64_attr(linalg_text, "flash_attention_ops", 0),
            "flash_attention_tile_br": _extract_i64_attr(linalg_text, "flash_attention_tile_br", 0),
            "flash_attention_tile_bc": _extract_i64_attr(linalg_text, "flash_attention_tile_bc", 0),
            "flash_attention_saved_score_bytes": _extract_i64_attr(linalg_text, "flash_attention_saved_score_bytes", 0),
        },
        "ir_stats": {
            "linalg_generic_count": linalg_text.count("linalg.generic"),
            "scf_for_loop_count": linalg_text.count("scf.for"),
        },
    }

    manifest_path = out_root / f"{stem}.midend_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    manifest["midend_manifest_path"] = str(manifest_path)

    # Self-verify Contract #2 invariants immediately
    validate_midend_contract(manifest_path)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="AetherCompiler Hardware-Parametric Midend: Contract #1 (.aetherbc) -> Contract #2 (.mid.mlir + manifest)"
    )
    parser.add_argument("--bytecode", required=True, help="Input Contract #1 `.aetherbc` path")
    parser.add_argument("--out-dir", required=True, help="Output directory for Contract #2 `.mid.mlir` & manifest")
    parser.add_argument("--target", default="", help="TargetProfile preset name")
    parser.add_argument("--target-json", default="", help="Path to external TargetProfile JSON in src/midend/profiles/")
    parser.add_argument("--fuse", action="store_true")
    parser.add_argument("--fuse-dequant-matmul", action="store_true")
    parser.add_argument("--flash-attention", action="store_true")
    parser.add_argument("--flash-br", type=int, default=32)
    parser.add_argument("--flash-bc", type=int, default=32)
    parser.add_argument("--schedule-min-peak", action="store_true")
    parser.add_argument("--tile-sizes", default="", help="Optional M,N,K override e.g. 16,16,16")
    parser.add_argument("--microkernel", action="store_true")
    parser.add_argument("--static-plan", action="store_true")
    parser.add_argument("--enable-tier-spill", action="store_true")
    parser.add_argument("--sym-upper-bounds", default="")
    parser.add_argument("--dma-staging", action="store_true")
    parser.add_argument("--dma-materialize-copies", action="store_true")
    parser.add_argument("--dealloc", action="store_true")
    parser.add_argument("--aether-opt", default=None)
    args = parser.parse_args()
    ts = tuple(int(x) for x in args.tile_sizes.split(",")) if args.tile_sizes.strip() else None
    manifest = compile_aetherbc_to_midend(
        args.bytecode,
        args.out_dir,
        fuse=args.fuse,
        fuse_dequant_matmul=args.fuse_dequant_matmul,
        flash_attention=args.flash_attention,
        flash_br=args.flash_br,
        flash_bc=args.flash_bc,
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
        dma_materialize_copies=args.dma_materialize_copies,
        aether_opt=args.aether_opt,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
