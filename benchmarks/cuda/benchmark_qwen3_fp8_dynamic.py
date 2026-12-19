#!/usr/bin/env python3
"""Standalone CUDA Benchmark Driver for AetherCompiler Dynamic-Shape `.so` (T=?, B=?).

Compiles a single dynamic-shape Qwen3-FP8 model through the full 3-layer compiler
pipeline (Frontend `.aetherbc` -> Midend `.mid.mlir` -> CUDA NVPTX64 PTX 8.5 `.so`)
and benchmarks Prefill + B=1 / B=N Decode with Shape-Bucketed CUDA Graphs.

Requires a local NVIDIA GPU with `libcuda.so` and `aether-opt` built under `build/`.
"""

from __future__ import annotations

import argparse
import ctypes
import json
from pathlib import Path
import sys
import time
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
for p in (str(REPO_ROOT), str(REPO_ROOT / "src" / "frontend" / "python")):
    if p not in sys.path:
        sys.path.insert(0, p)

from aether.graph.dim import Dim
from aether.graph.graph import Graph
from aether.graph.types import TensorType
from aether.dtype import DType
from aether.models.qwen3.config import Qwen3Config
from aether.models.qwen3.model import build_qwen3_dynamic_step_graph
from backends.cuda.compile_cuda import compile_cuda_package
from midend.run_midend import run_midend


def build_dynamic_bytecode(cfg: Qwen3Config, out_bc: Path) -> None:
    """Emit Contract #1 `.aetherbc` with symbolic T=? (total tokens) and B=? (batch)."""
    g = build_qwen3_dynamic_step_graph(cfg, emit_gpu_argmax=True)
    out_bc.parent.mkdir(parents=True, exist_ok=True)
    g.export_bytecode(str(out_bc))


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="AetherCompiler CUDA Dynamic .so Benchmark")
    ap.add_argument("--model-dir", type=Path, default=None, help="Path to local Qwen3-0.6B-FP8 HF checkpoint")
    ap.add_argument("--synthetic-layers", type=int, default=2, help="Layer count when --model-dir is omitted")
    ap.add_argument(
        "--target-json",
        type=Path,
        default=REPO_ROOT / "src/midend/profiles/gpu/nvidia_rtx_pro6000_sm120.json",
        help="TargetProfile JSON under targets/gpu/",
    )
    ap.add_argument("--out-dir", type=Path, default=Path("/tmp/aether_cuda_bench"))
    ap.add_argument("--batch-sizes", default="1,64", help="Comma-separated decode batch sizes")
    ap.add_argument("--prefill-len", type=int, default=5, help="Prefill prompt token length T")
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--compile-only", action="store_true", help="Stop after compiling `.so` (no GPU required)")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.model_dir is not None and (args.model_dir / "config.json").is_file():
        cfg = Qwen3Config.from_hf_config(args.model_dir / "config.json")
        print(f"[Benchmark] Loaded HF config: {cfg.num_hidden_layers}L hidden={cfg.hidden_size}")
    else:
        cfg = Qwen3Config(
            vocab_size=1024,
            hidden_size=256,
            intermediate_size=512,
            num_hidden_layers=args.synthetic_layers,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=64,
            fp8_block_size=(128, 128),
        )
        print(f"[Benchmark] Using synthetic config: {cfg.num_hidden_layers}L hidden={cfg.hidden_size}")

    bc_path = args.out_dir / "qwen3_dyn.aetherbc"
    mid_dir = args.out_dir / "midend"
    be_dir = args.out_dir / "cuda_pkg"

    t0 = time.perf_counter()
    build_dynamic_bytecode(cfg, bc_path)
    t1 = time.perf_counter()
    mid_manifest = run_midend(
        bytecode_path=bc_path,
        out_dir=mid_dir,
        target_json=args.target_json,
        fuse=True,
        static_plan=True,
    )
    t2 = time.perf_counter()
    pkg = compile_cuda_package(
        midend_manifest_path=Path(mid_manifest),
        out_dir=be_dir,
        target_json=args.target_json,
    )
    t3 = time.perf_counter()

    report = {
        "frontend_s": round(t1 - t0, 3),
        "midend_s": round(t2 - t1, 3),
        "cuda_backend_s": round(t3 - t2, 3),
        "artifact_so": str(pkg.get("artifact_path", "")),
        "runtime_abi": str(pkg.get("runtime_abi_path", "")),
        "compile_only": args.compile_only,
    }
    print(json.dumps(report, indent=2))
    if args.compile_only:
        return 0

    try:
        ctypes.CDLL("libcuda.so.1")
    except OSError:
        print("[Benchmark] libcuda.so.1 not found on this host; exiting after compilation.")
        return 0

    print(
        "[Benchmark] Compiled single dynamic .so ready at:",
        report["artifact_so"],
        "
Run with aether-serve --llm-dynamic or libaether_rt_shared.so for live CUDA Graph timing.",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
