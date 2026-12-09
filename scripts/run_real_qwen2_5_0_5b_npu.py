#!/usr/bin/env python3
"""
Real HuggingFace `Qwen/Qwen2.5-0.5B-Instruct` End-to-End Compiler & Simulator Runner
for the Cloud AI NPU/DSA (`N x 64x64 MAC`, `32MB SRAM/core`, `64GB HBM @ 1.0 TB/s`).

Examples:
  # 1. Single run (4-core W4A8, auto-compiles & caches .aether_npu package):
  python3 scripts/run_real_qwen2_5_0_5b_npu.py --precision w4a8 --cores 4 --prompt "用两句话介绍一下AI编译器。"

  # 2. Full precision & multi-core benchmark (BF16 vs W8A8 vs W4A8 & 1/4/8 cores):
  python3 scripts/run_real_qwen2_5_0_5b_npu.py --compare --max-new-tokens 32

  # 3. Interactive live chat on the Cloud NPU Simulator:
  python3 scripts/run_real_qwen2_5_0_5b_npu.py --precision w8a8 --cores 4 --interactive
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from compiler.ir.target_desc import CloudNpuProfile
from runtime.npu_llm_runtime import CloudNpuLLMRuntime


def load_or_compile_real_qwen(
    model_dir: str,
    package_root: str,
    precision: str,
    num_cores: int,
    group_size: int = 32,
    prefill_buckets=(32, 64, 128),
    max_seq_len: int = 256,
    block_size: int = 16,
    force_recompile: bool = False,
) -> CloudNpuLLMRuntime:
    cfg_path = os.path.join(model_dir, "config.json")
    if not os.path.exists(cfg_path):
        raise FileNotFoundError(
            f"Missing HuggingFace checkpoint at {model_dir!r}. "
            f"Download Qwen/Qwen2.5-0.5B-Instruct first!"
        )
    with open(cfg_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    model_slug = os.path.basename(os.path.normpath(model_dir)).lower().replace(".", "_").replace("-", "_")
    if model_slug == "qwen2_5_0_5b_instruct":
        model_slug = "qwen2_5_0_5b"  # Preserve cached Qwen2.5-0.5B packages
    pkg_dir = os.path.join(package_root, f"{model_slug}_{precision}_c{num_cores}.aether_npu")
    manifest_path = os.path.join(pkg_dir, "manifest.json")
    if os.path.exists(manifest_path) and not force_recompile:
        t0 = time.perf_counter()
        rt = CloudNpuLLMRuntime.load_package(pkg_dir)
        print(f"[Load] Reloaded cached package '{pkg_dir}' in {time.perf_counter() - t0:.2f}s (zero recompile)")
        return rt

    profile = CloudNpuProfile(num_cores=num_cores)
    model_name = os.path.basename(os.path.normpath(model_dir))
    print(f"[Compile] Compiling real {model_name} -> {pkg_dir} ({precision}, {num_cores}-core)...")
    t0 = time.perf_counter()
    rt = CloudNpuLLMRuntime.compile_and_package(
        output_package_dir=pkg_dir,
        config=config,
        precision=precision,
        group_size=group_size,
        prefill_buckets=prefill_buckets,
        max_seq_len=max_seq_len,
        block_size=block_size,
        checkpoint_dir=model_dir,
        profile=profile,
        enable_double_buffering=True,
        enable_sram_fusion=True,
    )
    w_mb = os.path.getsize(os.path.join(pkg_dir, "weights.bin")) / (1024 * 1024)
    print(f"[Compile] Done in {time.perf_counter() - t0:.2f}s | weights.bin = {w_mb:.1f} MB")
    return rt


def _format_prompt_for_model(rt: CloudNpuLLMRuntime, user_msg: str, enable_thinking: bool) -> str:
    is_qwen3 = str(rt.config.get("model_type", "")).lower() == "qwen3"
    return rt.tokenizer.format_chat_prompt(
        user_msg,
        enable_thinking=(enable_thinking if is_qwen3 else None),
    )


def run_single(args: argparse.Namespace) -> None:
    rt = load_or_compile_real_qwen(
        args.model_dir, args.package_dir, args.precision, args.cores,
        max_seq_len=args.max_seq_len, force_recompile=args.recompile,
    )
    model_name = os.path.basename(os.path.normpath(args.model_dir))
    if args.interactive:
        print(f"\n=== Interactive Chat ({model_name}) on Aether Cloud NPU Simulator (type 'exit' to quit) ===")
        while True:
            try:
                user_msg = input("\nUser> ").strip()
            except EOFError:
                break
            if not user_msg or user_msg.lower() in ("exit", "quit"):
                break
            chat_prompt = _format_prompt_for_model(rt, user_msg, args.enable_thinking)
            res = rt.generate(
                chat_prompt,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_k=args.top_k,
                top_p=args.top_p,
                repetition_penalty=args.repetition_penalty,
            )
            print(f"{model_name} ({args.precision}, {args.cores}c)> {res.generated_text}")
            print(f"  [NPU Sim] TTFT={res.sim_ttft_ms:.2f}ms | Decode={res.sim_avg_tpot_ms:.2f}ms/tok ({res.sim_decode_tok_s:.1f} tok/s)")
        return

    chat_prompt = _format_prompt_for_model(rt, args.prompt, args.enable_thinking)
    res = rt.generate(
        chat_prompt,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        repetition_penalty=args.repetition_penalty,
        save_decode_trace_path=args.trace_out,
    )
    print("\n" + "=" * 78)
    print(f"Model: {model_name} | Prompt ({len(res.prompt_token_ids)} tokens): {args.prompt}")
    print("-" * 78)
    print(f"Response ({len(res.generated_token_ids)} tokens):\n{res.generated_text}")
    print("-" * 78)
    print(res.format_roofline_table())
    if args.trace_out:
        print(f"  * Chrome Trace saved to: {args.trace_out}")
    print("=" * 78)


def run_compare(args: argparse.Namespace) -> None:
    prompts = [
        ("CN", "请用一句话解释什么是人工智能编译器。"),
        ("EN", "Explain what a systolic array is in one concise sentence."),
    ]
    matrix = [
        ("bf16", 1),
        ("w8a8", 1),
        ("w4a8", 1),
        ("w4a8", 4),
        ("w4a8", 8),
    ]
    model_name = os.path.basename(os.path.normpath(args.model_dir))
    print("=" * 88)
    print(f" REAL HuggingFace {model_name} on Aether Cloud NPU (64x64 MAC / 32MB SRAM)")
    print("=" * 88)
    summary_rows = []
    for prec, nc in matrix:
        rt = load_or_compile_real_qwen(
            args.model_dir, args.package_dir, prec, nc,
            prefill_buckets=(64,), max_seq_len=128, force_recompile=args.recompile,
        )
        w_mb = os.path.getsize(os.path.join(rt.package_dir, "weights.bin")) / (1024 * 1024)
        for tag, ptxt in prompts:
            chat_p = _format_prompt_for_model(rt, ptxt, args.enable_thinking)
            res = rt.generate(chat_p, max_new_tokens=args.max_new_tokens, temperature=0.0)
            print(f"\n[{prec.upper()} | {nc}-Core | {tag}] TTFT={res.sim_ttft_ms:.2f}ms | TPOT={res.sim_avg_tpot_ms:.2f}ms ({res.sim_decode_tok_s:.1f} tok/s)")
            print(f"  Answer: {res.generated_text.strip()}")
            if tag == "CN":
                summary_rows.append((prec.upper(), nc, w_mb, res.sim_ttft_ms, res.sim_avg_tpot_ms, res.sim_decode_tok_s))

    print("\n" + "=" * 88)
    print(f"{'Precision':<10} {'Cores':>6} {'weights.bin':>12} {'TTFT(ms)':>10} {'TPOT(ms)':>10} {'Decode tok/s':>14}")
    print("-" * 88)
    for prec, nc, w_mb, ttft, tpot, tps in summary_rows:
        print(f"{prec:<10} {nc:>6d} {w_mb:>10.1f}MB {ttft:>10.3f} {tpot:>10.3f} {tps:>14.1f}")
    print("=" * 88)


def main() -> None:
    ap = argparse.ArgumentParser(description="Run real Qwen2.5-0.5B-Instruct on Aether Cloud NPU Simulator")
    ap.add_argument("--model-dir", default="/home/kaikai/learn/models/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--package-dir", default="/home/kaikai/learn/models/aether_npu_pkgs")
    ap.add_argument("--precision", default="w4a8", choices=["bf16", "fp16", "w8a8", "w4a8", "w4a16"])
    ap.add_argument("--cores", type=int, default=4)
    ap.add_argument("--prompt", default="请用两句话介绍一下AI编译器和脉动阵列。")
    ap.add_argument("--max-new-tokens", type=int, default=32)
    ap.add_argument("--max-seq-len", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-k", type=int, default=40)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--repetition-penalty", type=float, default=1.05)
    ap.add_argument("--trace-out", default=None)
    ap.add_argument("--enable-thinking", action="store_true", help="Enable Qwen3 <think>...</think> reasoning mode")
    ap.add_argument("--recompile", action="store_true")
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--interactive", action="store_true")
    args = ap.parse_args()

    if args.compare:
        run_compare(args)
    else:
        run_single(args)


if __name__ == "__main__":
    main()
