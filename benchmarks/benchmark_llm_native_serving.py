"""
End-to-End Native Compiled LLM Serving Benchmark (Scheme A — Real tokens/s on Host CPU).

Compiles a multi-layer HuggingFace-format Qwen2 Causal LM checkpoint through
`AetherPipeline(use_loop_ir_codegen=True)` -> `gcc -O3 -march=native -ffast-math`
with Persistent Resident DRAM, Shape-Bucketed Prefill, and In-Place Paged KV-Cache,
measuring real TTFT (ms), Decode TPOT (ms), Decode Throughput (tokens/s), and DRAM
footprint across FP32, BF16, INT8 W8A32, and INT4 W4A32!
"""

import os
import sys
import tempfile

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from tests.test_native_llm_runtime import _create_hf_qwen2_checkpoint
from runtime.llm_runtime import NativeLLMRuntime


def main():
    num_layers = 4
    dim = 256
    num_heads = 8
    num_kv_heads = 2
    intermediate = 512
    vocab_size = 512
    prompt_len = 24
    gen_tokens = 32

    print(
        f"\n=== End-to-End Native Compiled Qwen2 LLM Serving Benchmark ===\n"
        f"  Config : {num_layers} layers | dim={dim} | H={num_heads}, KV_H={num_kv_heads} | "
        f"MLP={intermediate} | vocab={vocab_size}\n"
        f"  Task   : Prefill {prompt_len} tokens (bucket=32) + Autoregressive Paged-KV Decode {gen_tokens} tokens (1-Thread)\n"
    )
    print(f"{'Precision':<12} | {'Decode DRAM (KB)':>16} | {'DRAM Ratio':>10} | {'TTFT (ms)':>10} | {'TPOT (ms)':>10} | {'Decode tok/s':>12}")
    print("-" * 86)

    with tempfile.TemporaryDirectory() as tmpdir:
        _create_hf_qwen2_checkpoint(
            tmpdir,
            vocab_size=vocab_size,
            dim=dim,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            intermediate_size=intermediate,
            num_layers=num_layers,
        )
        prompt_ids = [4 + (i % 12) for i in range(prompt_len)]
        fp32_dram = None

        for prec in ("fp32", "bf16", "int8", "int4"):
            rt = NativeLLMRuntime.from_huggingface(
                tmpdir,
                precision=prec,
                quant_group_size=32,
                max_seq_len=128,
                block_size=8,
                prefill_buckets=(1, 8, 16, 32, 64),
            )
            # Warmup prefill bucket compilation once (AOT serving behavior)
            rt.prefill_compiler.get_or_compile(prompt_len)

            res = rt.generate_from_ids(prompt_ids, max_new_tokens=gen_tokens, stop_on_eos=False)
            if fp32_dram is None:
                fp32_dram = rt.decode_dram_bytes
            ratio = fp32_dram / rt.decode_dram_bytes
            print(
                f"{prec.upper():<12} | {rt.decode_dram_bytes / 1024:>16.1f} | {ratio:>9.2f}x | "
                f"{res.ttft_ms:>10.2f} | {res.tpot_ms:>10.3f} | {res.tokens_per_sec:>12.1f}"
            )


if __name__ == "__main__":
    main()
