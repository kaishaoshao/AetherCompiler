"""
Live NVIDIA GPU Benchmark: CUDA GEMM TFLOPS + End-to-End Qwen2 LLM Serving on RTX GPU.

Part 1: Hardware `cudaEventElapsedTime` GEMM Benchmark (512^3, 1024^3, 2048^3):
  - `naive` vs `smem_tiled` vs `reg_tiled_64x64` (4x4 register-blocked outer-product)
Part 2: End-to-End 4-Layer Qwen2 LLM Serving Benchmark LIVE on GPU VRAM (`device="cuda"`):
  - FP32, BF16, INT8 W8A32, INT4 W4A32 (Prefill 24 tokens + 32 Paged-KV Decode tokens)
"""

import os
import sys
import tempfile

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from compiler.context import CompileContext
from compiler.frontend import Graph, Tensor, ops
from compiler.pipeline import AetherPipeline
from runtime.cuda_jit import CudaJitExecutor, detect_gpu_info, is_cuda_gpu_available
from runtime.llm_runtime import NativeLLMRuntime
from tests.test_native_llm_runtime import _create_hf_qwen2_checkpoint


def benchmark_gpu_gemm(M: int, N: int, K: int):
    g = Graph(name=f"cuda_gemm_{M}x{N}x{K}")
    x, w = Tensor("X", (M, K)), Tensor("W", (K, N))
    g.add_input(x)
    g.add_input(w)
    nm, y = ops.matmul(x, w, name="mm")
    g.add_node(nm)
    g.set_outputs([y])

    x_f = [((i * 17 + 3) % 29 - 14) * 0.05 for i in range(M * K)]
    w_f = [((i * 13 + 7) % 31 - 15) * 0.05 for i in range(K * N)]
    flops = 2.0 * M * N * K

    print(f"\n=== CUDA GPU GEMM Benchmark: {M}x{N}x{K} ({flops / 1e9:.2f} GFLOPs, hardware cudaEvent) ===")
    print(f"{'CUDA Kernel':<20} | {'GPU (ms)':>10} | {'TFLOPS':>8} | {'Speedup':>8} | {'MaxDiff':>10}")
    print("-" * 68)

    base_ms = None
    base_out = None
    for kern in ("naive", "smem_tiled", "reg_tiled"):
        res = AetherPipeline(
            context=CompileContext(num_cores=1, verify_after_each=False),
            pass_pipeline="minimal",
            enable_dma_routing=False,
            enable_inplace=False,
            enable_flow_dispatch=False,
            codegen_target="cuda",
            cuda_gemm_kernel=kern,
            clone_input=True,
        ).compile(g)
        offsets = {t.name: t.allocated_offset or 0 for t in res.graph.get_all_tensors()}
        out_t = res.graph.outputs[0]
        jit = CudaJitExecutor(res.cuda_source, res.planned_memory_bytes)
        bm = jit.benchmark(
            {"X": x_f, "W": w_f}, offsets, [out_t.name], {out_t.name: (M, N)}, warmup=8, repeat=30
        )
        ms = bm["gpu_ms"]
        out_v = bm["outputs"][out_t.name]
        if base_ms is None:
            base_ms = ms
            base_out = out_v
            diff = 0.0
        else:
            diff = max(abs(a - b) for a, b in zip(out_v, base_out))
        tflops = flops / (ms * 1e9)
        sp = base_ms / ms if ms > 0 else 0.0
        print(f"{kern:<20} | {ms:>10.4f} | {tflops:>8.2f} | {sp:>7.2f}x | {diff:>10.2e}")


def benchmark_gpu_qwen2():
    num_layers, dim, num_heads, num_kv_heads, intermediate, vocab_size = 4, 256, 8, 2, 512, 512
    prompt_len, gen_tokens = 24, 32
    print(
        f"\n=== Live CUDA GPU End-to-End Qwen2 Serving Benchmark (Eager vs CUDA Graphs) ===\n"
        f"  Config: {num_layers} layers | dim={dim} | H={num_heads}, KV_H={num_kv_heads} | MLP={intermediate} | vocab={vocab_size}"
    )
    print(f"{'Mode / Prec':<20} | {'VRAM (KB)':>10} | {'GPU Event (ms)':>14} | {'E2E TPOT (ms)':>13} | {'GPU tok/s':>10} | {'Graph Speedup':>13}")
    print("-" * 96)

    with tempfile.TemporaryDirectory() as tmpdir:
        _create_hf_qwen2_checkpoint(
            tmpdir, vocab_size=vocab_size, dim=dim, num_heads=num_heads,
            num_kv_heads=num_kv_heads, intermediate_size=intermediate, num_layers=num_layers,
        )
        prompt_ids = [4 + (i % 12) for i in range(prompt_len)]
        for prec in ("fp32", "bf16", "int8", "int4"):
            eager_tpot = None
            for use_cg, tag in [(False, "Eager"), (True, "CUDAGraph")]:
                rt = NativeLLMRuntime.from_huggingface(
                    tmpdir, precision=prec, quant_group_size=32, max_seq_len=128,
                    block_size=8, prefill_buckets=(1, 8, 16, 32, 64), device="cuda",
                    use_cuda_graph=use_cg,
                )
                rt.prefill_compiler.get_or_compile(prompt_len)
                res = rt.generate_from_ids(prompt_ids, max_new_tokens=gen_tokens, stop_on_eos=False)
                gpu_ev_ms = rt.decode_entry.session.benchmark_gpu(warmup=10, repeat=50)
                if not use_cg:
                    eager_tpot = res.tpot_ms
                    sp_str = "1.00x"
                else:
                    sp = eager_tpot / res.tpot_ms if res.tpot_ms > 0 else 0.0
                    sp_str = f"{sp:.2f}x"
                label = f"{prec.upper()} ({tag})"
                print(
                    f"{label:<20} | {rt.decode_dram_bytes / 1024:>10.1f} | {gpu_ev_ms:>14.4f} | "
                    f"{res.tpot_ms:>13.3f} | {res.tokens_per_sec:>10.1f} | {sp_str:>13}"
                )


def main():
    if not is_cuda_gpu_available():
        print("CUDA GPU or nvcc not available on this host.")
        return
    info = detect_gpu_info()
    print(f"\n>>> Target GPU: {info['name']} | VRAM: {info['memory_total']} | Arch: {info['arch']} | Driver: {info['driver']} <<<")
    for sz in (512, 1024, 2048):
        benchmark_gpu_gemm(sz, sz, sz)
    benchmark_gpu_qwen2()


if __name__ == "__main__":
    main()
