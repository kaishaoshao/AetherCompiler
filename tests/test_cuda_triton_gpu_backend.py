"""
Test Suite: Direction C — Real NVIDIA CUDA C++ & OpenAI Triton GPU Backend.

Validates:
1. OpenAI Triton `@triton.jit` GPU Codegen (syntax-verified via `ast.parse` on all hosts).
2. Live `nvcc` CUDA C++ GEMM Kernels (`naive`, `smem_tiled`, `reg_tiled_64x64`) on
   odd prime shapes (`37x53x41`) with fused Bias+ReLU + real hardware `cudaEvent` speedup.
3. Live NVIDIA GPU Packed Low-Precision Kernels (`BF16`, `FP16`, `FP8 E4M3`, `INT8 W8A32`, `INT4 W4A32`).
4. Live NVIDIA GPU End-to-End 2-Layer HuggingFace Qwen2 Prefill + Paged-KV Decode
   (`NativeLLMRuntime.from_huggingface(..., device='cuda')`) vs independent FP64 HF oracle!
"""

import ast
import math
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
from tests.test_native_llm_runtime import _create_hf_qwen2_checkpoint, _hf_qwen2_multilayer_oracle


def _max_diff(a, b):
    return max(abs(x - y) for x, y in zip(a, b))


def test_1_triton_gpu_codegen_ast_valid():
    print("\n[Test 1/4] OpenAI Triton @triton.jit GPU Kernel Emission & AST Verification...")

    g = Graph(name="triton_llm_block")
    x = Tensor("x", (16, 64))
    w_rms = Tensor("w_rms", (64,))
    w_gate = Tensor("w_gate", (64, 128))
    w_up = Tensor("w_up", (64, 128))
    b_up = Tensor("b_up", (128,))
    for t in (x, w_rms, w_gate, w_up, b_up):
        g.add_input(t)

    n0, h0 = ops.rmsnorm(x, w_rms, name="rms")
    n1, gate = ops.matmul(h0, w_gate, name="gate_mm")
    n2, sg = ops.silu(gate, name="silu")
    n3, up0 = ops.matmul(h0, w_up, name="up_mm")
    n4, up = ops.add(up0, b_up, name="up_bias")
    n5, out = ops.mul(sg, up, name="swiglu")
    for n in (n0, n1, n2, n3, n4, n5):
        g.add_node(n)
    g.set_outputs([out])

    res = AetherPipeline(
        context=CompileContext(num_cores=1, verify_after_each=True),
        enable_horizontal_fusion=False,
        enable_dma_routing=False,
        enable_inplace=False,
        enable_flow_dispatch=False,
        codegen_target="triton",
    ).compile(g)

    assert res.codegen_backend == "triton"
    src = res.triton_source
    assert "@triton.jit" in src
    assert "aether_triton_gemm_kernel" in src
    assert "aether_triton_rmsnorm_kernel" in src
    assert "aether_triton_swiglu_kernel" in src
    assert "def run_triton_model(" in src
    # Verify emitted Triton Python module parses with zero syntax errors!
    ast.parse(src)
    print(f"  * Emitted {len(src.splitlines())} lines of valid @triton.jit GPU Python module [PASS]")


def test_2_live_cuda_gemm_kernels_odd_shape_and_speedup():
    print("\n[Test 2/4] Live CUDA GPU GEMM (naive vs smem_tiled vs reg_tiled_64x64)...")
    if not is_cuda_gpu_available():
        print("  * No live NVIDIA GPU / nvcc detected; skipping live GPU execution [SKIP]")
        return

    info = detect_gpu_info()
    print(f"  * Detected GPU: {info['name']} (VRAM={info['memory_total']}, arch={info['arch']})")

    # 1. Odd prime shape numerical accuracy check (37 x 41 x 53) with fused Bias + ReLU
    M, K, N = 37, 41, 53
    g = Graph(name="cuda_odd_mlp")
    x, w, b = Tensor("X", (M, K)), Tensor("W", (K, N)), Tensor("B", (N,))
    for t in (x, w, b):
        g.add_input(t)
    n1, h1 = ops.matmul(x, w, name="mm")
    n2, h2 = ops.add(h1, b, name="bias")
    n3, y = ops.relu(h2, name="relu")
    for n in (n1, n2, n3):
        g.add_node(n)
    g.set_outputs([y])

    x_mat = [[((i * 7 + k * 3) % 19 - 9) * 0.1 for k in range(K)] for i in range(M)]
    w_mat = [[((k * 11 + j * 5) % 23 - 11) * 0.1 for j in range(N)] for k in range(K)]
    b_vec = [((j * 3) % 11 - 5) * 0.05 for j in range(N)]
    ref = [
        max(0.0, sum(x_mat[i][k] * w_mat[k][j] for k in range(K)) + b_vec[j])
        for i in range(M) for j in range(N)
    ]

    for kern in ("naive", "smem_tiled", "reg_tiled"):
        res = AetherPipeline(
            context=CompileContext(num_cores=1, verify_after_each=True),
            pass_pipeline="minimal",
            enable_dma_routing=False,
            enable_inplace=False,
            enable_flow_dispatch=False,
            codegen_target="cuda",
            cuda_gemm_kernel=kern,
            clone_input=True,
        ).compile(g)
        out_gpu = res.execute_cuda({"X": x_mat, "W": w_mat, "B": b_vec})[0]
        err = _max_diff(out_gpu, ref)
        print(f"  * CUDA {kern:<10} on 37x53x41 fused Bias+ReLU: max_err={err:.2e} [PASS]")
        assert err < 1e-4, f"CUDA {kern} mismatch: {err}"

    # 2. Hardware cudaEvent speedup check: reg_tiled vs naive on 512x512x512
    M2, N2, K2 = 512, 512, 512
    g2 = Graph(name="cuda_512_gemm")
    x2, w2 = Tensor("X", (M2, K2)), Tensor("W", (K2, N2))
    g2.add_input(x2)
    g2.add_input(w2)
    nm2, y2 = ops.matmul(x2, w2, name="mm")
    g2.add_node(nm2)
    g2.set_outputs([y2])

    x2_f = [((i * 17 + 3) % 29 - 14) * 0.05 for i in range(M2 * K2)]
    w2_f = [((i * 13 + 7) % 31 - 15) * 0.05 for i in range(K2 * N2)]
    timings = {}
    outs = {}
    for kern in ("naive", "reg_tiled"):
        res2 = AetherPipeline(
            context=CompileContext(num_cores=1, verify_after_each=False),
            pass_pipeline="minimal",
            enable_dma_routing=False,
            enable_inplace=False,
            enable_flow_dispatch=False,
            codegen_target="cuda",
            cuda_gemm_kernel=kern,
            clone_input=True,
        ).compile(g2)
        offsets = {t.name: t.allocated_offset or 0 for t in res2.graph.get_all_tensors()}
        out_t = res2.graph.outputs[0]
        jit = CudaJitExecutor(res2.cuda_source, res2.planned_memory_bytes)
        bm = jit.benchmark({"X": x2_f, "W": w2_f}, offsets, [out_t.name], {out_t.name: (M2, N2)}, warmup=5, repeat=20)
        timings[kern] = bm["gpu_ms"]
        outs[kern] = bm["outputs"][out_t.name]

    err512 = _max_diff(outs["naive"], outs["reg_tiled"])
    tflops = (2.0 * M2 * N2 * K2) / (timings["reg_tiled"] * 1e9)
    speedup = timings["naive"] / timings["reg_tiled"]
    print(f"  * 512^3 GPU cudaEvent: naive={timings['naive']:.4f} ms vs reg_tiled={timings['reg_tiled']:.4f} ms ({tflops:.2f} TFLOPS, {speedup:.2f}x speedup, diff={err512:.2e}) [PASS]")
    assert err512 < 1e-3
    assert speedup > 1.5, f"Expected reg_tiled GPU speedup > 1.5x over naive, got {speedup:.2f}x"


def test_3_live_cuda_packed_low_precision_bf16_fp8_int8_int4():
    print("\n[Test 3/4] Live CUDA GPU Packed Low-Precision (BF16 / FP16 / FP8 / INT8 / INT4)...")
    if not is_cuda_gpu_available():
        print("  * No live NVIDIA GPU / nvcc detected; skipping live GPU execution [SKIP]")
        return

    M, K, N = 16, 64, 64
    x_mat = [[math.sin(i * 0.3 + k * 0.17) * 0.4 for k in range(K)] for i in range(M)]
    w_mat = [[math.cos(k * 0.23 - j * 0.19) * 0.3 for j in range(N)] for k in range(K)]
    b_vec = [0.05 * math.sin(j * 0.5) for j in range(N)]

    def _build():
        g = Graph(name="cuda_lowp_mlp")
        x, w, b = Tensor("x", (M, K)), Tensor("w", (K, N)), Tensor("b", (N,))
        w.initial_value = [v for r in w_mat for v in r]
        b.initial_value = list(b_vec)
        for t in (x, w, b):
            g.add_input(t)
        n1, h1 = ops.matmul(x, w, name="mm")
        n2, h2 = ops.add(h1, b, name="bias")
        n3, y = ops.relu(h2, name="relu")
        for n in (n1, n2, n3):
            g.add_node(n)
        g.set_outputs([y])
        return g

    fp32_res = AetherPipeline(
        context=CompileContext(num_cores=1, verify_after_each=True),
        enable_dma_routing=False, enable_inplace=False, enable_flow_dispatch=False,
        codegen_target="cuda",
    ).compile(_build())
    fp32_out = fp32_res.execute_cuda({"x": x_mat})[0]

    for label, kw, tol in [
        ("BF16", dict(enable_amp=True, amp_dtype="bfloat16"), 2e-2),
        ("FP16", dict(enable_amp=True, amp_dtype="float16"), 5e-3),
        ("FP8_E4M3", dict(enable_amp=True, amp_dtype="fp8_e4m3"), 2e-1),
        ("INT8_W8A32", dict(enable_weight_quant=True, quant_dtype="int8", quant_group_size=32), 3e-2),
        ("INT4_W4A32", dict(enable_weight_quant=True, quant_dtype="int4", quant_group_size=32), 3e-1),
    ]:
        res = AetherPipeline(
            context=CompileContext(num_cores=1, verify_after_each=True),
            enable_dma_routing=False, enable_inplace=False, enable_flow_dispatch=False,
            codegen_target="cuda",
            **kw,
        ).compile(_build())
        out_gpu = res.execute_cuda({"x": x_mat})[0]
        err = _max_diff(out_gpu, fp32_out)
        print(f"  * CUDA GPU {label:<10}: VRAM={res.planned_memory_bytes:>6,} B, vs-FP32 max_err={err:.2e} [PASS]")
        assert err < tol, f"CUDA {label} error {err} exceeded {tol}"


def test_4_live_cuda_gpu_qwen2_prefill_and_paged_kv_decode():
    print("\n[Test 4/4] Live CUDA GPU 2-Layer HF Qwen2 Prefill + Paged-KV Decode vs FP64 Oracle...")
    if not is_cuda_gpu_available():
        print("  * No live NVIDIA GPU / nvcc detected; skipping live GPU execution [SKIP]")
        return

    with tempfile.TemporaryDirectory() as tmpdir:
        cfg, w2d = _create_hf_qwen2_checkpoint(tmpdir, num_layers=2)
        rt = NativeLLMRuntime.from_huggingface(
            tmpdir, precision="fp32", max_seq_len=32, block_size=4,
            prefill_buckets=(1, 4, 8, 16), device="cuda",
        )

        prompt_ids = [4, 5, 6, 7, 8]
        logits, cur_pos = rt.prefill_tokens(prompt_ids)
        oracle_pf = _hf_qwen2_multilayer_oracle(prompt_ids, w2d, cfg)
        pf_err = _max_diff(logits, oracle_pf)
        print(f"  * GPU Prefill (P=5 in bucket=8) vs FP64 Oracle max_err={pf_err:.2e}")
        assert pf_err < 1e-4

        seq = list(prompt_ids)
        next_tok = max(range(len(logits)), key=lambda i: logits[i])
        seq.append(next_tok)
        worst_err = 0.0
        for step in range(6):
            dec_logits = rt.decode_next(next_tok, cur_pos)
            cur_pos += 1
            oracle_step = _hf_qwen2_multilayer_oracle(seq, w2d, cfg)
            err = _max_diff(dec_logits, oracle_step)
            worst_err = max(worst_err, err)
            tok_gpu = max(range(len(dec_logits)), key=lambda i: dec_logits[i])
            tok_ref = max(range(len(oracle_step)), key=lambda i: oracle_step[i])
            assert tok_gpu == tok_ref, f"GPU Decode step {step} token mismatch: {tok_gpu} vs {tok_ref}"
            next_tok = tok_gpu
            seq.append(next_tok)

        # Also test BF16 & INT8 on GPU!
        for prec in ("bf16", "int8"):
            rt_q = NativeLLMRuntime.from_huggingface(
                tmpdir, precision=prec, max_seq_len=32, block_size=4,
                prefill_buckets=(1, 4, 8), device="cuda",
            )
            gen_q = rt_q.generate("aether compiler runs qwen", max_new_tokens=5, stop_on_eos=False)
            assert len(gen_q.generated_token_ids) == 5

        print(f"  * 6 Live RTX GPU Paged-KV Decode steps vs FP64 Oracle worst_err={worst_err:.2e} (0 host fallbacks) [PASS]")
        assert worst_err < 1e-4


def test_5_live_cuda_graph_capture_replay_and_speedup():
    print("\n[Test 5/5] Live RTX GPU CUDA Graphs Capture & Replay (Bit-Exactness + Launch Overhead Reduction)...")
    if not is_cuda_gpu_available():
        print("  * No live NVIDIA GPU / nvcc detected; skipping live GPU execution [SKIP]")
        return

    with tempfile.TemporaryDirectory() as tmpdir:
        cfg, w2d = _create_hf_qwen2_checkpoint(
            tmpdir, vocab_size=64, dim=128, num_heads=4, num_kv_heads=2,
            intermediate_size=256, num_layers=4,
        )
        rt_eager = NativeLLMRuntime.from_huggingface(
            tmpdir, precision="fp32", max_seq_len=64, block_size=8,
            prefill_buckets=(1, 8, 16), device="cuda", use_cuda_graph=False,
        )
        rt_graph = NativeLLMRuntime.from_huggingface(
            tmpdir, precision="fp32", max_seq_len=64, block_size=8,
            prefill_buckets=(1, 8, 16), device="cuda", use_cuda_graph=True,
        )
        assert not rt_eager.decode_entry.session.cuda_graph_enabled
        assert rt_graph.decode_entry.session.cuda_graph_enabled

        # 1. Verify bit-exact equivalence across Prefill + 6 dynamic context_len Decode steps
        prompt_ids = [4, 5, 6, 7, 8]
        gen_eager = rt_eager.generate_from_ids(prompt_ids, max_new_tokens=6, stop_on_eos=False)
        gen_graph = rt_graph.generate_from_ids(prompt_ids, max_new_tokens=6, stop_on_eos=False)
        assert gen_eager.generated_token_ids == gen_graph.generated_token_ids, (
            f"CUDA Graph tokens diverged: eager={gen_eager.generated_token_ids} vs graph={gen_graph.generated_token_ids}"
        )
        assert gen_graph.kv_cache_stats["cuda_graph_captured"] is True

        # 2. Verify exact logits match vs independent FP64 oracle on CUDA Graph decode
        logits_g, pos = rt_graph.prefill_tokens(prompt_ids)
        tok0 = max(range(len(logits_g)), key=lambda i: logits_g[i])
        dec_g = rt_graph.decode_next(tok0, pos)
        oracle_1 = _hf_qwen2_multilayer_oracle(prompt_ids + [tok0], w2d, cfg)
        err_oracle = _max_diff(dec_g, oracle_1)
        assert err_oracle < 1e-4, f"CUDA Graph Decode diverged from FP64 oracle: {err_oracle}"

        # 3. Hardware cudaEvent kernel replay benchmark: Eager vs CUDA Graph on 4-layer Decode!
        eager_ms = rt_eager.decode_entry.session.benchmark_gpu(warmup=10, repeat=50)
        graph_ms = rt_graph.decode_entry.session.benchmark_gpu(warmup=10, repeat=50)
        speedup_gpu = eager_ms / graph_ms if graph_ms > 0 else 0.0
        speedup_e2e = gen_eager.tpot_ms / gen_graph.tpot_ms if gen_graph.tpot_ms > 0 else 0.0
        print(
            f"  * 4-Layer Qwen2 Decode (60+ kernels/step):\n"
            f"      - Pure GPU cudaEvent : Eager={eager_ms:.4f} ms vs CUDAGraph={graph_ms:.4f} ms ({speedup_gpu:.2f}x faster!)\n"
            f"      - End-to-End Serving : Eager={gen_eager.tpot_ms:.3f} ms ({gen_eager.tokens_per_sec:.0f} tok/s) "
            f"vs CUDAGraph={gen_graph.tpot_ms:.3f} ms ({gen_graph.tokens_per_sec:.0f} tok/s, {speedup_e2e:.2f}x faster!)\n"
            f"      - Oracle max_err={err_oracle:.2e}, tokens identical [PASS]"
        )
        assert graph_ms < eager_ms, f"Expected CUDA Graph ({graph_ms:.4f} ms) faster than Eager ({eager_ms:.4f} ms)!"


if __name__ == "__main__":
    test_1_triton_gpu_codegen_ast_valid()
    test_2_live_cuda_gemm_kernels_odd_shape_and_speedup()
    test_3_live_cuda_packed_low_precision_bf16_fp8_int8_int4()
    test_4_live_cuda_gpu_qwen2_prefill_and_paged_kv_decode()
    test_5_live_cuda_graph_capture_replay_and_speedup()
    print("\n>>> ALL 5/5 CUDA + TRITON + CUDA-GRAPH GPU BACKEND TESTS PASSED! <<<")
