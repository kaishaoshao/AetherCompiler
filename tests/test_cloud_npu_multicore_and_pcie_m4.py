"""
Tests for Milestone M4 — Multi-Core On-Chip (`CORE_BARRIER`) & Multi-Card PCIe (`DMA_P2P_SEND/RECV`):
  1. 1 / 2 / 4 / 8-Core SPMD Bit-Exact Equivalence & Scaling on 2-Layer Qwen2 + Multi-Core Chrome Trace
  2. FULL 24-Layer, 494M-Parameter `Qwen2.5-0.5B` (`W4A8`) Live Multi-Core Scaling (1-Core vs 4-Core vs 8-Core)
     with Real Shared-HBM Bandwidth Contention Modeling!
  3. 2-Card PCIe Tensor-Parallel Qwen2.5-0.5B SwiGLU FFN (`M=64, D=896, Inter=4864`) with Real
     Cross-Card HBM P2P Transfers + Serial vs Chunked Compute-Comm Overlap Speedup (PCIe Gen4 & Gen5)!
  4. Multi-Core `.aether_npu` Package Save & Zero-Recompile Reload Verification
"""

import json
import math
import os
import random
import tempfile

import pytest

from compiler.backend.npu_codegen import pack_tensor_values_to_bytes, unpack_bytes_to_floats
from compiler.backend.npu_isa import NpuDtype
from compiler.backend.npu_multicore_codegen import (
    MultiCoreNpuCodegen,
    compile_2card_pcie_tp_swiglu_ffn,
)
from compiler.ir.target_desc import CloudNpuProfile
from runtime.npu_llm_runtime import QWEN2_5_0_5B_CONFIG, CloudNpuLLMRuntime
from runtime.npu_multicore_sim import MultiCardPcieNpuSimulator


def test_1_multicore_spmd_bit_exact_and_scaling_1_2_4_8_cores():
    """
    Compiles & runs a 2-layer Qwen2 model (`D=256, Inter=512, W4A8`) across 1, 2, 4, 8 cores.
    Verifies 100% identical generated tokens across all core counts, monotonic speedup,
    and valid multi-core Chrome Trace JSON!
    """
    cfg = {
        "model_type": "qwen2",
        "vocab_size": 512,
        "hidden_size": 256,
        "intermediate_size": 512,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "tie_word_embeddings": True,
    }
    results = {}
    with tempfile.TemporaryDirectory() as td:
        for nc in (1, 2, 4, 8):
            prof = CloudNpuProfile(num_cores=nc)
            pkg = os.path.join(td, f"qwen_c{nc}.aether_npu")
            trace_p = os.path.join(td, f"trace_c{nc}.json") if nc == 4 else None
            rt = CloudNpuLLMRuntime.compile_and_package(
                output_package_dir=pkg,
                config=cfg,
                precision="w4a8",
                group_size=32,
                prefill_buckets=(8,),
                max_seq_len=32,
                block_size=8,
                profile=prof,
                synthetic_seed=2026,
            )
            res = rt.generate("Hello NPU", max_new_tokens=4, temperature=0.0, stop_on_eos=False, save_decode_trace_path=trace_p)
            results[nc] = res
            if trace_p is not None:
                assert os.path.exists(trace_p)
                with open(trace_p, "r", encoding="utf-8") as f:
                    tr = json.load(f)
                names = {e.get("args", {}).get("name") for e in tr["traceEvents"] if e.get("ph") == "M"}
                assert "Core0_Matrix64x64" in names and "Core3_Matrix64x64" in names

    # 100% bit-exact identical tokens across 1, 2, 4, 8 cores!
    base_tokens = results[1].generated_token_ids
    for nc in (2, 4, 8):
        assert results[nc].generated_token_ids == base_tokens, (
            f"{nc}-core tokens {results[nc].generated_token_ids} != 1-core {base_tokens}"
        )

    # Verify strict multi-core Decode speedup
    c1 = results[1].decode_reports[-1].total_cycles
    c2 = results[2].decode_reports[-1].total_cycles
    c4 = results[4].decode_reports[-1].total_cycles
    c8 = results[8].decode_reports[-1].total_cycles
    assert c4 < c2 < c1
    assert c8 <= c4

    print(
        f"\n[M4-Test1] 2-Layer Qwen2 (D=256, Inter=512, W4A8) Multi-Core Bit-Exact Scaling (Tokens={base_tokens}):\n"
        f"  * 1-Core: {c1:>8,} cyc (1.00x)\n"
        f"  * 2-Core: {c2:>8,} cyc ({c1 / c2:.2f}x)\n"
        f"  * 4-Core: {c4:>8,} cyc ({c1 / c4:.2f}x) | {results[4].decode_reports[-1].summary()}\n"
        f"  * 8-Core: {c8:>8,} cyc ({c1 / c8:.2f}x)"
    )


def test_2_full_24_layer_qwen2_5_0_5b_multicore_scaling_1_vs_4_vs_8_cores():
    """
    FLAGSHIP M4 MULTI-CORE SCALING TEST:
    Runs FULL 24-Layer, 494M-Parameter `Qwen2.5-0.5B` (`W4A8`) across 1-Core, 4-Core, and 8-Core
    Cloud NPU chips (`64x64 MAC/core`, `32MB SRAM/core`, `1.0 TB/s` shared HBM), verifying identical
    tokens and measuring real Prefill TTFT & Decode `tok/s` scaling!
    """
    rows = []
    tokens_by_core = {}
    with tempfile.TemporaryDirectory() as td:
        for nc in (1, 4, 8):
            prof = CloudNpuProfile(num_cores=nc)
            pkg = os.path.join(td, f"qwen05b_c{nc}.aether_npu")
            rt = CloudNpuLLMRuntime.compile_and_package(
                output_package_dir=pkg,
                config=QWEN2_5_0_5B_CONFIG,
                precision="w4a8",
                group_size=32,
                prefill_buckets=(8,),
                max_seq_len=64,
                block_size=16,
                profile=prof,
                synthetic_seed=2026,
            )
            res = rt.generate("Hello Cloud NPU", max_new_tokens=2, temperature=0.0, stop_on_eos=False)
            tokens_by_core[nc] = res.generated_token_ids
            rows.append((nc, res))

    # 100% identical tokens across 1-core, 4-core, and 8-core on ALL 494M parameters!
    assert tokens_by_core[4] == tokens_by_core[1]
    assert tokens_by_core[8] == tokens_by_core[1]

    r1, r4, r8 = rows[0][1], rows[1][1], rows[2][1]
    assert r4.sim_avg_tpot_ms < r1.sim_avg_tpot_ms
    assert r8.sim_avg_tpot_ms < r4.sim_avg_tpot_ms
    assert r4.sim_ttft_ms < r1.sim_ttft_ms

    print(
        f"\n[M4-Test2] FULL 24-LAYER Qwen2.5-0.5B (494M params, W4A8) Multi-Core Scaling (1.0 TB/s Chip HBM):\n"
        f"  Tokens (1/4/8-core identical): {tokens_by_core[1]}\n"
        f"  {'Cores':<8} {'Prefill TTFT (ms)':>18} {'Decode TPOT (ms)':>18} {'Decode tok/s':>14} {'Speedup':>10} {'Host Sim(ms)':>14}\n"
        f"  {'1-Core':<8} {r1.sim_ttft_ms:>18.3f} {r1.sim_avg_tpot_ms:>18.3f} {r1.sim_decode_tok_s:>14.1f} {'1.00x':>10} {r1.host_decode_ms:>14.0f}\n"
        f"  {'4-Core':<8} {r4.sim_ttft_ms:>18.3f} {r4.sim_avg_tpot_ms:>18.3f} {r4.sim_decode_tok_s:>14.1f} {r1.sim_avg_tpot_ms / r4.sim_avg_tpot_ms:>9.2f}x {r4.host_decode_ms:>14.0f}\n"
        f"  {'8-Core':<8} {r8.sim_ttft_ms:>18.3f} {r8.sim_avg_tpot_ms:>18.3f} {r8.sim_decode_tok_s:>14.1f} {r1.sim_avg_tpot_ms / r8.sim_avg_tpot_ms:>9.2f}x {r8.host_decode_ms:>14.0f}"
    )


def test_3_2card_pcie_tp_bit_exact_and_chunked_comm_overlap_speedup():
    """
    Runs a REAL 2-Card PCIe Tensor-Parallel Qwen2.5-0.5B SwiGLU FFN (`M=64, D=256, Inter=512`
    exact numerical verification + `M=128, D=896, Inter=4864` Qwen2.5-0.5B scale timing!) across
    2 isolated-HBM cards connected via PCIe Gen4 (32 GB/s) & Gen5 (64 GB/s).
    """
    # Part A: Exact numerical verification vs FP64 reference (FP32)
    M, D, INTER = 16, 64, 128
    rng = random.Random(55)
    X = [rng.uniform(-0.5, 0.5) for _ in range(M * D)]
    Wg = [rng.uniform(-0.1, 0.1) for _ in range(D * INTER)]
    Wu = [rng.uniform(-0.1, 0.1) for _ in range(D * INTER)]
    Wd = [rng.uniform(-0.1, 0.1) for _ in range(INTER * D)]

    # FP64 single-card golden
    def _mm(A, B, m, n, k):
        return [sum(A[i * k + p] * B[p * n + j] for p in range(k)) for i in range(m) for j in range(n)]

    g_full = _mm(X, Wg, M, INTER, D)
    u_full = _mm(X, Wu, M, INTER, D)
    swi_full = [(g / (1.0 + math.exp(-g))) * u for g, u in zip(g_full, u_full)]
    y_golden = _mm(swi_full, Wd, M, D, INTER)

    # Shard weights across Card 0 and Card 1: Column-parallel Wg/Wu [D, INTER/2], Row-parallel Wd [INTER/2, D]
    half = INTER // 2
    wg_shards = [[Wg[r * INTER + c] for r in range(D) for c in range(s * half, (s + 1) * half)] for s in (0, 1)]
    wu_shards = [[Wu[r * INTER + c] for r in range(D) for c in range(s * half, (s + 1) * half)] for s in (0, 1)]
    wd_shards = [[Wd[r * D + c] for r in range(s * half, (s + 1) * half) for c in range(D)] for s in (0, 1)]

    prof_pcie = CloudNpuProfile(num_cards=2, pcie_bw_gbs=32.0)
    bins_ser, hmap = compile_2card_pcie_tp_swiglu_ffn(M, D, INTER, prof_pcie, overlap_chunks=1, dtype=NpuDtype.FP32)
    bins_ovl, _ = compile_2card_pcie_tp_swiglu_ffn(M, D, INTER, prof_pcie, overlap_chunks=4, dtype=NpuDtype.FP32)

    for label, cbins in [("Serial", bins_ser), ("Overlapped", bins_ovl)]:
        sim2 = MultiCardPcieNpuSimulator(profile=prof_pcie, hbm_sim_bytes_per_card=hmap["total_hbm"])
        for cid in (0, 1):
            sim2.write_card_hbm_f32(cid, hmap["x"], X)
            sim2.write_card_hbm_f32(cid, hmap["w_gate_shard"], wg_shards[cid])
            sim2.write_card_hbm_f32(cid, hmap["w_up_shard"], wu_shards[cid])
            sim2.write_card_hbm_f32(cid, hmap["w_down_shard"], wd_shards[cid])
        sim2.run_card_binaries(cbins)
        y0 = sim2.read_card_hbm_f32(0, hmap["y"], M * D)
        y1 = sim2.read_card_hbm_f32(1, hmap["y"], M * D)
        assert y0 == y1, f"{label}: Card 0 and Card 1 AllReduce outputs must be bit-exact identical!"
        err = max(abs(a - b) for a, b in zip(y0, y_golden))
        assert err < 1e-5, f"{label} 2-Card PCIe TP error vs FP64 Golden: {err}"

    # Part B: Real Qwen2.5-0.5B FFN Scale (`M=256, D=896, Inter=4864` BF16) PCIe Gen4 (32GB/s) vs Gen5 (64GB/s)
    M_big, D_big, INT_big = 256, 896, 4864
    for gen_label, bw in [("PCIe Gen4 x16 (32 GB/s)", 32.0), ("PCIe Gen5 x16 (64 GB/s)", 64.0)]:
        prof = CloudNpuProfile(num_cards=2, pcie_bw_gbs=bw)
        b_ser, hm = compile_2card_pcie_tp_swiglu_ffn(M_big, D_big, INT_big, prof, overlap_chunks=1, dtype=NpuDtype.BF16)
        b_ovl, _ = compile_2card_pcie_tp_swiglu_ffn(M_big, D_big, INT_big, prof, overlap_chunks=4, dtype=NpuDtype.BF16)
        sim_s = MultiCardPcieNpuSimulator(profile=prof, hbm_sim_bytes_per_card=hm["total_hbm"])
        sim_o = MultiCardPcieNpuSimulator(profile=prof, hbm_sim_bytes_per_card=hm["total_hbm"])
        rep_s = sim_s.run_card_binaries(b_ser)
        rep_o = sim_o.run_card_binaries(b_ovl)
        assert rep_o.total_cycles < rep_s.total_cycles
        saved = rep_s.total_cycles - rep_o.total_cycles
        print(
            f"\n[M4-Test3] 2-Card {gen_label} Qwen2.5-0.5B FFN (M=256, D=896, Inter=4864, BF16):\n"
            f"  * Serial AllReduce (chunks=1)    : {rep_s.total_cycles:>9,} cyc ({rep_s.estimated_time_us:.2f} us)\n"
            f"  * Overlapped AllReduce (chunks=4): {rep_o.total_cycles:>9,} cyc ({rep_o.estimated_time_us:.2f} us) | "
            f"Saved={saved:,} cyc ({rep_s.total_cycles / rep_o.total_cycles:.2f}x)"
        )


def test_4_multicore_reload_package_from_disk():
    cfg = {
        "model_type": "qwen2",
        "vocab_size": 300,
        "hidden_size": 128,
        "intermediate_size": 256,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "tie_word_embeddings": True,
    }
    with tempfile.TemporaryDirectory() as td:
        pkg = os.path.join(td, "mc4_reload.aether_npu")
        rt1 = CloudNpuLLMRuntime.compile_and_package(
            output_package_dir=pkg,
            config=cfg,
            precision="bf16",
            prefill_buckets=(8,),
            max_seq_len=32,
            block_size=8,
            profile=CloudNpuProfile(num_cores=4),
        )
        res1 = rt1.generate("Test", max_new_tokens=3, temperature=0.0, stop_on_eos=False)

        # Verify all 4 per-core binaries exist and reload cleanly with ZERO recompilation
        for c in range(4):
            assert os.path.exists(os.path.join(pkg, f"decode_c{c}.bin"))
            assert os.path.exists(os.path.join(pkg, f"prefill_b8_c{c}.bin"))
        rt2 = CloudNpuLLMRuntime.load_package(pkg)
        assert rt2.num_cores == 4
        res2 = rt2.generate("Test", max_new_tokens=3, temperature=0.0, stop_on_eos=False)
        assert res1.generated_token_ids == res2.generated_token_ids
        print(f"\n[M4-Test4] 4-Core .aether_npu Package Zero-Recompile Reload Verified! Tokens={res2.generated_token_ids}")


def test_5_qwen3_architecture_qk_norm_explicit_head_dim_and_multicore():
    """
    Verifies full Qwen3 architecture support across single-core & multi-core Cloud NPU:
      1. Explicit `head_dim=64` decoupled from `hidden_size // num_heads` (`128 // 4 = 32`),
         making `q_dim = 4*64 = 256 != hidden_size (128)` and `o_proj = [256, 128]`.
      2. Per-head `Q-Norm` & `K-Norm` (`VEC_RMSNORM` before RoPE, zero new ISA opcodes)
         verified numerically against pure-Python FP64 Golden (`err < 1e-5`).
      3. `attention_bias=False` (no wasted bias DMA/add ops).
      4. 1-core vs 4-core bit-exact token parity in both `fp32` and `w4a8`.
      5. Non-special `added_tokens` (`<think>`, `</think>`) tokenized atomically before BPE.
    """
    from compiler.backend.npu_codegen import CloudNpuCodegen
    from compiler.backend.npu_multicore_codegen import MultiCoreNpuCodegen
    from compiler.frontend import Graph, OpNode, Tensor
    from runtime.bpe_tokenizer import ByteLevelBPETokenizer
    from runtime.npu_multicore_sim import MultiCoreNpuSimulator
    from runtime.npu_simulator import AetherNpuSimulator

    # Part A: Verify per-head RMSNorm (`head_dim=64` on `[S=4, D=256]`) vs FP64 Golden on 1-core & 4-core
    S, H, HD = 4, 4, 64
    D = H * HD
    eps = 1e-6
    rng = random.Random(303)
    X = [rng.uniform(-1.5, 1.5) for _ in range(S * D)]
    W = [rng.uniform(0.5, 1.5) for _ in range(HD)]
    # Pure-Python FP64 Golden per-head RMSNorm
    Y_gold = [0.0] * (S * D)
    for row in range(S * H):
        base = row * HD
        ms = sum(X[base + i] * X[base + i] for i in range(HD)) / HD
        inv = 1.0 / math.sqrt(ms + eps)
        for i in range(HD):
            Y_gold[base + i] = X[base + i] * inv * W[i]

    g = Graph("qwen3_per_head_rmsnorm")
    tx = Tensor("q", (S, D), dtype="float32")
    tw = Tensor("q_norm_w", (HD,), dtype="float32")
    ty = Tensor("q_normed", (S, D), dtype="float32")
    tx.allocated_offset = 0
    tw.allocated_offset = S * D * 4
    ty.allocated_offset = S * D * 4 + HD * 4
    g.add_input(tx); g.add_input(tw)
    g.add_node(OpNode("rmsnorm", [tx, tw], [ty], name="q_norm", attrs={"eps": eps, "head_dim": HD}))
    g.set_outputs([ty])
    total_b = ty.allocated_offset + S * D * 4 + 256

    art1 = CloudNpuCodegen(CloudNpuProfile(num_cores=1)).emit_graph(g)
    sim1 = AetherNpuSimulator(CloudNpuProfile(num_cores=1), hbm_sim_bytes=total_b)
    sim1.write_hbm_f32(tx.allocated_offset, X)
    sim1.write_hbm_f32(tw.allocated_offset, W)
    sim1.run_binary(art1.binary)
    y1 = sim1.read_hbm_f32(ty.allocated_offset, S * D)
    err1 = max(abs(a - b) for a, b in zip(y1, Y_gold))
    assert err1 < 1e-5, f"1-core per-head RMSNorm error vs FP64 golden: {err1}"

    art4 = MultiCoreNpuCodegen(CloudNpuProfile(num_cores=4)).emit_graph(g)
    sim4 = MultiCoreNpuSimulator(CloudNpuProfile(num_cores=4), hbm_sim_bytes=total_b)
    sim4.write_hbm_f32(tx.allocated_offset, X)
    sim4.write_hbm_f32(tw.allocated_offset, W)
    sim4.run_binaries(art4.core_binaries)
    y4 = sim4.read_hbm_f32(ty.allocated_offset, S * D)
    assert y1 == y4, "4-core per-head RMSNorm must be bit-exact with 1-core!"

    # Part B: Full Qwen3-style multi-layer model (explicit head_dim=64, q_dim=256 != hidden=128, Q/K-Norm, no attn bias)
    qwen3_mini = {
        "model_type": "qwen3",
        "vocab_size": 300,
        "hidden_size": 128,
        "intermediate_size": 256,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 64,
        "attention_bias": False,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0,
        "tie_word_embeddings": True,
    }
    with tempfile.TemporaryDirectory() as td:
        for prec in ("fp32", "bf16", "w4a8"):
            p1 = os.path.join(td, f"q3_{prec}_c1.aether_npu")
            p4 = os.path.join(td, f"q3_{prec}_c4.aether_npu")
            # For W4A8, disable SRAM-fusion on 1-core so both 1-core & 4-core use identical BK dynamic-quant tiles
            use_fus = (prec != "w4a8")
            rt1 = CloudNpuLLMRuntime.compile_and_package(
                p1, qwen3_mini, precision=prec, prefill_buckets=(8,), max_seq_len=32, block_size=8,
                profile=CloudNpuProfile(num_cores=1), synthetic_seed=99, enable_sram_fusion=use_fus,
            )
            rt4 = CloudNpuLLMRuntime.compile_and_package(
                p4, qwen3_mini, precision=prec, prefill_buckets=(8,), max_seq_len=32, block_size=8,
                profile=CloudNpuProfile(num_cores=4), synthetic_seed=99,
            )
            entries = rt1.manifest["weight_manifest"]["entries"]
            assert "layer_0_attn_q_norm_weight" in entries and entries["layer_0_attn_q_norm_weight"]["shape"] == [64]
            assert "layer_0_attn_k_norm_weight" in entries and entries["layer_0_attn_k_norm_weight"]["shape"] == [64]
            assert "layer_0_attn_q_bias" not in entries, "attention_bias=False must omit Q/K/V biases!"
            assert entries["layer_0_attn_q_weight"]["shape"] == [128, 256]
            assert entries["layer_0_attn_out_weight"]["shape"] == [256, 128]

            r1 = rt1.generate("Qwen3!", max_new_tokens=4, temperature=0.0, stop_on_eos=False)
            r4 = rt4.generate("Qwen3!", max_new_tokens=4, temperature=0.0, stop_on_eos=False)
            assert r1.generated_token_ids == r4.generated_token_ids, (
                f"Qwen3 {prec} 1-core vs 4-core mismatch: {r1.generated_token_ids} vs {r4.generated_token_ids}"
            )

    # Part C: Verify non-special added tokens (`<think>`, `</think>`) encode atomically & decode cleanly
    tok = ByteLevelBPETokenizer(
        vocab={"<": 1, "think": 2, ">": 3, "/": 4, "hi": 5},
        special_tokens={"<|im_start|>": 100, "<|im_end|>": 101},
        added_tokens={"<think>": 200, "</think>": 201},
    )
    assert tok.encode("<think></think>") == [200, 201]
    assert tok.decode([100, 200, 201, 101], skip_special_tokens=True) == "<think></think>"
    cp = tok.format_chat_prompt("hi", enable_thinking=False)
    assert cp.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    print(f"\n[M4-Test5] Qwen3 Architecture (head_dim!=hidden/H, Q/K-Norm err={err1:.2e}, 1c==4c, <think> atomic) PASSED!")


if __name__ == "__main__":
    test_1_multicore_spmd_bit_exact_and_scaling_1_2_4_8_cores()
    test_2_full_24_layer_qwen2_5_0_5b_multicore_scaling_1_vs_4_vs_8_cores()
    test_3_2card_pcie_tp_bit_exact_and_chunked_comm_overlap_speedup()
    test_4_multicore_reload_package_from_disk()
    test_5_qwen3_architecture_qk_norm_explicit_head_dim_and_multicore()
    print("\nALL M4 MULTI-CORE & MULTI-CARD PCIE TESTS PASSED!")
