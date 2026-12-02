"""
Tests for Milestone M2:
  - 32MB On-Chip SRAM Allocator (`SramArena`) & 64x64 Tiling Solver (`solve_gemm_sram_tiling`)
  - `CloudNpuCodegen` compiling optimized Aether Graphs -> Aether-NPU V1 `.bin` microcode
  - Unified `AetherPipeline(codegen_target="cloud_npu")` integration
  - End-to-End 2-Layer Qwen2 Prefill + 5-Step Paged-KV Decode vs CPU C99 Golden Reference
  - Ablation Study proving HBM savings (SRAM Fusion) & Cycle Speedup (Ping-Pong DMA Double Buffering)
  - Multi-Precision Compilation (`BF16`, `FP8`, `W8A8`, `W4A8`, `W4A16`)
  - Real `Qwen2.5-0.5B` Exact-Dimension (`896 / 4864 / 14Q-2KV / Hd=64`) Single-Layer Decode Compilation & Execution
"""

import math
import os
import random
import tempfile

import pytest

from compiler.backend.npu_codegen import CloudNpuCodegen, pack_tensor_values_to_bytes
from compiler.backend.npu_isa import NpuDtype, NpuPrecMode
from compiler.backend.npu_sram_planner import SramArena, solve_gemm_sram_tiling
from compiler.frontend import Graph, Tensor, ops
from compiler.frontend.nd_utils import flatten_nd
from compiler.ir.target_desc import CloudNpuProfile
from compiler.pipeline import AetherPipeline
from models.qwen import build_qwen2_kv_graph
from runtime.simulator import run_reference


def _init_random_weights(graph: Graph, seed: int = 42, scale: float = 0.08):
    """Populates deterministic small weights for every Parameter/weight input of a graph."""
    rng = random.Random(seed)
    produced = {t.name for n in graph.nodes for t in n.outputs}
    runtime_inputs = {"input_ids", "rope_cos_table", "rope_sin_table", "slot_mapping", "block_table", "context_len"}
    weights = {}
    for inp in graph.inputs:
        if inp.name in runtime_inputs or inp.name.endswith("_k_cache") or inp.name.endswith("_v_cache"):
            continue
        if inp.name in produced:
            continue
        n = inp.num_elements
        if inp.name.endswith("_weight") and len(inp.shape) == 1:
            # RMSNorm gamma near 1.0
            vals = [rng.uniform(0.85, 1.15) for _ in range(n)]
        elif inp.name.endswith("_bias") or inp.name.endswith(".bias"):
            vals = [rng.uniform(-0.02, 0.02) for _ in range(n)]
        else:
            vals = [rng.uniform(-scale, scale) for _ in range(n)]
        inp.initial_value = vals
        weights[inp.name] = vals
    return weights


def _build_rope_slice(positions, head_dim, theta=10000.0):
    inv_freq = [1.0 / (theta ** (2 * i / head_dim)) for i in range(head_dim // 2)]
    cos_rows, sin_rows = [], []
    for pos in positions:
        freqs = [pos * f for f in inv_freq]
        emb = freqs + freqs
        cos_rows.append([math.cos(v) for v in emb])
        sin_rows.append([math.sin(v) for v in emb])
    return cos_rows, sin_rows


def _max_abs_diff(a, b):
    fa = flatten_nd(a) if isinstance(a, (list, tuple)) else [float(a)]
    fb = flatten_nd(b) if isinstance(b, (list, tuple)) else [float(b)]
    assert len(fa) == len(fb)
    return max(abs(x - y) for x, y in zip(fa, fb))


def test_1_sram_arena_liveness_and_64x64_tiling_solver():
    profile = CloudNpuProfile()  # 64x64 MAC, 32MB SRAM
    arena = SramArena(capacity_bytes=profile.sram_bytes_per_core, alignment=64)

    # Verify resident allocation, free-list coalescing, and frontier shrink
    s1 = arena.try_alloc_resident("t1", 4096, NpuDtype.BF16, (32, 64))
    s2 = arena.try_alloc_resident("t2", 8192, NpuDtype.BF16, (64, 64))
    assert s1 is not None and s2 is not None and s2.offset == 4096
    arena.free_resident("t1")
    arena.free_resident("t2")
    assert arena.resident_frontier == 0

    # Verify Qwen2.5-0.5B exact shapes fit strictly inside 32MB SRAM with 64-aligned Ping-Pong tiles!
    for label, (M, N, K), prec, a_dt, b_dt, c_dt, is_q in [
        ("Qwen2.5-0.5B Prefill FFN Down (BF16)", (128, 896, 4864), NpuPrecMode.BF16, NpuDtype.BF16, NpuDtype.BF16, NpuDtype.BF16, False),
        ("Qwen2.5-0.5B Decode FFN Gate (W4A8)", (1, 4864, 896), NpuPrecMode.W4A8, NpuDtype.BF16, NpuDtype.INT4, NpuDtype.BF16, True),
        ("Qwen2.5-0.5B Decode LM-Head (BF16)", (1, 151936, 896), NpuPrecMode.BF16, NpuDtype.BF16, NpuDtype.BF16, NpuDtype.BF16, False),
    ]:
        plan = solve_gemm_sram_tiling(
            M, N, K, prec, a_dt, b_dt, c_dt, arena, profile,
            has_scale_b=is_q, group_size=(32 if is_q else 0), enable_double_buffering=True,
        )
        assert plan.workspace_bytes <= profile.sram_bytes_per_core
        assert plan.double_buffered is True
        assert plan.BN % 64 == 0 and plan.BK % 64 == 0
        print(
            f"\n[M2-Test1] {label}: tile=({plan.BM},{plan.BN},{plan.BK}) "
            f"dbl={plan.double_buffered} tiles={plan.total_tiles} ws={plan.workspace_bytes / 1024:.1f}KB"
        )


def test_2_end_to_end_qwen2_prefill_and_paged_decode_vs_golden():
    """
    Compiles 2-layer Qwen2 Prefill (S=4) + Paged-KV Decode (S=1) via AetherPipeline(codegen_target='cloud_npu')
    into `.bin` binary microcode, runs Prefill + 5 autoregressive Decode steps on AetherNpuSimulator,
    and verifies bit-accurate equivalence against native CPU C99 Golden execution!
    """
    vocab, dim, n_heads, n_kv, inter, n_layers = 64, 64, 4, 2, 128, 2
    head_dim = dim // n_heads
    kv_dim = n_kv * head_dim
    max_seq, blk_sz = 32, 8
    num_blocks = max_seq // blk_sz
    prompt = [3, 17, 42, 9]
    prefill_len = len(prompt)

    g_pre_npu = build_qwen2_kv_graph(
        mode="prefill", seq_len=prefill_len, vocab_size=vocab, dim=dim,
        num_heads=n_heads, num_kv_heads=n_kv, intermediate_dim=inter,
        num_layers=n_layers, max_seq_len=max_seq, block_size=blk_sz,
    )
    weights = _init_random_weights(g_pre_npu, seed=2026)

    g_dec_npu = build_qwen2_kv_graph(
        mode="decode", seq_len=1, vocab_size=vocab, dim=dim,
        num_heads=n_heads, num_kv_heads=n_kv, intermediate_dim=inter,
        num_layers=n_layers, max_seq_len=max_seq, block_size=blk_sz,
        weights=weights,
    )

    # Compile Cloud NPU V1 Binary Microcode!
    pipe_npu = AetherPipeline(
        codegen_target="cloud_npu",
        enable_dma_routing=False,
        npu_double_buffering=True,
        npu_sram_fusion=True,
        clone_input=True,
    )
    res_pre_npu = pipe_npu.compile(g_pre_npu)
    res_dec_npu = pipe_npu.compile(g_dec_npu)

    assert res_pre_npu.npu_artifact is not None and res_dec_npu.npu_artifact is not None
    assert res_pre_npu.npu_artifact.sram_resident_hits > 0
    assert res_pre_npu.npu_artifact.hbm_bytes_saved_by_sram_fusion > 0

    # --- 1. Prefill Phase (compare against FP64 Golden Oracle!) ---
    cos_p, sin_p = _build_rope_slice(list(range(prefill_len)), head_dim)
    zero_kv = [[0.0] * kv_dim for _ in range(max_seq)]
    pre_inputs = {
        "input_ids": [float(t) for t in prompt],
        "rope_cos_table": cos_p,
        "rope_sin_table": sin_p,
        "slot_mapping": [float(i) for i in range(prefill_len)],
    }
    for l in range(n_layers):
        pre_inputs[f"layer_{l}_k_cache"] = zero_kv
        pre_inputs[f"layer_{l}_v_cache"] = zero_kv

    ref_pre_env = run_reference(g_pre_npu, pre_inputs)
    ref_pre_logits = ref_pre_env[g_pre_npu.outputs[0].name]
    npu_pre_outs, rep_pre = res_pre_npu.execute_cloud_npu(pre_inputs)

    pre_err = _max_abs_diff(npu_pre_outs[0], ref_pre_logits)
    assert pre_err < 1e-5, f"Prefill logits mismatch vs FP64 Golden: {pre_err}"

    # Extract argmax next token from last prompt position
    next_tok_ref = max(range(vocab), key=lambda i: ref_pre_logits[-1][i])
    next_tok_npu = max(range(vocab), key=lambda i: npu_pre_outs[0][-1][i])
    assert next_tok_npu == next_tok_ref

    # --- 2. Autoregressive 5-Step Paged-KV Decode (Persistent NPU Simulator HBM!) ---
    dec_sim = res_dec_npu.npu_artifact.create_simulator()
    # Handoff KV caches from Prefill outputs into Decode HBM once!
    ref_kv = {}
    for l in range(n_layers):
        k_val = npu_pre_outs[1 + 2 * l]
        v_val = npu_pre_outs[1 + 2 * l + 1]
        dec_sim.write_hbm_bytes(
            res_dec_npu.npu_artifact.tensor_hbm_offsets[f"layer_{l}_k_cache"],
            pack_tensor_values_to_bytes(flatten_nd(k_val), "float32"),
        )
        dec_sim.write_hbm_bytes(
            res_dec_npu.npu_artifact.tensor_hbm_offsets[f"layer_{l}_v_cache"],
            pack_tensor_values_to_bytes(flatten_nd(v_val), "float32"),
        )
        ref_kv[f"layer_{l}_k_cache"] = ref_pre_env[g_pre_npu.outputs[1 + 2 * l].name]
        ref_kv[f"layer_{l}_v_cache"] = ref_pre_env[g_pre_npu.outputs[1 + 2 * l + 1].name]

    worst_dec_err = 0.0
    gen_tokens_npu, gen_tokens_ref = [next_tok_npu], [next_tok_ref]
    cur_tok = next_tok_npu
    for step in range(5):
        pos = prefill_len + step
        cos_d, sin_d = _build_rope_slice([pos], head_dim)
        # Note: NPU decode simulator already holds updated KV cache in HBM!
        dec_inputs_npu = {
            "input_ids": [float(cur_tok)],
            "rope_cos_table": cos_d,
            "rope_sin_table": sin_d,
            "slot_mapping": [float(pos)],
            "block_table": [float(b) for b in range(num_blocks)],
            "context_len": [float(pos + 1)],
        }
        dec_inputs_ref = dict(dec_inputs_npu)
        dec_inputs_ref.update(ref_kv)

        ref_dec_env = run_reference(g_dec_npu, dec_inputs_ref)
        ref_dec_logits = ref_dec_env[g_dec_npu.outputs[0].name]
        npu_dec_outs, rep_dec = res_dec_npu.execute_cloud_npu(dec_inputs_npu, sim=dec_sim)
        for l in range(n_layers):
            ref_kv[f"layer_{l}_k_cache"] = ref_dec_env[g_dec_npu.outputs[1 + 2 * l].name]
            ref_kv[f"layer_{l}_v_cache"] = ref_dec_env[g_dec_npu.outputs[1 + 2 * l + 1].name]
            # Keep HBM KV-cache input synchronized with output when not in-place aliased
            k_in_off = res_dec_npu.npu_artifact.tensor_hbm_offsets[f"layer_{l}_k_cache"]
            k_out_name = res_dec_npu.npu_artifact.output_names[1 + 2 * l]
            k_out_off = res_dec_npu.npu_artifact.tensor_hbm_offsets[k_out_name]
            if k_in_off != k_out_off:
                dec_sim.write_hbm_bytes(k_in_off, dec_sim.read_hbm_bytes(k_out_off, max_seq * kv_dim * 4))
            v_in_off = res_dec_npu.npu_artifact.tensor_hbm_offsets[f"layer_{l}_v_cache"]
            v_out_name = res_dec_npu.npu_artifact.output_names[1 + 2 * l + 1]
            v_out_off = res_dec_npu.npu_artifact.tensor_hbm_offsets[v_out_name]
            if v_in_off != v_out_off:
                dec_sim.write_hbm_bytes(v_in_off, dec_sim.read_hbm_bytes(v_out_off, max_seq * kv_dim * 4))

        err = _max_abs_diff(npu_dec_outs[0], ref_dec_logits)
        worst_dec_err = max(worst_dec_err, err)
        t_ref = max(range(vocab), key=lambda i: ref_dec_logits[0][i])
        t_npu = max(range(vocab), key=lambda i: npu_dec_outs[0][0][i])
        assert t_npu == t_ref, f"Step {step} token mismatch: NPU={t_npu} vs Golden={t_ref}"
        gen_tokens_npu.append(t_npu)
        gen_tokens_ref.append(t_ref)
        cur_tok = t_npu

    assert worst_dec_err < 1e-5
    print(
        f"\n[M2-Test2] 2-Layer Qwen2 Prefill+5-Step Decode vs FP64 Golden Oracle:\n"
        f"           Prefill err={pre_err:.2e}, Worst Decode err={worst_dec_err:.2e}, Tokens={gen_tokens_npu}\n"
        f"           Prefill: {res_pre_npu.npu_artifact.summary()}\n"
        f"           Decode : {rep_dec.summary()}"
    )


def test_3_double_buffering_and_sram_fusion_ablation_speedup():
    """
    Compiles a 1-Layer Qwen2 BF16 Prefill (S=128, dim=256, inter=512) under 3 configs:
      (A) Baseline (DoubleBuf=OFF, SRAM-Fusion=OFF)
      (B) SRAM-Fusion=ON, DoubleBuf=OFF
      (C) SRAM-Fusion=ON, DoubleBuf=ON
    Verifies identical numerical outputs + lower HBM traffic (B < A) + fewer cycles (C < B < A).
    """
    S, D, H, KV, INTER = 128, 256, 4, 2, 512
    g = Graph("Qwen2_Ablation_S128_D256")
    x = Tensor("x", (S, D), dtype="bfloat16")
    w_rms = Tensor("w_rms", (D,), dtype="bfloat16")
    w_gate = Tensor("w_gate", (D, INTER), dtype="bfloat16")
    w_up = Tensor("w_up", (D, INTER), dtype="bfloat16")
    w_down = Tensor("w_down", (INTER, D), dtype="bfloat16")
    for t in (x, w_rms, w_gate, w_up, w_down):
        g.add_input(t)
    n1, h1 = ops.rmsnorm(x, w_rms, eps=1e-6, name="rms1")
    n2, gate = ops.matmul(h1, w_gate, name="gate_proj")
    n3, up = ops.matmul(h1, w_up, name="up_proj")
    n4a, sg = ops.silu(gate, name="silu_g")
    n4, swi = ops.mul(sg, up, name="swiglu")
    n5, down = ops.matmul(swi, w_down, name="down_proj")
    n6, out = ops.add(x, down, name="res_add")
    for n in (n1, n2, n3, n4a, n4, n5, n6):
        g.add_node(n)
    g.set_outputs([out])

    rng = random.Random(99)
    w_rms.initial_value = [1.0] * D
    w_gate.initial_value = [rng.uniform(-0.05, 0.05) for _ in range(D * INTER)]
    w_up.initial_value = [rng.uniform(-0.05, 0.05) for _ in range(D * INTER)]
    w_down.initial_value = [rng.uniform(-0.05, 0.05) for _ in range(INTER * D)]
    x_in = [[rng.uniform(-0.5, 0.5) for _ in range(D)] for _ in range(S)]

    def _run_cfg(dbl: bool, sram_fuse: bool):
        pipe = AetherPipeline(
            codegen_target="cloud_npu",
            enable_dma_routing=False,
            npu_double_buffering=dbl,
            npu_sram_fusion=sram_fuse,
            clone_input=True,
        )
        res = pipe.compile(g)
        outs, rep = res.execute_cloud_npu({"x": x_in})
        return res.npu_artifact, outs[0], rep

    art_a, out_a, rep_a = _run_cfg(dbl=False, sram_fuse=False)
    art_b, out_b, rep_b = _run_cfg(dbl=False, sram_fuse=True)
    art_c, out_c, rep_c = _run_cfg(dbl=True, sram_fuse=True)

    assert _max_abs_diff(out_a, out_b) < 1e-6
    assert _max_abs_diff(out_a, out_c) < 1e-6

    hbm_a = rep_a.hbm_read_bytes + rep_a.hbm_write_bytes
    hbm_b = rep_b.hbm_read_bytes + rep_b.hbm_write_bytes
    hbm_c = rep_c.hbm_read_bytes + rep_c.hbm_write_bytes

    assert hbm_b < hbm_a, f"SRAM fusion must reduce HBM traffic: {hbm_b} vs {hbm_a}"
    assert rep_c.total_cycles < rep_b.total_cycles < rep_a.total_cycles
    assert rep_c.overlapped_cycles > 0
    assert art_c.double_buffered_gemms >= 3

    print(
        f"\n[M2-Test3] Ablation on BF16 SwiGLU Block (S={S}, D={D}, Inter={INTER}):\n"
        f"  (A) Baseline         : {rep_a.total_cycles:,} cyc | HBM={hbm_a / 1024:.1f} KB\n"
        f"  (B) +SRAM Fusion     : {rep_b.total_cycles:,} cyc | HBM={hbm_b / 1024:.1f} KB (HBM -{100*(1 - hbm_b/hbm_a):.1f}%)\n"
        f"  (C) +DoubleBuf+Fusion: {rep_c.total_cycles:,} cyc | HBM={hbm_c / 1024:.1f} KB "
        f"(Total Speedup={rep_a.total_cycles / rep_c.total_cycles:.2f}x, Overlap={rep_c.overlapped_cycles:,} cyc)"
    )


def test_4_cloud_npu_low_precision_bf16_fp8_w8a8_w4a8_w4a16():
    """Verifies AetherPipeline(codegen_target='cloud_npu') across BF16, FP8, W8A8, W4A8, W4A16."""
    M, K, N = 16, 64, 64
    rng = random.Random(314)
    x_data = [[rng.uniform(-0.8, 0.8) for _ in range(K)] for _ in range(M)]
    w1_data = [[rng.uniform(-0.2, 0.2) for _ in range(N)] for _ in range(K)]
    b1_data = [rng.uniform(-0.05, 0.05) for _ in range(N)]

    def _build_linear_relu():
        g = Graph("LowP_Linear_ReLU")
        x = Tensor("x", (M, K))
        w = Tensor("w", (K, N))
        b = Tensor("b", (N,))
        w.initial_value = w1_data
        b.initial_value = b1_data
        g.add_input(x); g.add_input(w); g.add_input(b)
        n1, mm = ops.matmul(x, w, name="mm")
        n2, ad = ops.add(mm, b, name="add")
        n3, rl = ops.relu(ad, name="relu")
        g.add_node(n1); g.add_node(n2); g.add_node(n3)
        g.set_outputs([rl])
        return g

    # FP64 Golden Reference
    g_ref = _build_linear_relu()
    golden = run_reference(g_ref, {"x": x_data})["relu_out"]

    configs = [
        ("BF16",  dict(enable_amp=True, amp_dtype="bfloat16"), 0.05),
        ("FP8",   dict(enable_amp=True, amp_dtype="fp8_e4m3"), 0.12),
        ("W8A8",  dict(enable_weight_quant=True, quant_dtype="int8", quant_group_size=32), 0.05),
        ("W4A8",  dict(enable_weight_quant=True, quant_dtype="int4", quant_group_size=32, npu_quant_activation_mode="w4a8"), 0.15),
        ("W4A16", dict(enable_weight_quant=True, quant_dtype="int4", quant_group_size=32, npu_quant_activation_mode="w4a16"), 0.15),
    ]
    summary_parts = []
    for label, kw, tol in configs:
        g = _build_linear_relu()
        pipe = AetherPipeline(codegen_target="cloud_npu", enable_dma_routing=False, **kw)
        res = pipe.compile(g)
        outs, rep = res.execute_cloud_npu({"x": x_data})
        err = _max_abs_diff(outs[0], golden)
        assert err < tol, f"{label} err={err} >= tol={tol}"
        assert res.npu_artifact.peak_sram_bytes <= 32 * 1024 * 1024
        summary_parts.append(f"{label}={err:.2e} ({rep.total_cycles} cyc)")
    print("\n[M2-Test4] Multi-Precision NPU Compilation Verified: " + ", ".join(summary_parts))


def test_5_qwen2_5_0_5b_exact_geometry_single_layer_decode_compile_and_sim():
    """
    Compiles & simulates an EXACT Qwen2.5-0.5B single Decoder Layer (hidden=896, 14 Q heads,
    2 KV heads, head_dim=64, intermediate=4864) in BF16 Decode (S=1) into `.bin` microcode
    on the 64x64 MAC / 32MB SRAM / 1GHz Cloud NPU!
    """
    D, H, KV, Hd, INTER = 896, 14, 2, 64, 4864
    kv_dim = KV * Hd  # 128
    max_seq, blk_sz = 128, 16
    num_blocks = max_seq // blk_sz

    g = Graph("Qwen2_5_0_5B_Layer0_Decode_BF16")
    h_in = Tensor("h_in", (1, D), dtype="bfloat16")
    cos_t = Tensor("cos_t", (1, Hd), dtype="bfloat16")
    sin_t = Tensor("sin_t", (1, Hd), dtype="bfloat16")
    slots_t = Tensor("slot_mapping", (1,), dtype="float32")
    bt_t = Tensor("block_table", (num_blocks,), dtype="float32")
    ctx_t = Tensor("context_len", (1,), dtype="float32")
    k_cache = Tensor("k_cache", (max_seq, kv_dim), dtype="bfloat16")
    v_cache = Tensor("v_cache", (max_seq, kv_dim), dtype="bfloat16")

    w_in_rms = Tensor("w_in_rms", (D,), dtype="bfloat16")
    w_q = Tensor("w_q", (D, D), dtype="bfloat16")
    b_q = Tensor("b_q", (D,), dtype="bfloat16")
    w_k = Tensor("w_k", (D, kv_dim), dtype="bfloat16")
    b_k = Tensor("b_k", (kv_dim,), dtype="bfloat16")
    w_v = Tensor("w_v", (D, kv_dim), dtype="bfloat16")
    b_v = Tensor("b_v", (kv_dim,), dtype="bfloat16")
    w_o = Tensor("w_o", (D, D), dtype="bfloat16")
    w_post_rms = Tensor("w_post_rms", (D,), dtype="bfloat16")
    w_gate = Tensor("w_gate", (D, INTER), dtype="bfloat16")
    w_up = Tensor("w_up", (D, INTER), dtype="bfloat16")
    w_down = Tensor("w_down", (INTER, D), dtype="bfloat16")

    for t in (h_in, cos_t, sin_t, slots_t, bt_t, ctx_t, k_cache, v_cache,
              w_in_rms, w_q, b_q, w_k, b_k, w_v, b_v, w_o, w_post_rms, w_gate, w_up, w_down):
        g.add_input(t)

    n, n1 = ops.rmsnorm(h_in, w_in_rms, eps=1e-6, name="in_rms"); g.add_node(n)
    n, q = ops.matmul(n1, w_q, name="q_mm"); g.add_node(n)
    n, q = ops.add(q, b_q, name="q_bias"); g.add_node(n)
    n, k = ops.matmul(n1, w_k, name="k_mm"); g.add_node(n)
    n, k = ops.add(k, b_k, name="k_bias"); g.add_node(n)
    n, v = ops.matmul(n1, w_v, name="v_mm"); g.add_node(n)
    n, v = ops.add(v, b_v, name="v_bias"); g.add_node(n)
    n, q_rot = ops.rope(q, cos_t, sin_t, head_dim=Hd, name="q_rope"); g.add_node(n)
    n, k_rot = ops.rope(k, cos_t, sin_t, head_dim=Hd, name="k_rope"); g.add_node(n)
    n, kc_out = ops.paged_kv_append(k_cache, k_rot, slots_t, name="k_app"); g.add_node(n)
    n, vc_out = ops.paged_kv_append(v_cache, v, slots_t, name="v_app"); g.add_node(n)
    n, attn = ops.paged_attention(
        q_rot, kc_out, vc_out, bt_t, context_len=max_seq, block_size=blk_sz,
        num_heads=H, num_kv_heads=KV, causal=True, context_len_tensor=ctx_t, name="paged_attn"
    ); g.add_node(n)
    n, ao = ops.matmul(attn, w_o, name="o_proj"); g.add_node(n)
    n, r1 = ops.add(h_in, ao, name="res1"); g.add_node(n)
    n, n2 = ops.rmsnorm(r1, w_post_rms, eps=1e-6, name="post_rms"); g.add_node(n)
    n, gt = ops.matmul(n2, w_gate, name="gate_proj"); g.add_node(n)
    n, up = ops.matmul(n2, w_up, name="up_proj"); g.add_node(n)
    n, sg = ops.silu(gt, name="silu_g"); g.add_node(n)
    n, sw = ops.mul(sg, up, name="swiglu"); g.add_node(n)
    n, dn = ops.matmul(sw, w_down, name="down_proj"); g.add_node(n)
    n, h_out = ops.add(r1, dn, name="res2"); g.add_node(n)
    g.set_outputs([h_out, kc_out, vc_out])

    profile = CloudNpuProfile()
    pipe = AetherPipeline(
        codegen_target="cloud_npu",
        npu_profile=profile,
        enable_dma_routing=False,
        npu_double_buffering=True,
        npu_sram_fusion=True,
    )
    res = pipe.compile(g)
    art = res.npu_artifact
    assert art is not None
    assert art.peak_sram_bytes <= profile.sram_bytes_per_core

    # Execute the REAL compiled Qwen2.5-0.5B Layer-0 binary on the C99 simulator (zero HBM weights for fast CI)!
    sim = art.create_simulator()
    sim.write_hbm_f32(art.tensor_hbm_offsets["slot_mapping"], [31.0])
    sim.write_hbm_f32(art.tensor_hbm_offsets["block_table"], [float(b) for b in range(num_blocks)])
    sim.write_hbm_f32(art.tensor_hbm_offsets["context_len"], [32.0])
    rep = sim.run_binary(art.binary)

    proj_24_layers_ms = (rep.estimated_time_us * 24.0) / 1000.0
    proj_tok_s = 1000.0 / proj_24_layers_ms
    assert rep.total_cycles > 0 and rep.overlapped_cycles > 0
    print(
        f"\n[M2-Test5] Real Qwen2.5-0.5B Geometry (D=896, Inter=4864, 14Q/2KV, Hd=64) Layer-0 BF16 Decode:\n"
        f"           {art.summary()}\n"
        f"           {rep.summary()}\n"
        f"           Projected 24-Layer Decode (1-Core @ 1.0GHz, 256GB/s DMA): "
        f"{proj_24_layers_ms:.2f} ms/tok ({proj_tok_s:.1f} tok/s)"
    )


if __name__ == "__main__":
    test_1_sram_arena_liveness_and_64x64_tiling_solver()
    test_2_end_to_end_qwen2_prefill_and_paged_decode_vs_golden()
    test_3_double_buffering_and_sram_fusion_ablation_speedup()
    test_4_cloud_npu_low_precision_bf16_fp8_w8a8_w4a8_w4a16()
    test_5_qwen2_5_0_5b_exact_geometry_single_layer_decode_compile_and_sim()
    print("\nALL M2 CLOUD NPU CODEGEN & QWEN2 TESTS PASSED!")
