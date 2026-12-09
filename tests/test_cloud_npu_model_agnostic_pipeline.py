"""
Tests for the Model-Agnostic Cloud NPU Compiler Stack (v0.28.0 — Modular MAX / MLIR Paradigm):
  1. Standard-Primitive Frontend emits ZERO fused/quant ops across Qwen2.5, Qwen3, Llama-3;
     Mid-End `RewriteDriver` automatically discovers & applies all intra- and inter-layer fusions,
     while `NpuHbmMemoryPlannerPass` performs exact topological liveness interval coloring.
  2. Real Binary `.onnx` Protobuf LLM Decoder Block (`load_onnx` -> `compile_graph_to_cloud_npu`)
     auto-fuses `MatMul+Bias`, `Add+RMSNorm`, `SwiGLU`, and `RoPE+PagedKVAppend`, compiles to
     both 1-core & 4-core Aether-NPU V1 binary microcode, and matches pure-Python FP64 Golden!
  3. Multi-Family End-to-End Serving (`Qwen2.5`, `Qwen3`, `Llama-3`) with ZERO backend changes!
"""

import math
import os
import random
import tempfile

from compiler.backend.npu_codegen import pack_tensor_values_to_bytes, unpack_bytes_to_floats
from compiler.frontend import Graph, OpNode, Tensor
from compiler.frontend.model_frontend import ModelArchSpec, build_standard_llm_graph
from compiler.frontend.onnx_importer import load_onnx, save_onnx_file
from compiler.ir.target_desc import CloudNpuProfile
from compiler.midend.npu_graph_passes import NpuMidendPipeline, compile_graph_to_cloud_npu
from runtime.npu_llm_runtime import CloudNpuLLMRuntime
from runtime.npu_multicore_sim import MultiCoreNpuSimulator
from runtime.npu_simulator import AetherNpuSimulator


def test_1_standard_frontend_zero_fused_ops_and_midend_auto_fusion_discovery():
    """
    Proves clean Frontend/Mid-End separation across 3 distinct LLM families:
      - Qwen2.5 (`attention_bias=True`, implicit `head_dim`)
      - Qwen3 (`explicit head_dim`, per-head `Q/K-Norm`, `attention_bias=False`)
      - Llama-3 (`attention_bias=False`, untied `lm_head`, no Q/K-Norm)
    """
    configs = {
        "qwen2": {
            "model_type": "qwen2", "vocab_size": 256, "hidden_size": 128, "intermediate_size": 256,
            "num_hidden_layers": 4, "num_attention_heads": 4, "num_key_value_heads": 2,
            "rms_norm_eps": 1e-6, "rope_theta": 1000000.0, "tie_word_embeddings": True,
        },
        "qwen3": {
            "model_type": "qwen3", "vocab_size": 256, "hidden_size": 128, "intermediate_size": 256,
            "num_hidden_layers": 4, "num_attention_heads": 4, "num_key_value_heads": 2,
            "head_dim": 64, "attention_bias": False,
            "rms_norm_eps": 1e-6, "rope_theta": 1000000.0, "tie_word_embeddings": True,
        },
        "llama": {
            "model_type": "llama", "vocab_size": 256, "hidden_size": 128, "intermediate_size": 256,
            "num_hidden_layers": 4, "num_attention_heads": 4, "num_key_value_heads": 2,
            "attention_bias": False,
            "rms_norm_eps": 1e-5, "rope_theta": 500000.0, "tie_word_embeddings": False,
        },
    }

    for fam, cfg in configs.items():
        spec = ModelArchSpec.from_hf_config(cfg)
        for mode, seq_len in (("prefill", 16), ("decode", 1)):
            g_raw = build_standard_llm_graph(spec, mode=mode, seq_len=seq_len, act_dtype="bfloat16", max_seq_len=32, block_size=8)
            # Frontend MUST emit 100% pure unfused standard primitives!
            raw_ops = {n.op_type for n in g_raw.nodes}
            assert not any(op.startswith("fused_") for op in raw_ops), f"{fam} frontend leaked fused op: {raw_ops}"
            assert "quant_matmul" not in raw_ops

            g_opt, rep = NpuMidendPipeline(enable_fusion=True).run(g_raw)
            pats = rep.rewrites_by_pattern

            # 4 SwiGLU fusions (one per layer)
            assert pats.get("SwiGLURewritePattern", 0) == 4, f"{fam}/{mode}: {pats}"
            # 8 Add+RMSNorm fusions: 4 intra-layer (res1 + post_norm) + 3 inter-layer (res2 + next_input_norm) + 1 final (res2 + final_norm)!
            assert pats.get("FusedAddRMSNormRewritePattern", 0) == 8, f"{fam}/{mode}: {pats}"
            # RoPE + PagedKVAppend: auto-fuses in Decode (4), auto-declines in Prefill (0, k_rot has 2 users!)
            expected_kv_fusions = 4 if mode == "decode" else 0
            assert pats.get("PagedKVAppendRewritePattern", 0) == expected_kv_fusions, f"{fam}/{mode}: {pats}"
            # MatMul + Bias: 12 in Qwen2.5 (3 per layer), 0 in Qwen3 & Llama-3!
            expected_bias_fusions = 12 if fam == "qwen2" else 0
            assert pats.get("MatMulAddRewritePattern", 0) == expected_bias_fusions, f"{fam}/{mode}: {pats}"
            # Liveness HBM memory compression > 4x!
            assert rep.scratch_compression_ratio > 4.0, (
                f"{fam}/{mode} expected >4x liveness HBM compression, got {rep.scratch_compression_ratio:.2f}x"
            )
            print(
                f"\n[Model-Agnostic Test1] {fam.upper():<5} {mode:<7}: "
                f"nodes {rep.nodes_before_fusion}->{rep.nodes_after_fusion} "
                f"(rewrites={rep.total_rewrites}, pats={pats}, "
                f"liveness_HBM={rep.liveness_peak_scratch_bytes/1024:.1f}KB vs {rep.liveness_unpooled_scratch_bytes/1024:.1f}KB "
                f"[{rep.scratch_compression_ratio:.1f}x])"
            )


def _fp64_rmsnorm(x, w, rows, D, eps):
    out = [0.0] * (rows * D)
    for r in range(rows):
        b = r * D
        ms = sum(x[b + i] * x[b + i] for i in range(D)) / D
        inv = 1.0 / math.sqrt(ms + eps)
        for i in range(D):
            out[b + i] = x[b + i] * inv * w[i]
    return out


def _fp64_matmul(A, B, M, K, N):
    C = [0.0] * (M * N)
    for m in range(M):
        for n in range(N):
            acc = 0.0
            for k in range(K):
                acc += A[m * K + k] * B[k * N + n]
            C[m * N + n] = acc
    return C


def _fp64_rope(x, cos_v, sin_v, S, H, hd):
    out = list(x)
    half = hd // 2
    for s in range(S):
        for h in range(H):
            base = (s * H + h) * hd
            cb = s * hd
            for i in range(half):
                x0 = x[base + i]
                x1 = x[base + i + half]
                c0, s0 = cos_v[cb + i], sin_v[cb + i]
                c1, s1 = cos_v[cb + i + half], sin_v[cb + i + half]
                out[base + i] = x0 * c0 - x1 * s0
                out[base + i + half] = x1 * c1 + x0 * s1
    return out


def test_2_binary_onnx_protobuf_llm_layer_to_cloud_npu_1c_and_4c_fp64_golden():
    """
    End-to-End Binary `.onnx` Protobuf -> Model-Agnostic Mid-End -> 1-Core & 4-Core Cloud NPU Microcode!
    Builds an UNFUSED Qwen3-style Decoder Block (per-head Q/K-Norm + RoPE + PagedKVAppend +
    PagedAttention + Residual Add + Post-RMSNorm + SwiGLU MLP + Residual Add), saves it to a
    real binary `.onnx` file, reloads via `load_onnx()`, compiles with ZERO model config, and
    verifies 1-core == 4-core bit-exactness AND `< 1e-4` error against FP64 Golden!
    """
    rng = random.Random(2028)
    S, D, H, G, HD, INTER = 1, 64, 4, 2, 32, 128
    Q_DIM, KV_DIM = H * HD, G * HD  # Q_DIM=128 != D=64 (explicit head_dim!)
    BLK_SZ, CACHE_SLOTS = 8, 16
    eps = 1e-6

    def _rv(n, sc=0.25):
        return [rng.uniform(-sc, sc) for _ in range(n)]

    # Weights (pure constant ONNX initializers)
    w_in = [rng.uniform(0.8, 1.2) for _ in range(D)]
    w_q, b_q = _rv(D * Q_DIM), _rv(Q_DIM, 0.05)
    w_k = _rv(D * KV_DIM)
    w_v = _rv(D * KV_DIM)
    w_qn = [rng.uniform(0.8, 1.2) for _ in range(HD)]
    w_kn = [rng.uniform(0.8, 1.2) for _ in range(HD)]
    w_o = _rv(Q_DIM * D)
    w_post = [rng.uniform(0.8, 1.2) for _ in range(D)]
    w_gate = _rv(D * INTER)
    w_up = _rv(D * INTER)
    w_down = _rv(INTER * D)

    # Dynamic inputs
    x_in = _rv(S * D, 0.8)
    cos_v = [math.cos(0.1 * i) for i in range(HD)]
    sin_v = [math.sin(0.1 * i) for i in range(HD)]
    k_cache_init = _rv(CACHE_SLOTS * KV_DIM, 0.3)
    v_cache_init = _rv(CACHE_SLOTS * KV_DIM, 0.3)
    slot_pos = 3
    slot_map = [float(slot_pos)]
    blk_tab = [0.0, 1.0]
    ctx_len = [float(slot_pos + 1)]

    # 1. Construct UNFUSED Standard-Primitive Graph & Export to Real Binary `.onnx`!
    g = Graph("Unfused_ONNX_Qwen3_DecodeBlock")
    t_x = Tensor("x_in", (S, D), "float32")
    t_cos = Tensor("cos_in", (S, HD), "float32")
    t_sin = Tensor("sin_in", (S, HD), "float32")
    t_kc = Tensor("k_cache_in", (CACHE_SLOTS, KV_DIM), "float32")
    t_vc = Tensor("v_cache_in", (CACHE_SLOTS, KV_DIM), "float32")
    t_slot = Tensor("slot_mapping", (S,), "float32")
    t_bt = Tensor("block_table", (2,), "float32")
    t_ctx = Tensor("context_len", (1,), "float32")
    for t in (t_x, t_cos, t_sin, t_kc, t_vc, t_slot, t_bt, t_ctx):
        g.add_input(t)

    def _init(name, shp, vals):
        t = Tensor(name, shp, "float32")
        t.initial_value = vals
        g.add_input(t)
        return t

    tw_in = _init("w_in", (D,), w_in)
    tw_q = _init("w_q", (D, Q_DIM), w_q); tb_q = _init("b_q", (Q_DIM,), b_q)
    tw_k = _init("w_k", (D, KV_DIM), w_k)
    tw_v = _init("w_v", (D, KV_DIM), w_v)
    tw_qn = _init("w_qn", (HD,), w_qn); tw_kn = _init("w_kn", (HD,), w_kn)
    tw_o = _init("w_o", (Q_DIM, D), w_o)
    tw_post = _init("w_post", (D,), w_post)
    tw_gate = _init("w_gate", (D, INTER), w_gate)
    tw_up = _init("w_up", (D, INTER), w_up)
    tw_down = _init("w_down", (INTER, D), w_down)

    n1 = Tensor("norm1", (S, D), "float32")
    g.add_node(OpNode("rmsnorm", [t_x, tw_in], [n1], name="in_rms", attrs={"eps": eps}))
    q_mm = Tensor("q_mm", (S, Q_DIM), "float32")
    g.add_node(OpNode("matmul", [n1, tw_q], [q_mm], name="q_proj"))
    q_b = Tensor("q_b", (S, Q_DIM), "float32")
    g.add_node(OpNode("add", [q_mm, tb_q], [q_b], name="q_bias"))
    k_mm = Tensor("k_mm", (S, KV_DIM), "float32")
    g.add_node(OpNode("matmul", [n1, tw_k], [k_mm], name="k_proj"))
    v_mm = Tensor("v_mm", (S, KV_DIM), "float32")
    g.add_node(OpNode("matmul", [n1, tw_v], [v_mm], name="v_proj"))

    q_n = Tensor("q_n", (S, Q_DIM), "float32")
    g.add_node(OpNode("rmsnorm", [q_b, tw_qn], [q_n], name="q_norm", attrs={"eps": eps, "head_dim": HD}))
    k_n = Tensor("k_n", (S, KV_DIM), "float32")
    g.add_node(OpNode("rmsnorm", [k_mm, tw_kn], [k_n], name="k_norm", attrs={"eps": eps, "head_dim": HD}))

    q_r = Tensor("q_r", (S, Q_DIM), "float32")
    g.add_node(OpNode("rope", [q_n, t_cos, t_sin], [q_r], name="q_rope", attrs={"head_dim": HD}))
    k_r = Tensor("k_r", (S, KV_DIM), "float32")
    g.add_node(OpNode("rope", [k_n, t_cos, t_sin], [k_r], name="k_rope", attrs={"head_dim": HD}))

    kc_o = Tensor("kc_out", (CACHE_SLOTS, KV_DIM), "float32")
    vc_o = Tensor("vc_out", (CACHE_SLOTS, KV_DIM), "float32")
    g.add_node(OpNode("paged_kv_append", [t_kc, k_r, t_slot], [kc_o], name="k_app"))
    g.add_node(OpNode("paged_kv_append", [t_vc, v_mm, t_slot], [vc_o], name="v_app"))

    ctx_o = Tensor("ctx_o", (S, Q_DIM), "float32")
    g.add_node(OpNode(
        "paged_attention", [q_r, kc_o, vc_o, t_bt, t_ctx], [ctx_o], name="p_attn",
        attrs={"num_heads": H, "num_kv_heads": G, "block_size": BLK_SZ, "context_len": CACHE_SLOTS, "causal": True},
    ))
    o_mm = Tensor("o_mm", (S, D), "float32")
    g.add_node(OpNode("matmul", [ctx_o, tw_o], [o_mm], name="o_proj"))
    res1 = Tensor("res1", (S, D), "float32")
    g.add_node(OpNode("add", [t_x, o_mm], [res1], name="res1_add"))
    n2 = Tensor("norm2", (S, D), "float32")
    g.add_node(OpNode("rmsnorm", [res1, tw_post], [n2], name="post_rms", attrs={"eps": eps}))

    gate = Tensor("gate", (S, INTER), "float32")
    g.add_node(OpNode("matmul", [n2, tw_gate], [gate], name="gate_proj"))
    up = Tensor("up", (S, INTER), "float32")
    g.add_node(OpNode("matmul", [n2, tw_up], [up], name="up_proj"))
    act = Tensor("act", (S, INTER), "float32")
    g.add_node(OpNode("silu", [gate], [act], name="gate_silu"))
    mul = Tensor("mul", (S, INTER), "float32")
    g.add_node(OpNode("mul", [act, up], [mul], name="swiglu_mul"))
    down = Tensor("down", (S, D), "float32")
    g.add_node(OpNode("matmul", [mul, tw_down], [down], name="down_proj"))
    y_out = Tensor("y_out", (S, D), "float32")
    g.add_node(OpNode("add", [res1, down], [y_out], name="res2_add"))
    g.set_outputs([y_out, kc_o, vc_o])

    # 2. Pure-Python FP64 Golden Reference
    g_n1 = _fp64_rmsnorm(x_in, w_in, S, D, eps)
    g_q = [v + b_q[i] for i, v in enumerate(_fp64_matmul(g_n1, w_q, S, D, Q_DIM))]
    g_k = _fp64_matmul(g_n1, w_k, S, D, KV_DIM)
    g_v = _fp64_matmul(g_n1, w_v, S, D, KV_DIM)
    g_qn = _fp64_rmsnorm(g_q, w_qn, S * H, HD, eps)
    g_kn = _fp64_rmsnorm(g_k, w_kn, S * G, HD, eps)
    g_qr = _fp64_rope(g_qn, cos_v, sin_v, S, H, HD)
    g_kr = _fp64_rope(g_kn, cos_v, sin_v, S, G, HD)
    g_kc = list(k_cache_init); g_vc = list(v_cache_init)
    g_kc[slot_pos * KV_DIM:(slot_pos + 1) * KV_DIM] = g_kr
    g_vc[slot_pos * KV_DIM:(slot_pos + 1) * KV_DIM] = g_v
    g_ctx = [0.0] * Q_DIM
    inv_s = 1.0 / math.sqrt(HD)
    for h in range(H):
        kvh = h // (H // G)
        qh = g_qr[h * HD:(h + 1) * HD]
        scores = []
        for p in range(slot_pos + 1):
            kh = g_kc[p * KV_DIM + kvh * HD:p * KV_DIM + (kvh + 1) * HD]
            scores.append(sum(qh[d] * kh[d] for d in range(HD)) * inv_s)
        mx = max(scores)
        exps = [math.exp(v - mx) for v in scores]
        sm = sum(exps)
        probs = [e / sm for e in exps]
        for d in range(HD):
            g_ctx[h * HD + d] = sum(probs[p] * g_vc[p * KV_DIM + kvh * HD + d] for p in range(slot_pos + 1))
    g_o = _fp64_matmul(g_ctx, w_o, S, Q_DIM, D)
    g_res1 = [x_in[i] + g_o[i] for i in range(D)]
    g_n2 = _fp64_rmsnorm(g_res1, w_post, S, D, eps)
    g_gate = _fp64_matmul(g_n2, w_gate, S, D, INTER)
    g_up = _fp64_matmul(g_n2, w_up, S, D, INTER)
    g_swi = [(g_gate[i] / (1.0 + math.exp(-g_gate[i]))) * g_up[i] for i in range(INTER)]
    g_down = _fp64_matmul(g_swi, w_down, S, INTER, D)
    y_gold = [g_res1[i] + g_down[i] for i in range(D)]

    # 3. Save real binary `.onnx`, reload via `load_onnx()`, compile to 1-core & 4-core NPU!
    with tempfile.TemporaryDirectory() as td:
        onnx_path = os.path.join(td, "unfused_qwen3_block.onnx")
        onnx_bytes = save_onnx_file(g, onnx_path)
        assert onnx_bytes > 1024

        outputs = {}
        for nc in (1, 4):
            g_imp = load_onnx(onnx_path)
            assert len(g_imp.nodes) == len(g.nodes)
            art, mrep = compile_graph_to_cloud_npu(g_imp, profile=CloudNpuProfile(num_cores=nc))
            # Verify ALL 4 model-agnostic fusions fired automatically on the ONNX graph!
            assert mrep.rewrites_by_pattern.get("MatMulAddRewritePattern", 0) == 1
            assert mrep.rewrites_by_pattern.get("PagedKVAppendRewritePattern", 0) == 1
            assert mrep.rewrites_by_pattern.get("FusedAddRMSNormRewritePattern", 0) == 1
            assert mrep.rewrites_by_pattern.get("SwiGLURewritePattern", 0) == 1

            # Load constants & runtime inputs directly from compiled graph tensor offsets
            t_by_name = {t.name: t for t in g_imp.get_all_tensors()}
            if nc == 1:
                sim = AetherNpuSimulator(CloudNpuProfile(num_cores=1), hbm_sim_bytes=mrep.total_hbm_bytes)
                for cname, cblob in art.constant_blobs.items():
                    sim.write_hbm_bytes(art.tensor_hbm_offsets[cname], cblob)
            else:
                sim = MultiCoreNpuSimulator(CloudNpuProfile(num_cores=4), hbm_sim_bytes=mrep.total_hbm_bytes)
                for t in g_imp.inputs:
                    if t.initial_value is not None:
                        sim.write_hbm_f32(t.allocated_offset, list(t.initial_value))

            for nm, vals in [
                ("x_in", x_in), ("cos_in", cos_v), ("sin_in", sin_v),
                ("k_cache_in", k_cache_init), ("v_cache_in", v_cache_init),
                ("slot_mapping", slot_map), ("block_table", blk_tab), ("context_len", ctx_len),
            ]:
                sim.write_hbm_f32(t_by_name[nm].allocated_offset, vals)

            if nc == 1:
                sim.run_binary(art.binary)
            else:
                sim.run_binaries(art.core_binaries)

            y_sim = sim.read_hbm_f32(t_by_name["y_out"].allocated_offset, S * D)
            err = max(abs(a - b) for a, b in zip(y_sim, y_gold))
            assert err < 1e-4, f"ONNX -> {nc}-Core Cloud NPU error vs FP64 golden: {err}"
            outputs[nc] = y_sim

        assert outputs[1] == outputs[4], "ONNX -> 1-Core vs 4-Core Cloud NPU must be bit-exact!"
        print(
            f"\n[Model-Agnostic Test2] Binary .onnx ({onnx_bytes:,} B) -> Auto-Fusion (4 patterns) -> "
            f"1-Core & 4-Core Cloud NPU bit-exact & FP64 Golden match (err={err:.2e}) PASSED!"
        )


def test_3_multi_family_end_to_end_qwen2_qwen3_llama3_zero_backend_change():
    """
    Compiles & serves Qwen2.5, Qwen3, AND Llama-3 (untied lm_head) end-to-end through the
    exact same `CloudNpuLLMRuntime` + `NpuMidendPipeline` with ZERO backend changes!
    """
    families = [
        ("qwen2_5", {
            "model_type": "qwen2", "vocab_size": 256, "hidden_size": 128, "intermediate_size": 256,
            "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
            "rms_norm_eps": 1e-6, "rope_theta": 1000000.0, "tie_word_embeddings": True,
        }),
        ("qwen3", {
            "model_type": "qwen3", "vocab_size": 256, "hidden_size": 128, "intermediate_size": 256,
            "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
            "head_dim": 64, "attention_bias": False,
            "rms_norm_eps": 1e-6, "rope_theta": 1000000.0, "tie_word_embeddings": True,
        }),
        ("llama3", {
            "model_type": "llama", "vocab_size": 256, "hidden_size": 128, "intermediate_size": 256,
            "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
            "attention_bias": False,
            "rms_norm_eps": 1e-5, "rope_theta": 500000.0, "tie_word_embeddings": False,
        }),
    ]

    with tempfile.TemporaryDirectory() as td:
        for name, cfg in families:
            p1 = os.path.join(td, f"{name}_c1.aether_npu")
            p4 = os.path.join(td, f"{name}_c4.aether_npu")
            rt1 = CloudNpuLLMRuntime.compile_and_package(
                p1, cfg, precision="bf16", prefill_buckets=(8,), max_seq_len=32, block_size=8,
                profile=CloudNpuProfile(num_cores=1), synthetic_seed=77,
            )
            rt4 = CloudNpuLLMRuntime.compile_and_package(
                p4, cfg, precision="bf16", prefill_buckets=(8,), max_seq_len=32, block_size=8,
                profile=CloudNpuProfile(num_cores=4), synthetic_seed=77,
            )
            # Confirm untied lm_head in Llama-3 vs tied in Qwen2.5/Qwen3
            wm = rt1.manifest["weight_manifest"]["entries"]
            if name == "llama3":
                assert wm["lm_head_weight"]["hbm_offset"] != wm["embed_tokens_weight"]["hbm_offset"]
            else:
                assert wm["lm_head_weight"]["hbm_offset"] == wm["embed_tokens_weight"]["hbm_offset"]

            # Confirm midend_stats logged automatic fusions in manifest.json
            dec_stats = rt1.manifest["midend_stats"]["decode"]
            assert dec_stats["total_rewrites"] >= 8
            assert dec_stats["rewrites_by_pattern"]["FusedAddRMSNormRewritePattern"] == 4
            assert dec_stats["rewrites_by_pattern"]["SwiGLURewritePattern"] == 2
            assert dec_stats["rewrites_by_pattern"]["PagedKVAppendRewritePattern"] == 2

            r1 = rt1.generate("Aether!", max_new_tokens=4, temperature=0.0, stop_on_eos=False)
            r4 = rt4.generate("Aether!", max_new_tokens=4, temperature=0.0, stop_on_eos=False)
            assert r1.generated_token_ids == r4.generated_token_ids, f"{name} 1c vs 4c mismatch!"
            print(
                f"\n[Model-Agnostic Test3] {name:<8}: 1c==4c tokens={r1.generated_token_ids} | "
                f"decode rewrites={dec_stats['total_rewrites']} | "
                f"liveness scratch={dec_stats['liveness_peak_scratch_bytes']/1024:.1f}KB"
            )


if __name__ == "__main__":
    test_1_standard_frontend_zero_fused_ops_and_midend_auto_fusion_discovery()
    test_2_binary_onnx_protobuf_llm_layer_to_cloud_npu_1c_and_4c_fp64_golden()
    test_3_multi_family_end_to_end_qwen2_qwen3_llama3_zero_backend_change()
    print("\nALL MODEL-AGNOSTIC PIPELINE & ONNX TESTS PASSED!")
