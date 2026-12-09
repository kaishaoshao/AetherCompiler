"""Tests for ISA V1.1 ops (LayerNorm/GELU/Scale/MoE) and Granite-MoE style model (v0.29.0)."""
import math
import os
import random
import tempfile

from compiler.backend.npu_codegen import CloudNpuCodegen
from compiler.frontend import Graph, OpNode, Tensor
from compiler.ir.target_desc import CloudNpuProfile
from runtime.npu_llm_runtime import CloudNpuLLMRuntime
from runtime.npu_simulator import AetherNpuSimulator


def _run_single_node(node_fn, inputs, out_shape):
    g = Graph("v11_op")
    cur = 0
    ts = []
    for name, shape, vals in inputs:
        t = Tensor(name, shape, "float32")
        t.allocated_offset = cur
        cur += (len(vals) * 4 + 63) // 64 * 64
        g.add_input(t)
        ts.append((t, vals))
    out = Tensor("out", out_shape, "float32")
    out.allocated_offset = cur
    g.add_node(node_fn([t for t, _ in ts], out))
    g.set_outputs([out])
    n_out = 1
    for d in out_shape:
        n_out *= d
    prof = CloudNpuProfile(num_cores=1)
    art = CloudNpuCodegen(prof).emit_graph(g)
    sim = AetherNpuSimulator(prof, hbm_sim_bytes=cur + n_out * 4 + 4096)
    for t, vals in ts:
        sim.write_hbm_f32(t.allocated_offset, vals)
    sim.run_binary(art.binary)
    return sim.read_hbm_f32(out.allocated_offset, n_out)


def test_1_layernorm_gelu_scale_vs_fp64():
    rng = random.Random(1)
    M, D = 4, 64
    x = [rng.uniform(-2, 2) for _ in range(M * D)]
    gam = [rng.uniform(0.5, 1.5) for _ in range(D)]
    bet = [rng.uniform(-0.3, 0.3) for _ in range(D)]
    y = _run_single_node(
        lambda i, o: OpNode("layernorm", i, [o], name="ln", attrs={"eps": 1e-5}),
        [("x", (M, D), x), ("g", (D,), gam), ("b", (D,), bet)], (M, D))
    for r in range(M):
        row = x[r * D:(r + 1) * D]
        mu = sum(row) / D
        var = sum((v - mu) ** 2 for v in row) / D
        for d in range(D):
            ref = (row[d] - mu) / math.sqrt(var + 1e-5) * gam[d] + bet[d]
            assert abs(y[r * D + d] - ref) < 1e-4
    n = 128
    xs = [rng.uniform(-3, 3) for _ in range(n)]
    ys = _run_single_node(lambda i, o: OpNode("gelu", i, [o], name="ge"), [("x", (1, n), xs)], (1, n))
    for a, b in zip(xs, ys):
        assert abs(0.5 * a * (1 + math.erf(a / math.sqrt(2))) - b) < 1e-4
    ysc = _run_single_node(
        lambda i, o: OpNode("scaled_add", i, [o], name="sa", attrs={"alpha": 0.22}),
        [("r", (1, n), xs), ("x", (1, n), xs)], (1, n))
    for a, b in zip(xs, ysc):
        assert abs(a + 0.22 * a - b) < 1e-5


def test_2_moe_swiglu_matches_fp64_golden():
    rng = random.Random(2)
    M, H, I, E, K = 3, 32, 16, 6, 2
    x = [rng.uniform(-1, 1) for _ in range(M * H)]
    rw = [rng.uniform(-0.5, 0.5) for _ in range(E * H)]
    iw = [rng.uniform(-0.3, 0.3) for _ in range(E * 2 * I * H)]
    ow = [rng.uniform(-0.3, 0.3) for _ in range(E * H * I)]

    def mk(i, o):
        return OpNode("moe_swiglu", i, [o], name="moe",
                      attrs={"num_experts": E, "top_k": K, "intermediate_size": I})

    y = _run_single_node(mk, [("x", (M, H), x), ("rw", (E, H), rw),
                              ("iw", (E, 2 * I, H), iw), ("ow", (E, H, I), ow)], (M, H))
    for m in range(M):
        xr = x[m * H:(m + 1) * H]
        lg = [sum(xr[h] * rw[e * H + h] for h in range(H)) for e in range(E)]
        top = sorted(range(E), key=lambda e: -lg[e])[:K]
        mx = max(lg[e] for e in top)
        ex = [math.exp(lg[e] - mx) for e in top]
        s = sum(ex)
        ref = [0.0] * H
        for w_, e in zip(ex, top):
            gu = [sum(xr[h] * iw[(e * 2 * I + r) * H + h] for h in range(H)) for r in range(2 * I)]
            act = [gu[i] / (1 + math.exp(-gu[i])) * gu[I + i] for i in range(I)]
            for r in range(H):
                ref[r] += w_ / s * sum(act[i] * ow[(e * H + r) * I + i] for i in range(I))
        for h in range(H):
            assert abs(ref[h] - y[m * H + h]) < 1e-4


def test_3_granite_moe_style_model_1c_eq_4c():
    cfg = {
        "model_type": "granitemoe", "vocab_size": 300, "hidden_size": 128, "intermediate_size": 64,
        "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
        "attention_bias": False, "rms_norm_eps": 1e-6, "rope_theta": 10000.0,
        "tie_word_embeddings": True, "num_local_experts": 8, "num_experts_per_tok": 2,
        "embedding_multiplier": 12.0, "residual_multiplier": 0.22,
        "attention_multiplier": 0.015625, "logits_scaling": 6.0,
    }
    with tempfile.TemporaryDirectory() as td:
        toks = {}
        for prec in ("bf16", "w4a8"):
            for nc in (1, 4):
                rt = CloudNpuLLMRuntime.compile_and_package(
                    os.path.join(td, f"{prec}{nc}"), cfg, precision=prec, prefill_buckets=(8,),
                    max_seq_len=32, block_size=8, profile=CloudNpuProfile(num_cores=nc),
                    synthetic_seed=5, enable_sram_fusion=(prec != "w4a8"))
                toks[(prec, nc)] = rt.generate("Hi", max_new_tokens=4, temperature=0.0,
                                               stop_on_eos=False).generated_token_ids
            assert toks[(prec, 1)] == toks[(prec, 4)]
