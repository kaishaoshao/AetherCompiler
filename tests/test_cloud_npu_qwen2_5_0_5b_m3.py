"""
Tests for Milestone M3:
  1. Complete Zero-Dependency HuggingFace Byte-Level BPE Tokenizer (`runtime/bpe_tokenizer.py`)
     — English, Chinese CJK, Code, Special Tokens, ChatML, BPE Merge Rank Priority & JSON roundtrip
  2. C99 Zero-Copy Streaming `.safetensors` Offline Weight Quantizer (`compiler/backend/npu_weight_packer.py`)
     — FP32, BF16, FP16, FP8, INT8 (W8A8), INT4 (W4A8/W4A16) + 2D Transpose accuracy
  3. End-to-End `.aether_npu` Package Compilation, Reload, & Golden FP64 Verification
     on a real HuggingFace `.safetensors` 2-layer Qwen2 checkpoint (with `tie_word_embeddings=True`)
  4. FULL 24-LAYER, 494M-PARAMETER `Qwen2.5-0.5B` (`896 / 4864 / 14Q-2KV / Hd=64 / Vocab=151,936`)
     Compiled to `.aether_npu` (`W4A8`), Reloaded Zero-Copy, Executed Live (Prefill + Paged-KV Decode)
     on the C99 `64x64 MAC / 32MB SRAM / 64GB HBM` Simulator with Per-Layer Roofline & Chrome Trace!
"""

import json
import math
import os
import random
import struct
import tempfile
import time

import pytest

from compiler.backend.npu_codegen import unpack_bytes_to_floats
from compiler.backend.npu_weight_packer import (
    SafeTensorsStreamReader,
    pack_raw_tensor_c99,
)
from compiler.frontend.nd_utils import flatten_nd
from compiler.frontend.numeric_types import decode_fp8_e4m3_u8
from compiler.frontend.safetensors_loader import SafeTensorsFile
from compiler.ir.target_desc import CloudNpuProfile
from models.qwen import build_qwen2_kv_graph
from runtime.bpe_tokenizer import ByteLevelBPETokenizer, bytes_to_unicode
from runtime.npu_llm_runtime import (
    QWEN2_5_0_5B_CONFIG,
    CloudNpuLLMRuntime,
    sample_next_token,
)
from runtime.simulator import run_reference


def test_1_byte_level_bpe_tokenizer_utf8_cjk_and_merges():
    b2u = bytes_to_unicode()
    vocab = {b2u[b]: b for b in range(256)}
    # Add BPE merged tokens: "he" -> 256, "ll" -> 257, "hel" -> 258, "hello" -> 259
    vocab["he"] = 256
    vocab["ll"] = 257
    vocab["hell"] = 258
    vocab["hello"] = 259
    merges = [("h", "e"), ("l", "l"), ("he", "ll"), ("hell", "o")]
    special = {"<|endoftext|>": 260, "<|im_start|>": 261, "<|im_end|>": 262}

    tok = ByteLevelBPETokenizer(vocab=vocab, merges=merges, special_tokens=special)

    # 1. Verify BPE merge collapses "hello" into single token ID 259!
    assert tok.encode("hello") == [259]

    # 2. Verify lossless UTF-8 roundtrip on English + Chinese CJK + symbols + newlines + ChatML!
    sample = tok.format_chat_prompt("你好，Aether云端64x64 NPU！Run Qwen2.5-0.5B @ 32MB SRAM.")
    ids = tok.encode(sample)
    assert special["<|im_start|>"] in ids and special["<|im_end|>"] in ids
    decoded_with_sp = tok.decode(ids, skip_special_tokens=False)
    assert decoded_with_sp == sample
    decoded_clean = tok.decode(ids, skip_special_tokens=True)
    assert "你好，Aether云端64x64 NPU！" in decoded_clean
    assert "<|im_start|>" not in decoded_clean

    # 3. Verify HuggingFace `tokenizer.json` save & reload (including list-format merges!)
    with tempfile.TemporaryDirectory() as td:
        tp = os.path.join(td, "tokenizer.json")
        tok.save_tokenizer_json(tp)
        tok2 = ByteLevelBPETokenizer.from_tokenizer_json(tp)
        assert tok2.encode(sample) == ids
        assert tok2.decode(ids, skip_special_tokens=False) == sample
    print(f"\n[M3-Test1] ByteLevelBPETokenizer CJK/English/ChatML roundtrip OK ({len(ids)} tokens)")


def test_2_c99_streaming_safetensors_weight_packer_all_precisions():
    rng = random.Random(77)
    out_f, in_f = 32, 64  # PyTorch [out_features, in_features]
    vals = [rng.uniform(-1.0, 1.0) for _ in range(out_f * in_f)]
    # Expected transposed [in_features, out_features]
    vals_t = [0.0] * (out_f * in_f)
    for r in range(out_f):
        for c in range(in_f):
            vals_t[c * out_f + r] = vals[r * in_f + c]

    with tempfile.TemporaryDirectory() as td:
        st_path = os.path.join(td, "model.safetensors")
        st = SafeTensorsFile()
        st.add_tensor("layer.weight", [out_f, in_f], "F32", vals)
        st.save(st_path)

        reader = SafeTensorsStreamReader(td)
        assert reader.has_tensor("layer.weight")
        raw, src_dt, shape = reader.read_raw_bytes("layer.weight")
        assert src_dt == "F32" and shape == [out_f, in_f]

        # FP32 transposed -> bit-exact
        d_f32, sc_f32 = pack_raw_tensor_c99(raw, src_dt, tuple(shape), "fp32", transpose_2d=True)
        assert sc_f32 is None
        got_f32 = unpack_bytes_to_floats(d_f32, out_f * in_f, "float32")
        assert max(abs(a - b) for a, b in zip(got_f32, vals_t)) < 1e-6

        # BF16 transposed
        d_bf, _ = pack_raw_tensor_c99(raw, src_dt, tuple(shape), "bf16", transpose_2d=True)
        got_bf = unpack_bytes_to_floats(d_bf, out_f * in_f, "bfloat16")
        assert max(abs(a - b) for a, b in zip(got_bf, vals_t)) < 1e-2

        # FP16 transposed
        d_fp16, _ = pack_raw_tensor_c99(raw, src_dt, tuple(shape), "fp16", transpose_2d=True)
        got_fp16 = unpack_bytes_to_floats(d_fp16, out_f * in_f, "float16")
        assert max(abs(a - b) for a, b in zip(got_fp16, vals_t)) < 2e-3

        # FP8 E4M3 transposed
        d_fp8, _ = pack_raw_tensor_c99(raw, src_dt, tuple(shape), "fp8_e4m3", transpose_2d=True)
        got_fp8 = [decode_fp8_e4m3_u8(b) for b in d_fp8]
        assert max(abs(a - b) for a, b in zip(got_fp8, vals_t)) < 0.1

        # INT8 W8A8 transposed (group_size=32)
        d_i8, sc_i8 = pack_raw_tensor_c99(raw, src_dt, tuple(shape), "int8", transpose_2d=True, group_size=32)
        assert sc_i8 is not None and len(d_i8) == out_f * in_f
        q_i8 = struct.unpack(f"<{out_f * in_f}b", d_i8)
        s_i8 = struct.unpack(f"<{len(sc_i8) // 4}f", sc_i8)
        deq_i8 = [q_i8[i] * s_i8[i // 32] for i in range(out_f * in_f)]
        assert max(abs(a - b) for a, b in zip(deq_i8, vals_t)) < 0.015

        # INT4 W4A8/W4A16 transposed (2 nibbles/byte, group_size=32)
        d_i4, sc_i4 = pack_raw_tensor_c99(raw, src_dt, tuple(shape), "int4", transpose_2d=True, group_size=32)
        assert sc_i4 is not None and len(d_i4) == (out_f * in_f) // 2
        s_i4 = struct.unpack(f"<{len(sc_i4) // 4}f", sc_i4)
        deq_i4 = []
        for i in range(out_f * in_f):
            byte = d_i4[i >> 1]
            nib = (byte >> 4) & 0xF if (i & 1) else (byte & 0xF)
            q = nib - 16 if nib >= 8 else nib
            deq_i4.append(q * s_i4[i // 32])
        assert max(abs(a - b) for a, b in zip(deq_i4, vals_t)) < 0.18
    print("\n[M3-Test2] C99 SafeTensors Streaming Packer verified across FP32/BF16/FP16/FP8/INT8/INT4!")


def test_3_aether_npu_package_e2e_safetensors_vs_fp64_golden():
    """
    Creates a real HuggingFace-layout 2-layer Qwen2 `.safetensors` checkpoint (`tie_word_embeddings=True`),
    compiles it into a `.aether_npu` package, reloads it from disk (zero recompile), runs Prefill +
    4-step Paged-KV Decode on C99 NPU Simulator, and verifies exact match vs FP64 Golden Oracle!
    """
    cfg = {
        "model_type": "qwen2",
        "vocab_size": 300,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "tie_word_embeddings": True,
    }
    V, D, INTER, L, H, KV = 300, 64, 128, 2, 4, 2
    Hd = D // H
    kv_dim = KV * Hd

    rng = random.Random(2026)

    def _mat(rows, cols, sc=0.08):
        return [rng.uniform(-sc, sc) for _ in range(rows * cols)]

    def _tr(flat, rows, cols):
        out = [0.0] * (rows * cols)
        for r in range(rows):
            for c in range(cols):
                out[c * rows + r] = flat[r * cols + c]
        return out

    # Build both HF `.safetensors` (PyTorch [out, in]) and Golden weight dict ([in, out])
    st = SafeTensorsFile()
    golden_w = {}
    emb = _mat(V, D, 0.12)
    st.add_tensor("model.embed_tokens.weight", [V, D], "F32", emb)
    golden_w["embed_tokens_weight"] = emb
    # Tied lm_head = embed_tokens^T -> [D, V] for Golden graph
    golden_w["lm_head_weight"] = _tr(emb, V, D)

    for l in range(L):
        hf_p, gp = f"model.layers.{l}", f"layer_{l}"
        in_rms = [rng.uniform(0.9, 1.1) for _ in range(D)]
        post_rms = [rng.uniform(0.9, 1.1) for _ in range(D)]
        wq = _mat(D, D); bq = _mat(1, D, 0.02)
        wk = _mat(kv_dim, D); bk = _mat(1, kv_dim, 0.02)
        wv = _mat(kv_dim, D); bv = _mat(1, kv_dim, 0.02)
        wo = _mat(D, D)
        wg = _mat(INTER, D); wu = _mat(INTER, D); wd = _mat(D, INTER)

        st.add_tensor(f"{hf_p}.input_layernorm.weight", [D], "F32", in_rms)
        st.add_tensor(f"{hf_p}.self_attn.q_proj.weight", [D, D], "F32", wq)
        st.add_tensor(f"{hf_p}.self_attn.q_proj.bias", [D], "F32", bq)
        st.add_tensor(f"{hf_p}.self_attn.k_proj.weight", [kv_dim, D], "F32", wk)
        st.add_tensor(f"{hf_p}.self_attn.k_proj.bias", [kv_dim], "F32", bk)
        st.add_tensor(f"{hf_p}.self_attn.v_proj.weight", [kv_dim, D], "F32", wv)
        st.add_tensor(f"{hf_p}.self_attn.v_proj.bias", [kv_dim], "F32", bv)
        st.add_tensor(f"{hf_p}.self_attn.o_proj.weight", [D, D], "F32", wo)
        st.add_tensor(f"{hf_p}.post_attention_layernorm.weight", [D], "F32", post_rms)
        st.add_tensor(f"{hf_p}.mlp.gate_proj.weight", [INTER, D], "F32", wg)
        st.add_tensor(f"{hf_p}.mlp.up_proj.weight", [INTER, D], "F32", wu)
        st.add_tensor(f"{hf_p}.mlp.down_proj.weight", [D, INTER], "F32", wd)

        golden_w[f"{gp}_input_norm_weight"] = in_rms
        golden_w[f"{gp}_attn_q_weight"] = _tr(wq, D, D); golden_w[f"{gp}_attn_q_bias"] = bq
        golden_w[f"{gp}_attn_k_weight"] = _tr(wk, kv_dim, D); golden_w[f"{gp}_attn_k_bias"] = bk
        golden_w[f"{gp}_attn_v_weight"] = _tr(wv, kv_dim, D); golden_w[f"{gp}_attn_v_bias"] = bv
        golden_w[f"{gp}_attn_out_weight"] = _tr(wo, D, D)
        golden_w[f"{gp}_post_norm_weight"] = post_rms
        golden_w[f"{gp}_mlp_gate_weight"] = _tr(wg, INTER, D)
        golden_w[f"{gp}_mlp_up_weight"] = _tr(wu, INTER, D)
        golden_w[f"{gp}_mlp_down_weight"] = _tr(wd, D, INTER)

    fnorm = [rng.uniform(0.9, 1.1) for _ in range(D)]
    st.add_tensor("model.norm.weight", [D], "F32", fnorm)
    golden_w["norm_weight"] = fnorm

    with tempfile.TemporaryDirectory() as td:
        ckpt_dir = os.path.join(td, "hf_ckpt")
        pkg_dir = os.path.join(td, "qwen2_test.aether_npu")
        os.makedirs(ckpt_dir)
        with open(os.path.join(ckpt_dir, "config.json"), "w", encoding="utf-8") as f:
            json.dump(cfg, f)
        st.save(os.path.join(ckpt_dir, "model.safetensors"))
        ByteLevelBPETokenizer.create_byte_fallback(vocab_size=V).save_tokenizer_json(
            os.path.join(ckpt_dir, "tokenizer.json")
        )

        # Compile into `.aether_npu` package (FP32 for bit-exact golden verification!)
        CloudNpuLLMRuntime.compile_and_package(
            output_package_dir=pkg_dir,
            config=cfg,
            precision="fp32",
            prefill_buckets=(8,),
            max_seq_len=32,
            block_size=8,
            checkpoint_dir=ckpt_dir,
        )
        # Verify all package artifacts exist on disk
        for fn in ("manifest.json", "weights.bin", "prefill_b8.bin", "decode.bin", "tokenizer.json"):
            assert os.path.exists(os.path.join(pkg_dir, fn))

        # Reload purely from `.aether_npu` package (ZERO recompilation!)
        rt = CloudNpuLLMRuntime.load_package(pkg_dir)
        gen_res = rt.generate("Hi!", max_new_tokens=5, temperature=0.0, stop_on_eos=False)
        prompt_ids = gen_res.prompt_token_ids
        assert len(gen_res.generated_token_ids) == 5

        # Run independent FP64 Golden Oracle across Prefill + 4 Decode steps!
        g_pre = build_qwen2_kv_graph(
            mode="prefill", seq_len=len(prompt_ids), vocab_size=V, dim=D,
            num_heads=H, num_kv_heads=KV, intermediate_dim=INTER, num_layers=L,
            max_seq_len=32, block_size=8, weights=golden_w,
        )
        g_dec = build_qwen2_kv_graph(
            mode="decode", seq_len=1, vocab_size=V, dim=D,
            num_heads=H, num_kv_heads=KV, intermediate_dim=INTER, num_layers=L,
            max_seq_len=32, block_size=8, weights=golden_w,
        )
        inv_f = [1.0 / (10000.0 ** (2 * i / Hd)) for i in range(Hd // 2)]
        cos_all = [[math.cos(p * f) for f in (inv_f + inv_f)] for p in range(32)]
        sin_all = [[math.sin(p * f) for f in (inv_f + inv_f)] for p in range(32)]
        zero_kv = [[0.0] * kv_dim for _ in range(32)]
        pre_feeds = {
            "input_ids": [float(t) for t in prompt_ids],
            "rope_cos_table": cos_all[: len(prompt_ids)],
            "rope_sin_table": sin_all[: len(prompt_ids)],
            "slot_mapping": [float(i) for i in range(len(prompt_ids))],
        }
        for l in range(L):
            pre_feeds[f"layer_{l}_k_cache"] = zero_kv
            pre_feeds[f"layer_{l}_v_cache"] = zero_kv
        ref_pre = run_reference(g_pre, pre_feeds)
        ref_tok = max(range(V), key=lambda i: ref_pre[g_pre.outputs[0].name][-1][i])
        ref_tokens = [ref_tok]
        kv_state = {}
        for l in range(L):
            kv_state[f"layer_{l}_k_cache"] = ref_pre[g_pre.outputs[1 + 2 * l].name]
            kv_state[f"layer_{l}_v_cache"] = ref_pre[g_pre.outputs[1 + 2 * l + 1].name]

        for step in range(4):
            pos = len(prompt_ids) + step
            d_feeds = {
                "input_ids": [float(ref_tok)],
                "rope_cos_table": [cos_all[pos]],
                "rope_sin_table": [sin_all[pos]],
                "slot_mapping": [float(pos)],
                "block_table": [float(b) for b in range(4)],
                "context_len": [float(pos + 1)],
                **kv_state,
            }
            ref_dec = run_reference(g_dec, d_feeds)
            ref_tok = max(range(V), key=lambda i: ref_dec[g_dec.outputs[0].name][0][i])
            ref_tokens.append(ref_tok)
            for l in range(L):
                kv_state[f"layer_{l}_k_cache"] = ref_dec[g_dec.outputs[1 + 2 * l].name]
                kv_state[f"layer_{l}_v_cache"] = ref_dec[g_dec.outputs[1 + 2 * l + 1].name]

        assert gen_res.generated_token_ids == ref_tokens, (
            f".aether_npu tokens {gen_res.generated_token_ids} != FP64 Golden {ref_tokens}"
        )

        # Verify Top-K / Top-P / Repetition Penalty sampler path
        tok_s = sample_next_token([0.1, 2.5, 2.4, -1.0], temperature=0.8, top_k=2, top_p=0.9, repetition_penalty=1.2, seen_tokens=[1], rng=random.Random(0))
        assert tok_s in (1, 2)
        print(f"\n[M3-Test3] .aether_npu HF SafeTensors Reload & 5-Token Golden Match OK! Tokens={ref_tokens}")


def test_4_full_24_layer_qwen2_5_0_5b_w4a8_compile_sim_and_roofline():
    """
    MILESTONE M3 FLAGSHIP TEST:
    Compiles, packages, reloads, and LIVE-EXECUTES the COMPLETE 24-layer, 494M-parameter
    `Qwen2.5-0.5B` (`hidden=896, inter=4864, 14Q/2KV, Hd=64, vocab=151,936, tie_word_embeddings=True`)
    in `W4A8` on the C99 `64x64 MAC / 32MB SRAM / 64GB HBM` Cloud NPU Simulator!
    """
    profile = CloudNpuProfile()  # 64x64 MAC @ 1GHz, 32MB SRAM, 64GB HBM, 256GB/s DMA
    with tempfile.TemporaryDirectory() as td:
        pkg_dir = os.path.join(td, "qwen2_5_0_5b_w4a8.aether_npu")
        trace_path = os.path.join(td, "qwen2_5_0_5b_decode_trace.json")

        t0 = time.perf_counter()
        rt = CloudNpuLLMRuntime.compile_and_package(
            output_package_dir=pkg_dir,
            config=QWEN2_5_0_5B_CONFIG,
            precision="w4a8",
            group_size=32,
            prefill_buckets=(8,),
            max_seq_len=64,
            block_size=16,
            profile=profile,
            enable_double_buffering=True,
            enable_sram_fusion=True,
        )
        compile_sec = time.perf_counter() - t0

        # Verify package footprint & 32MB SRAM compliance across all 24 layers + 151,936 LM-Head!
        dec_meta = rt.manifest["decode"]
        pre_meta = rt.manifest["prefill_buckets"]["8"]
        weights_mb = os.path.getsize(os.path.join(pkg_dir, "weights.bin")) / (1024 * 1024)
        assert dec_meta["peak_sram_bytes"] <= profile.sram_bytes_per_core
        assert pre_meta["peak_sram_bytes"] <= profile.sram_bytes_per_core
        assert dec_meta["double_buffered_gemms"] >= 24 * 7

        # Reload purely from disk `.aether_npu` package & run live Prefill (S=8) + 3 Decode steps!
        rt_loaded = CloudNpuLLMRuntime.load_package(pkg_dir)
        res = rt_loaded.generate(
            "Hello Cloud NPU",
            max_new_tokens=3,
            temperature=0.0,
            stop_on_eos=False,
            save_decode_trace_path=trace_path,
        )

        assert len(res.generated_token_ids) == 3
        assert len(res.decode_reports) == 2
        assert len(res.layer_roofline_decode) >= 26  # embedding + 24 layers + final_norm + lm_head
        assert os.path.exists(trace_path)
        with open(trace_path, "r", encoding="utf-8") as f:
            tr = json.load(f)
        assert len(tr["traceEvents"]) > 100

        print(
            f"\n[M3-Test4] FULL 24-LAYER Qwen2.5-0.5B (494M params, W4A8) LIVE ON CLOUD NPU SIMULATOR!\n"
            f"  * Compile + Pack Time  : {compile_sec:.2f} s | weights.bin = {weights_mb:.1f} MB (tied embed/lm_head)\n"
            f"  * Prefill S=8 Binary   : {pre_meta['num_insns']:,} insns ({pre_meta['binary_bytes'] / 1024:.1f} KB), "
            f"PeakSRAM={pre_meta['peak_sram_bytes'] / (1024 * 1024):.2f}/32 MB\n"
            f"  * Decode  S=1 Binary   : {dec_meta['num_insns']:,} insns ({dec_meta['binary_bytes'] / 1024:.1f} KB), "
            f"PeakSRAM={dec_meta['peak_sram_bytes'] / (1024 * 1024):.2f}/32 MB, "
            f"DoubleBufGEMMs={dec_meta['double_buffered_gemms']}, SRAMHits={dec_meta['sram_resident_hits']}\n"
            f"  * Generated Token IDs  : {res.generated_token_ids}\n"
            f"{res.format_roofline_table(max_layers_shown=4)}"
        )


if __name__ == "__main__":
    test_1_byte_level_bpe_tokenizer_utf8_cjk_and_merges()
    test_2_c99_streaming_safetensors_weight_packer_all_precisions()
    test_3_aether_npu_package_e2e_safetensors_vs_fp64_golden()
    test_4_full_24_layer_qwen2_5_0_5b_w4a8_compile_sim_and_roofline()
    print("\nALL M3 FULL QWEN2.5-0.5B CLOUD NPU TESTS PASSED!")
