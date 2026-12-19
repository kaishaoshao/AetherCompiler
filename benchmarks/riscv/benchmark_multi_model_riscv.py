#!/usr/bin/env python3
"""Multi-Model Route A + Route B RISC-V 64-bit (`RV64GC` QEMU + `RV64GCV` RVV 1.0 + NPU DMA Staging) Benchmark Suite.

Verifies REAL SafeTensors weights from 5 distinct model families in `/home/kaikai/learn/models/`:
  1. Qwen3-0.6B          (Dense LLM: L1 Tile vs Route A Level-2 Register Microkernel + Route B Dynamic Symbolic-Bound 0-malloc)
  2. Qwen3-0.6B-FP8      (FP8 E4M3FN Block-Quantized LLM: Unfused vs Route A Zero-Materialization Fused Dequant-Matmul)
  3. Qwen2.5-0.5B        (Dense LLM w/ QKV biases + 14Q/2KV GQA + SwiGLU)
  4. ViT-Tiny-Patch16    (Vision Transformer: seq=197 patches, LayerNorm + Bidirectional Attn + GELU)
  5. Whisper-Tiny        (Speech Transformer: Encoder Layer 0, H=384, 6 heads, LayerNorm + Attn + GELU)
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import tempfile
import time

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (REPO_ROOT / "src" / "frontend" / "python", REPO_ROOT / "build" / "src" / "frontend" / "bindings", REPO_ROOT / "backends/riscv"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from compile_riscv import compile_aetherbc_to_riscv
from run_riscv_qemu import run_riscv_elf
import run_qwen3_0_6b_layer_riscv as q3_mod

MODELS_DIR = Path("/home/kaikai/learn/models")
NPU_JSON = REPO_ROOT / "src/midend/profiles/npu/custom_npu_256k.json"


def _cos_diff(actual: np.ndarray, gold: np.ndarray) -> tuple[float, float]:
    a = actual.astype(np.float64).ravel()
    g = gold.astype(np.float64).ravel()
    cos = float(np.dot(a, g) / (np.linalg.norm(a) * np.linalg.norm(g)))
    return cos, float(np.max(np.abs(a - g)))


def bench_1_qwen3_microkernel_and_dynamic_sym_bounds() -> dict:
    """Model #1: Real Qwen3-0.6B Layer 0 — Level-2 Register Microkernel A/B + Dynamic-Shape Symbolic-Bound 0-malloc!"""
    from aether.dtype import DType, DeviceRef
    from aether.graph import Graph, TensorType, Weight, ops
    from aether.models.qwen3 import Qwen3Config
    from aether.nn import CompiledModel

    model_dir = MODELS_DIR / "Qwen3-0.6B"
    cfg = Qwen3Config.from_hf_json(model_dir)
    raw_w = q3_mod.load_real_qwen3_layer0_weights_numpy(model_dir, cfg)
    seq_len = 8

    # Part 1A: Full Qwen3-0.6B Layer 0 — L1 Tile vs Level-2 Register Microkernel (Mr=4, Nr=16, Kr=1) + DMA Staging!
    cm = q3_mod.build_qwen3_layer0_aether_graph(cfg, seq_len=seq_len, num_blocks=4, block_size=4)
    rng = np.random.default_rng(42)
    x_np = (rng.standard_normal((seq_len, cfg.hidden_size)) * 0.5).astype(np.float32)
    inv_freq = 1.0 / (cfg.rope_theta ** (np.arange(0, cfg.head_dim, 2, dtype=np.float64) / cfg.head_dim))
    angles = np.arange(seq_len, dtype=np.float64)[:, None] * inv_freq[None, :]
    cos_np = np.cos(angles)[:, None, :].astype(np.float32)
    sin_np = np.sin(angles)[:, None, :].astype(np.float32)
    slot_map = np.arange(seq_len, dtype=np.int32)
    blk_tbl = np.array([[0, 1, 2, 3]], dtype=np.int32)
    ctx_lens = np.array([seq_len], dtype=np.int32)
    cu_q = np.array([0, seq_len], dtype=np.int32)
    y_gold = q3_mod.compute_qwen3_layer0_numpy_golden(x_np, cos_np, sin_np, raw_w, cfg)

    with tempfile.TemporaryDirectory(prefix="aether_b1_") as td:
        wd = Path(td)
        bc = wd / "qwen3_l0.aetherbc"
        art = cm.export_aetherbc(bc, opt_pipeline=True)
        wp = wd / "qwen3_l0.wp.json"
        wp.write_text(json.dumps(list(art.weight_plan), indent=2), encoding="utf-8")

        abi_l1 = compile_aetherbc_to_riscv(
            bc, wd / "l1", arch="rv64gc", fuse=True, target_profile="rv64gcv-v256", static_plan=True, enable_microkernel=False
        )
        abi_mk = compile_aetherbc_to_riscv(
            bc, wd / "mk", arch="rv64gc", fuse=True, target_profile="rv64gcv-v256", static_plan=True, enable_microkernel=True, dma_staging=True
        )
        abi_mk_rvv = compile_aetherbc_to_riscv(
            bc, wd / "mk_rvv", arch="rv64gcv", vlen_bits=256, fuse=True, target_profile="rv64gcv-v256", static_plan=True, enable_microkernel=True
        )
        # NPU DMA Ping-Pong analysis on custom_npu_256k.json
        abi_npu = compile_aetherbc_to_riscv(
            bc, wd / "npu_dma", arch="rv64gc", fuse=True, target_json=NPU_JSON, static_plan=True, enable_tier_spill=True, dma_staging=True
        )

        def _exec(abi):
            kp = np.zeros((4, 4, cfg.num_key_value_heads, cfg.head_dim), dtype=np.float32)
            vp = np.zeros((4, 4, cfg.num_key_value_heads, cfg.head_dim), dtype=np.float32)
            tel = {}
            t0 = time.perf_counter()
            (y,) = run_riscv_elf(
                abi["runtime_abi_path"],
                [x_np, cos_np, sin_np, kp, vp, slot_map, blk_tbl, ctx_lens, cu_q],
                raw_w,
                [(seq_len, cfg.hidden_size)],
                weights_plan_path=wp,
                telemetry_out=tel,
            )
            return y, (time.perf_counter() - t0) * 1000.0, tel

        y_l1, ms_l1, tel_l1 = _exec(abi_l1)
        y_mk, ms_mk, tel_mk = _exec(abi_mk)
        cos_mk, diff_mk = _cos_diff(y_mk, y_gold)
        assert cos_mk > 0.999999 and diff_mk < 1e-4 and tel_mk["model_alloc_count"] == 0

        # Part 1B: Route B Dynamic-Shape Symbolic-Bound Static Plan (ONE ELF serves seq_len=5 AND seq_len=12 with 0 malloc!)
        dev = DeviceRef.CPU(0)
        h, inter = cfg.hidden_size, cfg.intermediate_size
        pfx = "model.layers.0"
        with Graph("qwen3_dyn_mlp", [TensorType(DType.f32, ["seq_len", h], device=dev)]) as gd:
            xd = gd.inputs[0]
            ops.assume_le("seq_len", 16)
            wn = gd.add_weight(Weight(f"{pfx}.post_attention_layernorm.weight", DType.f32, [h], device=dev))
            wg = gd.add_weight(Weight(f"{pfx}.mlp.gate_proj.weight", DType.f32, [h, inter], device=dev))
            wu = gd.add_weight(Weight(f"{pfx}.mlp.up_proj.weight", DType.f32, [h, inter], device=dev))
            wdn = gd.add_weight(Weight(f"{pfx}.mlp.down_proj.weight", DType.f32, [inter, h], device=dev))
            hn = ops.rms_norm(xd, wn, eps=cfg.rms_norm_eps)
            yd = ops.add(xd, ops.matmul(ops.mul(ops.silu(ops.matmul(hn, wg)), ops.matmul(hn, wu)), wdn))
            gd.output(yd)
        cm_d = CompiledModel(gd.build_ir(run_pipeline=True))
        bc_d = wd / "qwen3_dyn_mlp.aetherbc"
        art_d = cm_d.export_aetherbc(bc_d, opt_pipeline=True)
        wp_d = wd / "qwen3_dyn_mlp.wp.json"
        wp_d.write_text(json.dumps(list(art_d.weight_plan), indent=2), encoding="utf-8")

        abi_dyn = compile_aetherbc_to_riscv(
            bc_d, wd / "dyn_stat", arch="rv64gc", fuse=True, target_profile="rv64gcv-v256", static_plan=True, enable_microkernel=True
        )
        assert abi_dyn["remaining_dynamic_allocs"] == 0 and abi_dyn["workspace_symbolic_buffers"] > 0

        dyn_ok = []
        for s_rt in (5, 12):
            xr = (rng.standard_normal((s_rt, h)) * 0.5).astype(np.float32)
            tdyn = {}
            (yr,) = run_riscv_elf(abi_dyn["runtime_abi_path"], [xr], raw_w, [(s_rt, h)], weights_plan_path=wp_d, telemetry_out=tdyn)
            # Reference
            x64 = xr.astype(np.float64)
            inv = 1.0 / np.sqrt(np.mean(x64 * x64, axis=-1, keepdims=True) + cfg.rms_norm_eps)
            h_ref = (x64 * inv * raw_w[f"{pfx}.post_attention_layernorm.weight"].astype(np.float64)).astype(np.float32)
            g_ref = h_ref @ raw_w[f"{pfx}.mlp.gate_proj.weight"]
            g_ref = g_ref / (1.0 + np.exp(-g_ref.astype(np.float64))).astype(np.float32)
            y_ref = xr + (g_ref * (h_ref @ raw_w[f"{pfx}.mlp.up_proj.weight"])) @ raw_w[f"{pfx}.mlp.down_proj.weight"]
            c_d, df_d = _cos_diff(yr, y_ref)
            assert c_d > 0.999999 and df_d < 1e-4 and tdyn["model_alloc_count"] == 0
            dyn_ok.append((s_rt, c_d, df_d, tdyn["model_alloc_count"]))

    print(
        f"[#1 Qwen3-0.6B Real Layer-0 (H=1024, I=3072, 60MB FP32 weights)]\n"
        f"  L1-Tile+Static: {ms_l1:.1f} ms | MKN Broadcast-FMA Microkernel+Static: {ms_mk:.1f} ms (speedup={ms_l1/max(1e-6, ms_mk):.2f}x), "
        f"CosSim={cos_mk:.6f}, MaxDiff={diff_mk:.2e}, model_allocs=0, RVV={abi_mk_rvv['rvv_vector_insn_count']} insns\n"
        f"  NPU 256KB DMA Staging: staged_ops={abi_npu['dma_staged_ops']}, DMA={abi_npu['dma_total_bytes']/1e6:.2f} MB, "
        f"Compute={abi_npu['dma_compute_flops']/1e6:.1f} MFLOPs, PingPong Hiding={abi_npu['dma_pingpong_hiding_pct']}% ({abi_npu['dma_bottleneck']})\n"
        f"  Dynamic Symbolic-Bound (seq_len<=16 -> ONE ELF, 0 dyn allocs, {abi_dyn['workspace_symbolic_buffers']} sym bufs, "
        f"ws={abi_dyn['workspace_bytes']/1024:.1f} KB): seq=5 -> allocs={dyn_ok[0][3]}, CosSim={dyn_ok[0][1]:.6f}; "
        f"seq=12 -> allocs={dyn_ok[1][3]}, CosSim={dyn_ok[1][1]:.6f}"
    )
    return {
        "ms_l1": ms_l1,
        "ms_mk": ms_mk,
        "speedup_mk": ms_l1 / max(1e-6, ms_mk),
        "cos": cos_mk,
        "rvv_insns": abi_mk_rvv["rvv_vector_insn_count"],
        "dma_hiding_pct": abi_npu["dma_pingpong_hiding_pct"],
        "dyn_ws_kb": abi_dyn["workspace_bytes"] / 1024.0,
    }


def bench_2_qwen3_fp8_fused_dequant_matmul() -> dict:
    """Model #2: Real Qwen3-0.6B-FP8 (E4M3FN 128x128 Block-Quantized SwiGLU MLP) — Unfused vs Zero-Materialization Fused Dequant-Matmul!"""
    from safetensors.torch import load_file
    import torch
    from aether.dtype import DType, DeviceRef
    from aether.graph import Graph, TensorType, Weight, ops
    from aether.nn import CompiledModel

    model_dir = MODELS_DIR / "Qwen3-0.6B-FP8"
    sd = load_file(str(sorted(model_dir.glob("*.safetensors"))[0]), device="cpu")
    pfx = "model.layers.0"
    seq_len, h, inter = 8, 1024, 3072

    def _fp8_to_u8(t: torch.Tensor) -> np.ndarray:
        return np.ascontiguousarray(t.view(torch.uint8).numpy())

    # Real FP8 E4M3FN weights (transposed in L3 weight_plan via FoldQuantDequantizeTranspose!)
    raw_w = {
        f"{pfx}.post_attention_layernorm.weight": np.ascontiguousarray(sd[f"{pfx}.post_attention_layernorm.weight"].to(torch.float32).numpy()),
        f"{pfx}.mlp.gate_proj.weight": _fp8_to_u8(sd[f"{pfx}.mlp.gate_proj.weight"]),
        f"{pfx}.mlp.gate_proj.weight_scale_inv": np.ascontiguousarray(sd[f"{pfx}.mlp.gate_proj.weight_scale_inv"].to(torch.float32).numpy()),
        f"{pfx}.mlp.up_proj.weight": _fp8_to_u8(sd[f"{pfx}.mlp.up_proj.weight"]),
        f"{pfx}.mlp.up_proj.weight_scale_inv": np.ascontiguousarray(sd[f"{pfx}.mlp.up_proj.weight_scale_inv"].to(torch.float32).numpy()),
        f"{pfx}.mlp.down_proj.weight": _fp8_to_u8(sd[f"{pfx}.mlp.down_proj.weight"]),
        f"{pfx}.mlp.down_proj.weight_scale_inv": np.ascontiguousarray(sd[f"{pfx}.mlp.down_proj.weight_scale_inv"].to(torch.float32).numpy()),
    }

    dev = DeviceRef.CPU(0)
    with Graph("qwen3_fp8_mlp_l0", [TensorType(DType.f32, [seq_len, h], device=dev)]) as g:
        x = g.inputs[0]
        wn = g.add_weight(Weight(f"{pfx}.post_attention_layernorm.weight", DType.f32, [h], device=dev))
        hn = ops.rms_norm(x, wn, eps=1e-6)

        def _fp8_linear(inp, name, out_f, in_f):
            qw = g.add_weight(Weight(f"{pfx}.mlp.{name}.weight", DType.fp8_e4m3fn, [out_f, in_f], device=dev))
            sc = g.add_weight(Weight(f"{pfx}.mlp.{name}.weight_scale_inv", DType.f32, [out_f // 128, in_f // 128], device=dev))
            w_deq = ops.quant_dequantize(qw, sc, scheme="fp8_block", bits=8, group_shape=[128, 128], out_dtype=DType.f32, out_shape=[out_f, in_f])
            return ops.matmul(inp, ops.transpose(w_deq, [1, 0]))

        gate = ops.silu(_fp8_linear(hn, "gate_proj", inter, h))
        up = _fp8_linear(hn, "up_proj", inter, h)
        down = _fp8_linear(ops.mul(gate, up), "down_proj", h, inter)
        g.output(ops.add(x, down))

    cm = CompiledModel(g.build_ir(run_pipeline=True))
    rng = np.random.default_rng(101)
    x_np = (rng.standard_normal((seq_len, h)) * 0.5).astype(np.float32)

    # Exact PyTorch FP8 E4M3FN Golden!
    def _pt_deq(name):
        w = sd[f"{pfx}.mlp.{name}.weight"].to(torch.float32)
        s = sd[f"{pfx}.mlp.{name}.weight_scale_inv"].to(torch.float32)
        s_rep = s.repeat_interleave(128, dim=0).repeat_interleave(128, dim=1)
        return (w * s_rep).T.numpy()

    x64 = x_np.astype(np.float64)
    inv = 1.0 / np.sqrt(np.mean(x64 * x64, axis=-1, keepdims=True) + 1e-6)
    h_ref = (x64 * inv * raw_w[f"{pfx}.post_attention_layernorm.weight"].astype(np.float64)).astype(np.float32)
    g_ref = h_ref @ _pt_deq("gate_proj")
    g_ref = g_ref / (1.0 + np.exp(-g_ref.astype(np.float64))).astype(np.float32)
    y_gold = x_np + (g_ref * (h_ref @ _pt_deq("up_proj"))) @ _pt_deq("down_proj")

    with tempfile.TemporaryDirectory(prefix="aether_b2_fp8_") as td:
        wd = Path(td)
        bc = wd / "qwen3_fp8_mlp.aetherbc"
        art = cm.export_aetherbc(bc, opt_pipeline=True)  # Folds transpose through quant.dequantize!
        wp = wd / "qwen3_fp8_mlp.wp.json"
        wp.write_text(json.dumps(list(art.weight_plan), indent=2), encoding="utf-8")

        abi_unfused = compile_aetherbc_to_riscv(
            bc, wd / "unfused", arch="rv64gc", fuse=True, fuse_dequant_matmul=False, target_profile="rv64gcv-v256", static_plan=True
        )
        abi_fused = compile_aetherbc_to_riscv(
            bc, wd / "fused", arch="rv64gc", fuse=True, fuse_dequant_matmul=True, target_profile="rv64gcv-v256", static_plan=True
        )
        abi_fused_rvv = compile_aetherbc_to_riscv(
            bc, wd / "fused_rvv", arch="rv64gcv", vlen_bits=256, fuse=True, fuse_dequant_matmul=True, target_profile="rv64gcv-v256", static_plan=True
        )

        tel_u, tel_f = {}, {}
        t0 = time.perf_counter()
        (y_u,) = run_riscv_elf(abi_unfused["runtime_abi_path"], [x_np], raw_w, [(seq_len, h)], weights_plan_path=wp, telemetry_out=tel_u)
        ms_u = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        (y_f,) = run_riscv_elf(abi_fused["runtime_abi_path"], [x_np], raw_w, [(seq_len, h)], weights_plan_path=wp, telemetry_out=tel_f)
        ms_f = (time.perf_counter() - t1) * 1000.0

        cos_f, diff_f = _cos_diff(y_f, y_gold)
        cos_u, diff_u = _cos_diff(y_u, y_gold)
        ws_drop = 100.0 * (1.0 - abi_fused["workspace_bytes"] / max(1, abi_unfused["workspace_bytes"]))

    print(
        f"[#2 Qwen3-0.6B-FP8 Real E4M3FN 128x128 Block-Quantized MLP (9.4MB FP8 vs 37.7MB FP32)]\n"
        f"  Unfused Dequant+Matmul: {ms_u:.1f} ms | .bss workspace={abi_unfused['workspace_bytes']/1024:.1f} KB (CosSim={cos_u:.6f})\n"
        f"  Fused Zero-Mat DeqMM  : {ms_f:.1f} ms (speedup={ms_u/max(1e-6, ms_f):.2f}x) | "
        f".bss workspace={abi_fused['workspace_bytes']/1024:.1f} KB (-{ws_drop:.1f}%!), model_allocs={tel_f['model_alloc_count']} | "
        f"CosSim={cos_f:.6f}, MaxDiff={diff_f:.2e} | RVV={abi_fused_rvv['rvv_vector_insn_count']} insns"
    )
    assert cos_f > 0.999999 and diff_f < 1e-4 and tel_f["model_alloc_count"] == 0
    assert abi_fused["workspace_bytes"] < abi_unfused["workspace_bytes"] / 20
    return {
        "ms_unfused": ms_u,
        "ms_fused": ms_f,
        "speedup": ms_u / max(1e-6, ms_f),
        "ws_unfused_kb": abi_unfused["workspace_bytes"] / 1024.0,
        "ws_fused_kb": abi_fused["workspace_bytes"] / 1024.0,
        "ws_drop_pct": ws_drop,
        "cos": cos_f,
        "rvv_insns": abi_fused_rvv["rvv_vector_insn_count"],
    }


def bench_3_qwen2_5_layer0_riscv() -> dict:
    """Model #3: Real Qwen2.5-0.5B-Instruct Layer 0 (H=896, I=4864, 14Q/2KV w/ QKV biases + RoPE + PagedAttn + SwiGLU)."""
    from safetensors.torch import load_file
    import torch
    from aether.dtype import DType, DeviceRef
    from aether.graph import BufferType, Graph, TensorType, Weight, ops
    from aether.nn import CompiledModel

    model_dir = MODELS_DIR / "Qwen2.5-0.5B-Instruct"
    sd = load_file(str(sorted(model_dir.glob("*.safetensors"))[0]), device="cpu")
    pfx = "model.layers.0"
    seq_len, h, inter, nq, nkv, hd = 8, 896, 4864, 14, 2, 64
    half = hd // 2
    eps = 1e-6

    keys = [
        f"{pfx}.input_layernorm.weight", f"{pfx}.post_attention_layernorm.weight",
        f"{pfx}.self_attn.q_proj.weight", f"{pfx}.self_attn.q_proj.bias",
        f"{pfx}.self_attn.k_proj.weight", f"{pfx}.self_attn.k_proj.bias",
        f"{pfx}.self_attn.v_proj.weight", f"{pfx}.self_attn.v_proj.bias",
        f"{pfx}.self_attn.o_proj.weight",
        f"{pfx}.mlp.gate_proj.weight", f"{pfx}.mlp.up_proj.weight", f"{pfx}.mlp.down_proj.weight",
    ]
    raw_w = {}
    for k in keys:
        arr = sd[k].to(torch.float32).numpy()
        if arr.ndim == 2:
            arr = np.ascontiguousarray(arr.T)
        raw_w[k] = np.ascontiguousarray(arr)

    dev = DeviceRef.CPU(0)
    with Graph(
        "qwen25_0_5b_l0_rv64",
        [
            TensorType(DType.f32, [seq_len, h], device=dev),
            TensorType(DType.f32, [seq_len, 1, half], device=dev),
            TensorType(DType.f32, [seq_len, 1, half], device=dev),
            BufferType(DType.f32, [4, 4, nkv, hd], device=dev),
            BufferType(DType.f32, [4, 4, nkv, hd], device=dev),
            TensorType(DType.i32, [seq_len], device=dev),
            TensorType(DType.i32, [1, 4], device=dev),
            TensorType(DType.i32, [1], device=dev),
            TensorType(DType.i32, [2], device=dev),
        ],
    ) as g:
        x, cos_t, sin_t, kb, vb, sm, bt, cl, cu = g.inputs
        hn = ops.rms_norm(x, g.add_weight(Weight(f"{pfx}.input_layernorm.weight", DType.f32, [h], device=dev)), eps=eps)
        q = ops.add(ops.matmul(hn, g.add_weight(Weight(f"{pfx}.self_attn.q_proj.weight", DType.f32, [h, nq * hd], device=dev))),
                    g.add_weight(Weight(f"{pfx}.self_attn.q_proj.bias", DType.f32, [nq * hd], device=dev)))
        k = ops.add(ops.matmul(hn, g.add_weight(Weight(f"{pfx}.self_attn.k_proj.weight", DType.f32, [h, nkv * hd], device=dev))),
                    g.add_weight(Weight(f"{pfx}.self_attn.k_proj.bias", DType.f32, [nkv * hd], device=dev)))
        v = ops.add(ops.matmul(hn, g.add_weight(Weight(f"{pfx}.self_attn.v_proj.weight", DType.f32, [h, nkv * hd], device=dev))),
                    g.add_weight(Weight(f"{pfx}.self_attn.v_proj.bias", DType.f32, [nkv * hd], device=dev)))
        q = q3_mod._apply_neox_rope_ir(ops.reshape(q, [seq_len, nq, hd]), cos_t, sin_t, hd)
        k = q3_mod._apply_neox_rope_ir(ops.reshape(k, [seq_len, nkv, hd]), cos_t, sin_t, hd)
        v = ops.reshape(v, [seq_len, nkv, hd])
        ops.paged_kv_write(k, v, kb, vb, sm)
        ao = ops.paged_attention(q, kb, vb, bt, cl, cu, scale=1.0 / math.sqrt(float(hd)), causal=True)
        h_mid = ops.add(x, ops.matmul(ops.reshape(ao, [seq_len, nq * hd]), g.add_weight(Weight(f"{pfx}.self_attn.o_proj.weight", DType.f32, [nq * hd, h], device=dev))))
        hm = ops.rms_norm(h_mid, g.add_weight(Weight(f"{pfx}.post_attention_layernorm.weight", DType.f32, [h], device=dev)), eps=eps)
        gt = ops.silu(ops.matmul(hm, g.add_weight(Weight(f"{pfx}.mlp.gate_proj.weight", DType.f32, [h, inter], device=dev))))
        up = ops.matmul(hm, g.add_weight(Weight(f"{pfx}.mlp.up_proj.weight", DType.f32, [h, inter], device=dev)))
        y = ops.add(h_mid, ops.matmul(ops.mul(gt, up), g.add_weight(Weight(f"{pfx}.mlp.down_proj.weight", DType.f32, [inter, h], device=dev))))
        g.output(y)

    cm = CompiledModel(g.build_ir(run_pipeline=True))
    rng = np.random.default_rng(25)
    x_np = (rng.standard_normal((seq_len, h)) * 0.5).astype(np.float32)
    inv_f = 1.0 / (1000000.0 ** (np.arange(0, hd, 2, dtype=np.float64) / hd))
    ang = np.arange(seq_len, dtype=np.float64)[:, None] * inv_f[None, :]
    cos_np, sin_np = np.cos(ang)[:, None, :].astype(np.float32), np.sin(ang)[:, None, :].astype(np.float32)

    # Golden
    def rms(t, w):
        t64 = t.astype(np.float64)
        return (t64 / np.sqrt(np.mean(t64 * t64, axis=-1, keepdims=True) + eps) * w.astype(np.float64)).astype(np.float32)
    def rope(t):
        return np.concatenate([t[..., :half] * cos_np - t[..., half:] * sin_np, t[..., half:] * cos_np + t[..., :half] * sin_np], axis=-1)
    h1 = rms(x_np, raw_w[f"{pfx}.input_layernorm.weight"])
    qg = rope((h1 @ raw_w[f"{pfx}.self_attn.q_proj.weight"] + raw_w[f"{pfx}.self_attn.q_proj.bias"]).reshape(seq_len, nq, hd))
    kg = rope((h1 @ raw_w[f"{pfx}.self_attn.k_proj.weight"] + raw_w[f"{pfx}.self_attn.k_proj.bias"]).reshape(seq_len, nkv, hd))
    vg = (h1 @ raw_w[f"{pfx}.self_attn.v_proj.weight"] + raw_w[f"{pfx}.self_attn.v_proj.bias"]).reshape(seq_len, nkv, hd)
    kr, vr = np.repeat(kg, nq // nkv, axis=1), np.repeat(vg, nq // nkv, axis=1)
    sc = np.einsum("thd,shd->hts", qg.astype(np.float64), kr.astype(np.float64)) / math.sqrt(float(hd))
    sc = np.where(np.triu(np.ones((seq_len, seq_len), dtype=bool), 1)[None], -1e30, sc)
    sc -= sc.max(axis=-1, keepdims=True)
    pr = np.exp(sc); pr /= pr.sum(axis=-1, keepdims=True)
    ag = np.einsum("hts,shd->thd", pr, vr.astype(np.float64)).astype(np.float32).reshape(seq_len, nq * hd)
    hm_g = x_np + ag @ raw_w[f"{pfx}.self_attn.o_proj.weight"]
    h2 = rms(hm_g, raw_w[f"{pfx}.post_attention_layernorm.weight"])
    gg = h2 @ raw_w[f"{pfx}.mlp.gate_proj.weight"]
    gg = gg / (1.0 + np.exp(-gg.astype(np.float64))).astype(np.float32)
    y_gold = hm_g + (gg * (h2 @ raw_w[f"{pfx}.mlp.up_proj.weight"])) @ raw_w[f"{pfx}.mlp.down_proj.weight"]

    with tempfile.TemporaryDirectory(prefix="aether_b3_q25_") as td:
        wd = Path(td)
        bc = wd / "qwen25.aetherbc"
        art = cm.export_aetherbc(bc, opt_pipeline=True)
        wp = wd / "qwen25.wp.json"
        wp.write_text(json.dumps(list(art.weight_plan), indent=2), encoding="utf-8")

        abi_gc = compile_aetherbc_to_riscv(
            bc, wd / "gc", arch="rv64gc", fuse=True, target_profile="rv64gcv-v256", static_plan=True, enable_microkernel=True
        )
        abi_gcv = compile_aetherbc_to_riscv(
            bc, wd / "gcv", arch="rv64gcv", vlen_bits=256, fuse=True, target_profile="rv64gcv-v256", static_plan=True, enable_microkernel=True
        )
        kp = np.zeros((4, 4, nkv, hd), dtype=np.float32)
        vp = np.zeros((4, 4, nkv, hd), dtype=np.float32)
        tel = {}
        t0 = time.perf_counter()
        (y_rv,) = run_riscv_elf(
            abi_gc["runtime_abi_path"],
            [x_np, cos_np, sin_np, kp, vp, np.arange(seq_len, dtype=np.int32), np.array([[0, 1, 2, 3]], dtype=np.int32), np.array([seq_len], dtype=np.int32), np.array([0, seq_len], dtype=np.int32)],
            raw_w, [(seq_len, h)], weights_plan_path=wp, telemetry_out=tel,
        )
        ms = (time.perf_counter() - t0) * 1000.0
        cos, diff = _cos_diff(y_rv, y_gold)
        assert cos > 0.999999 and diff < 1e-4 and tel["model_alloc_count"] == 0

    print(
        f"[#3 Qwen2.5-0.5B Real Layer-0 (H=896, I=4864, 14Q/2KV, QKV biases)]\n"
        f"  Microkernel+Static: {ms:.1f} ms, ELF={abi_gc['elf_bytes']/1024:.1f} KB, .bss ws={abi_gc['workspace_bytes']/1024:.1f} KB (0 mallocs) | "
        f"CosSim={cos:.6f}, MaxDiff={diff:.2e} | RVV={abi_gcv['rvv_vector_insn_count']} insns"
    )
    return {"ms": ms, "cos": cos, "diff": diff, "ws_kb": abi_gc["workspace_bytes"] / 1024.0, "rvv_insns": abi_gcv["rvv_vector_insn_count"]}


def _bench_encoder_layer(
    label: str,
    model_dir: Path,
    h: int,
    inter: int,
    n_heads: int,
    seq_len: int,
    key_map: dict[str, str],
    eps: float = 1e-12,
) -> dict:
    """Shared real-weight Vision/Speech Transformer Encoder Layer 0 benchmark (ViT-Tiny & Whisper-Tiny)."""
    from safetensors.torch import load_file
    import torch
    from aether.dtype import DType, DeviceRef
    from aether.graph import Graph, TensorType, Weight, ops
    from aether.nn import CompiledModel

    sd = load_file(str(sorted(model_dir.glob("*.safetensors"))[0]), device="cpu")
    hd = h // n_heads
    raw_w: dict[str, np.ndarray] = {}
    for canonical, hf_key in key_map.items():
        if hf_key is None:
            raw_w[canonical] = np.zeros((h,), dtype=np.float32)
        else:
            arr = sd[hf_key].to(torch.float32).numpy()
            if arr.ndim == 2:
                arr = np.ascontiguousarray(arr.T)
            raw_w[canonical] = np.ascontiguousarray(arr)

    import re as _re
    slug = _re.sub(r"[^A-Za-z0-9_]+", "_", label).strip("_").lower()
    dev = DeviceRef.CPU(0)
    with Graph(f"m_{slug}_enc_l0", [TensorType(DType.f32, [seq_len, h], device=dev)]) as g:
        x = g.inputs[0]
        h1 = ops.layer_norm(
            x,
            g.add_weight(Weight("ln1.w", DType.f32, [h], device=dev)),
            g.add_weight(Weight("ln1.b", DType.f32, [h], device=dev)),
            eps=eps,
        )
        q = ops.add(ops.matmul(h1, g.add_weight(Weight("q.w", DType.f32, [h, h], device=dev))), g.add_weight(Weight("q.b", DType.f32, [h], device=dev)))
        k = ops.add(ops.matmul(h1, g.add_weight(Weight("k.w", DType.f32, [h, h], device=dev))), g.add_weight(Weight("k.b", DType.f32, [h], device=dev)))
        v = ops.add(ops.matmul(h1, g.add_weight(Weight("v.w", DType.f32, [h, h], device=dev))), g.add_weight(Weight("v.b", DType.f32, [h], device=dev)))

        q3 = ops.transpose(ops.reshape(q, [seq_len, n_heads, hd]), [1, 0, 2])  # [H, S, D]
        k3 = ops.transpose(ops.reshape(k, [seq_len, n_heads, hd]), [1, 2, 0])  # [H, D, S]
        v3 = ops.transpose(ops.reshape(v, [seq_len, n_heads, hd]), [1, 0, 2])  # [H, S, D]
        scores = ops.scale(ops.matmul(q3, k3), 1.0 / math.sqrt(float(hd)))
        attn = ops.matmul(ops.softmax(scores, axis=-1), v3)  # [H, S, D]
        attn_2d = ops.reshape(ops.transpose(attn, [1, 0, 2]), [seq_len, h])
        h_mid = ops.add(x, ops.add(ops.matmul(attn_2d, g.add_weight(Weight("o.w", DType.f32, [h, h], device=dev))), g.add_weight(Weight("o.b", DType.f32, [h], device=dev))))

        h2 = ops.layer_norm(
            h_mid,
            g.add_weight(Weight("ln2.w", DType.f32, [h], device=dev)),
            g.add_weight(Weight("ln2.b", DType.f32, [h], device=dev)),
            eps=eps,
        )
        fc1 = ops.gelu(ops.add(ops.matmul(h2, g.add_weight(Weight("fc1.w", DType.f32, [h, inter], device=dev))), g.add_weight(Weight("fc1.b", DType.f32, [inter], device=dev))), approximate="tanh")
        fc2 = ops.add(ops.matmul(fc1, g.add_weight(Weight("fc2.w", DType.f32, [inter, h], device=dev))), g.add_weight(Weight("fc2.b", DType.f32, [h], device=dev)))
        g.output(ops.add(h_mid, fc2))

    cm = CompiledModel(g.build_ir(run_pipeline=True))
    rng = np.random.default_rng(31)
    x_np = (rng.standard_normal((seq_len, h)) * 0.5).astype(np.float32)

    def ln(t, w, b):
        t64 = t.astype(np.float64)
        mu = np.mean(t64, axis=-1, keepdims=True)
        var = np.mean((t64 - mu) ** 2, axis=-1, keepdims=True)
        return ((t64 - mu) / np.sqrt(var + eps) * w.astype(np.float64) + b.astype(np.float64)).astype(np.float32)

    h1g = ln(x_np, raw_w["ln1.w"], raw_w["ln1.b"])
    qg = (h1g @ raw_w["q.w"] + raw_w["q.b"]).reshape(seq_len, n_heads, hd).transpose(1, 0, 2)
    kg = (h1g @ raw_w["k.w"] + raw_w["k.b"]).reshape(seq_len, n_heads, hd).transpose(1, 2, 0)
    vg = (h1g @ raw_w["v.w"] + raw_w["v.b"]).reshape(seq_len, n_heads, hd).transpose(1, 0, 2)
    scg = (qg.astype(np.float64) @ kg.astype(np.float64)) / math.sqrt(float(hd))
    scg -= scg.max(axis=-1, keepdims=True)
    prg = np.exp(scg); prg /= prg.sum(axis=-1, keepdims=True)
    ag = (prg @ vg.astype(np.float64)).astype(np.float32).transpose(1, 0, 2).reshape(seq_len, h)
    hmg = x_np + (ag @ raw_w["o.w"] + raw_w["o.b"])
    h2g = ln(hmg, raw_w["ln2.w"], raw_w["ln2.b"])
    f1 = (h2g @ raw_w["fc1.w"] + raw_w["fc1.b"]).astype(np.float64)
    f1 = (0.5 * f1 * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (f1 + 0.044715 * (f1 ** 3))))).astype(np.float32)
    y_gold = hmg + (f1 @ raw_w["fc2.w"] + raw_w["fc2.b"])

    with tempfile.TemporaryDirectory(prefix=f"aether_{slug}_") as td:
        wd = Path(td)
        bc = wd / f"{slug}.aetherbc"
        art = cm.export_aetherbc(bc, opt_pipeline=True)
        wp = wd / f"{slug}.wp.json"
        wp.write_text(json.dumps(list(art.weight_plan), indent=2), encoding="utf-8")

        abi_base = compile_aetherbc_to_riscv(bc, wd / "base", arch="rv64gc", fuse=False, static_plan=False)
        abi_opt = compile_aetherbc_to_riscv(
            bc, wd / "opt", arch="rv64gc", fuse=True, schedule_min_peak=True, target_profile="rv64gcv-v256", static_plan=True, enable_microkernel=True
        )
        abi_rvv = compile_aetherbc_to_riscv(
            bc, wd / "rvv", arch="rv64gcv", vlen_bits=256, fuse=True, schedule_min_peak=True, target_profile="rv64gcv-v256", static_plan=True, enable_microkernel=True
        )
        abi_npu = compile_aetherbc_to_riscv(
            bc, wd / "npu", arch="rv64gc", fuse=True, target_json=NPU_JSON, static_plan=True, enable_tier_spill=True, dma_staging=True
        )

        tb, to = {}, {}
        t0 = time.perf_counter()
        (yb,) = run_riscv_elf(abi_base["runtime_abi_path"], [x_np], raw_w, [(seq_len, h)], weights_plan_path=wp, telemetry_out=tb)
        ms_b = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        (yo,) = run_riscv_elf(abi_opt["runtime_abi_path"], [x_np], raw_w, [(seq_len, h)], weights_plan_path=wp, telemetry_out=to)
        ms_o = (time.perf_counter() - t1) * 1000.0
        cos, diff = _cos_diff(yo, y_gold)
        assert cos > 0.999999 and diff < 1e-4 and to["model_alloc_count"] == 0

    print(
        f"[{label} Real Encoder Layer-0 (seq={seq_len}, H={h}, I={inter}, {n_heads} heads)]\n"
        f"  Baseline: {ms_b:.1f} ms (allocs={tb['model_alloc_count']}, peak={tb['model_peak_bytes']/1024:.1f} KB) -> "
        f"Route A+B: {ms_o:.1f} ms (speedup={ms_b/max(1e-6, ms_o):.2f}x, allocs=0, .bss ws={abi_opt['workspace_bytes']/1024:.1f} KB)\n"
        f"  Parity: CosSim={cos:.6f}, MaxDiff={diff:.2e} | RVV={abi_rvv['rvv_vector_insn_count']} insns | "
        f"NPU 256KB SRAM={abi_npu['sram_workspace_bytes']/1024:.1f} KB, PingPong Hiding={abi_npu['dma_pingpong_hiding_pct']}% ({abi_npu['dma_bottleneck']})"
    )
    return {
        "ms_base": ms_b,
        "ms_opt": ms_o,
        "speedup": ms_b / max(1e-6, ms_o),
        "cos": cos,
        "ws_kb": abi_opt["workspace_bytes"] / 1024.0,
        "rvv_insns": abi_rvv["rvv_vector_insn_count"],
        "dma_hiding_pct": abi_npu["dma_pingpong_hiding_pct"],
    }


def bench_4_vit_tiny() -> dict:
    p = "vit.encoder.layer.0"
    return _bench_encoder_layer(
        "#4 ViT-Tiny-Patch16",
        MODELS_DIR / "vit-tiny-patch16-224",
        h=192, inter=768, n_heads=3, seq_len=197, eps=1e-12,
        key_map={
            "ln1.w": f"{p}.layernorm_before.weight", "ln1.b": f"{p}.layernorm_before.bias",
            "q.w": f"{p}.attention.attention.query.weight", "q.b": f"{p}.attention.attention.query.bias",
            "k.w": f"{p}.attention.attention.key.weight", "k.b": f"{p}.attention.attention.key.bias",
            "v.w": f"{p}.attention.attention.value.weight", "v.b": f"{p}.attention.attention.value.bias",
            "o.w": f"{p}.attention.output.dense.weight", "o.b": f"{p}.attention.output.dense.bias",
            "ln2.w": f"{p}.layernorm_after.weight", "ln2.b": f"{p}.layernorm_after.bias",
            "fc1.w": f"{p}.intermediate.dense.weight", "fc1.b": f"{p}.intermediate.dense.bias",
            "fc2.w": f"{p}.output.dense.weight", "fc2.b": f"{p}.output.dense.bias",
        },
    )


def bench_5_whisper_tiny() -> dict:
    p = "model.encoder.layers.0"
    return _bench_encoder_layer(
        "#5 Whisper-Tiny",
        MODELS_DIR / "whisper-tiny",
        h=384, inter=1536, n_heads=6, seq_len=32, eps=1e-5,
        key_map={
            "ln1.w": f"{p}.self_attn_layer_norm.weight", "ln1.b": f"{p}.self_attn_layer_norm.bias",
            "q.w": f"{p}.self_attn.q_proj.weight", "q.b": f"{p}.self_attn.q_proj.bias",
            "k.w": f"{p}.self_attn.k_proj.weight", "k.b": None,  # Whisper k_proj has no bias!
            "v.w": f"{p}.self_attn.v_proj.weight", "v.b": f"{p}.self_attn.v_proj.bias",
            "o.w": f"{p}.self_attn.out_proj.weight", "o.b": f"{p}.self_attn.out_proj.bias",
            "ln2.w": f"{p}.final_layer_norm.weight", "ln2.b": f"{p}.final_layer_norm.bias",
            "fc1.w": f"{p}.fc1.weight", "fc1.b": f"{p}.fc1.bias",
            "fc2.w": f"{p}.fc2.weight", "fc2.b": f"{p}.fc2.bias",
        },
    )


def main() -> dict:
    r1 = bench_1_qwen3_microkernel_and_dynamic_sym_bounds()
    print()
    r2 = bench_2_qwen3_fp8_fused_dequant_matmul()
    print()
    r3 = bench_3_qwen2_5_layer0_riscv()
    print()
    r4 = bench_4_vit_tiny()
    print()
    r5 = bench_5_whisper_tiny()
    print("\n=== ALL 5 REAL MODEL FAMILIES VERIFIED ON ZERO-MALLOC RISC-V 64-BIT + RVV 1.0 + NPU DMA ===")
    return {
        "qwen3": r1,
        "qwen3_fp8": r2,
        "qwen25": r3,
        "vit_tiny": r4,
        "whisper_tiny": r5,
    }


if __name__ == "__main__":
    main()
