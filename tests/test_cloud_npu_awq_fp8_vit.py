"""
Tests for Pre-Quantized Checkpoint Loaders (AWQ INT4 GEMM & FP8 E4M3 Block-Scaled)
and Vision Transformer (`ViTForImageClassification`) Cloud NPU Compilation (v0.30.0).
"""

import ctypes
import math
import os
import random
import struct

from compiler.backend.npu_weight_packer import (
    DST_FP32,
    SRC_F32,
    _get_compiled_weight_packer_lib,
    packed_tensor_sizes,
)
from compiler.frontend import Graph, OpNode, Tensor
from compiler.frontend.numeric_types import FP8_E4M3_DECODE_LUT
from compiler.ir.target_desc import CloudNpuProfile
from compiler.midend.npu_graph_passes import compile_graph_to_cloud_npu
from runtime.npu_multicore_sim import MultiCoreNpuSimulator
from runtime.npu_simulator import AetherNpuSimulator


def test_1_c99_awq_int4_gemm_unpack_exact():
    """Verifies C99 `npu_pack_awq_tensor` against exact AutoAWQ GEMM order [0,2,4,6,1,3,5,7]."""
    lib = _get_compiled_weight_packer_lib()
    K, N, gs = 16, 16, 8
    order = [0, 2, 4, 6, 1, 3, 5, 7]
    rng = random.Random(101)

    q_true = [[rng.randint(0, 15) for _ in range(N)] for _ in range(K)]
    z_true = [[rng.randint(0, 15) for _ in range(N)] for _ in range(K // gs)]
    sc_true = [[rng.uniform(0.01, 0.2) for _ in range(N)] for _ in range(K // gs)]

    # Pack into AutoAWQ uint32 format
    qw_u32 = []
    for k in range(K):
        for j in range(N // 8):
            word = 0
            for b, o in enumerate(order):
                word |= (q_true[k][j * 8 + o] & 0xF) << (4 * b)
            qw_u32.append(word)
    qz_u32 = []
    for g in range(K // gs):
        for j in range(N // 8):
            word = 0
            for b, o in enumerate(order):
                word |= (z_true[g][j * 8 + o] & 0xF) << (4 * b)
            qz_u32.append(word)
    sc_flat = [v for row in sc_true for v in row]

    qw_raw = struct.pack(f"<{len(qw_u32)}I", *qw_u32)
    qz_raw = struct.pack(f"<{len(qz_u32)}I", *qz_u32)
    sc_raw = struct.pack(f"<{len(sc_flat)}f", *sc_flat)

    data_b, _ = packed_tensor_sizes(K * N, DST_FP32, 32)
    qw_buf = (ctypes.c_uint8 * len(qw_raw)).from_buffer_copy(qw_raw)
    qz_buf = (ctypes.c_uint8 * len(qz_raw)).from_buffer_copy(qz_raw)
    s_buf = (ctypes.c_uint8 * len(sc_raw)).from_buffer_copy(sc_raw)
    dst_buf = (ctypes.c_uint8 * data_b)()
    rc = lib.npu_pack_awq_tensor(
        ctypes.byref(qw_buf), ctypes.byref(qz_buf), ctypes.byref(s_buf), SRC_F32,
        K, N, gs, DST_FP32, 32, ctypes.byref(dst_buf), None,
    )
    assert rc == 0
    out = struct.unpack(f"<{K * N}f", ctypes.string_at(ctypes.addressof(dst_buf), data_b))
    for k in range(K):
        for n in range(N):
            ref = (q_true[k][n] - z_true[k // gs][n]) * sc_true[k // gs][n]
            assert abs(out[k * N + n] - ref) < 1e-6


def test_2_c99_fp8_e4m3_block_dequant_and_transpose_exact():
    """Verifies C99 `npu_pack_fp8_block_tensor` with block scaling and 2D transpose."""
    lib = _get_compiled_weight_packer_lib()
    R, C, br, bc = 16, 16, 8, 8
    rng = random.Random(202)
    # Valid non-NaN FP8 E4M3 codes (0..254 excluding 0x7F and 0xFF)
    valid_codes = [b for b in range(256) if (b & 0x7F) != 0x7F]
    w_codes = [rng.choice(valid_codes) for _ in range(R * C)]
    sc_vals = [rng.uniform(0.5, 2.0) for _ in range((R // br) * (C // bc))]

    w_raw = bytes(w_codes)
    s_raw = struct.pack(f"<{len(sc_vals)}f", *sc_vals)
    data_b, _ = packed_tensor_sizes(R * C, DST_FP32, 32)
    w_buf = (ctypes.c_uint8 * len(w_raw)).from_buffer_copy(w_raw)
    s_buf = (ctypes.c_uint8 * len(s_raw)).from_buffer_copy(s_raw)
    dst_buf = (ctypes.c_uint8 * data_b)()
    rc = lib.npu_pack_fp8_block_tensor(
        ctypes.byref(w_buf), R, C, ctypes.byref(s_buf), SRC_F32, R // br, C // bc,
        br, bc, 1, DST_FP32, 32, ctypes.byref(dst_buf), None,
    )
    assert rc == 0
    out = struct.unpack(f"<{R * C}f", ctypes.string_at(ctypes.addressof(dst_buf), data_b))
    for r in range(R):
        for c in range(C):
            sc = sc_vals[(r // br) * (C // bc) + (c // bc)]
            ref = FP8_E4M3_DECODE_LUT[w_codes[r * C + c]] * sc
            # Transposed: [r, c] -> [c, r]
            assert abs(out[c * R + r] - ref) <= 1e-5 * max(1.0, abs(ref))


def test_3_vit_encoder_block_auto_fusion_and_1c_eq_4c():
    """Verifies a standard-primitive ViT Encoder block (LayerNorm + Bidirectional MHA + GELU FFN)."""
    rng = random.Random(303)
    S, D, I, H = 16, 64, 128, 2
    g = Graph("MiniViT_Block")
    x = Tensor("x", (S, D), "float32")
    g.add_input(x)

    def _c(name, shp, sc=0.2, bias_one=False):
        n = 1
        for d in shp:
            n *= d
        t = Tensor(name, shp, "float32")
        t.initial_value = [1.0 + rng.uniform(-0.1, 0.1) for _ in range(n)] if bias_one else [rng.uniform(-sc, sc) for _ in range(n)]
        g.add_input(t)
        return t

    ln1 = Tensor("ln1", (S, D), "float32")
    g.add_node(OpNode("layernorm", [x, _c("ln1_w", (D,), bias_one=True), _c("ln1_b", (D,), 0.05)], [ln1], name="ln1", attrs={"eps": 1e-12}))
    q_m = Tensor("qm", (S, D), "float32"); g.add_node(OpNode("matmul", [ln1, _c("qw", (D, D))], [q_m], name="q"))
    q = Tensor("q", (S, D), "float32"); g.add_node(OpNode("add", [q_m, _c("qb", (D,), 0.05)], [q], name="qb"))
    k_m = Tensor("km", (S, D), "float32"); g.add_node(OpNode("matmul", [ln1, _c("kw", (D, D))], [k_m], name="k"))
    k = Tensor("k", (S, D), "float32"); g.add_node(OpNode("add", [k_m, _c("kb", (D,), 0.05)], [k], name="kb"))
    v_m = Tensor("vm", (S, D), "float32"); g.add_node(OpNode("matmul", [ln1, _c("vw", (D, D))], [v_m], name="v"))
    v = Tensor("v", (S, D), "float32"); g.add_node(OpNode("add", [v_m, _c("vb", (D,), 0.05)], [v], name="vb"))
    ctx = Tensor("ctx", (S, D), "float32")
    g.add_node(OpNode("attention", [q, k, v], [ctx], name="mha", attrs={"num_heads": H, "num_kv_heads": H, "causal": False}))
    om = Tensor("om", (S, D), "float32"); g.add_node(OpNode("matmul", [ctx, _c("ow", (D, D))], [om], name="o"))
    o = Tensor("o", (S, D), "float32"); g.add_node(OpNode("add", [om, _c("ob", (D,), 0.05)], [o], name="ob"))
    r1 = Tensor("r1", (S, D), "float32"); g.add_node(OpNode("add", [x, o], [r1], name="r1"))
    ln2 = Tensor("ln2", (S, D), "float32")
    g.add_node(OpNode("layernorm", [r1, _c("ln2_w", (D,), bias_one=True), _c("ln2_b", (D,), 0.05)], [ln2], name="ln2", attrs={"eps": 1e-12}))
    f1m = Tensor("f1m", (S, I), "float32"); g.add_node(OpNode("matmul", [ln2, _c("f1w", (D, I))], [f1m], name="f1"))
    f1 = Tensor("f1", (S, I), "float32"); g.add_node(OpNode("add", [f1m, _c("f1b", (I,), 0.05)], [f1], name="f1b"))
    ge = Tensor("ge", (S, I), "float32"); g.add_node(OpNode("gelu", [f1], [ge], name="gelu"))
    f2m = Tensor("f2m", (S, D), "float32"); g.add_node(OpNode("matmul", [ge, _c("f2w", (I, D))], [f2m], name="f2"))
    f2 = Tensor("f2", (S, D), "float32"); g.add_node(OpNode("add", [f2m, _c("f2b", (D,), 0.05)], [f2], name="f2b"))
    y = Tensor("y", (S, D), "float32"); g.add_node(OpNode("add", [r1, f2], [y], name="r2"))
    g.set_outputs([y])

    x_vals = [rng.uniform(-1.0, 1.0) for _ in range(S * D)]
    outs = {}
    for nc in (1, 4):
        import copy
        gc = copy.deepcopy(g)
        art, mrep = compile_graph_to_cloud_npu(gc, profile=CloudNpuProfile(num_cores=nc))
        assert mrep.rewrites_by_pattern.get("MatMulAddRewritePattern", 0) == 6
        tmap = {t.name: t for t in gc.get_all_tensors()}
        if nc == 1:
            sim = AetherNpuSimulator(CloudNpuProfile(num_cores=1), hbm_sim_bytes=mrep.total_hbm_bytes)
            for cname, blob in art.constant_blobs.items():
                sim.write_hbm_bytes(art.tensor_hbm_offsets[cname], blob)
        else:
            sim = MultiCoreNpuSimulator(CloudNpuProfile(num_cores=4), hbm_sim_bytes=mrep.total_hbm_bytes)
            for t in gc.inputs:
                if t.initial_value is not None:
                    sim.write_hbm_f32(t.allocated_offset, list(t.initial_value))
        sim.write_hbm_f32(tmap["x"].allocated_offset, x_vals)
        if nc == 1:
            sim.run_binary(art.binary)
        else:
            sim.run_binaries(art.core_binaries)
        outs[nc] = sim.read_hbm_f32(tmap["y"].allocated_offset, S * D)
    assert max(abs(a - b) for a, b in zip(outs[1], outs[4])) < 1e-5


def test_4_whisper_cross_attention_and_isa_v11_disassembler():
    """Verifies Cross-Attention (Sq != Skv, causal=False), _im2col_1d, and ISA V1.1 disassembler."""
    from compiler.backend.npu_isa import (
        NpuDtype, insn_mat_moe_swiglu, insn_vec_gelu, insn_vec_layernorm, insn_vec_scale,
    )
    from runtime.npu_whisper_runtime import _im2col_1d

    # 1. Verify ISA V1.1 disassembly formatting
    assert "VEC_LAYERNORM" in insn_vec_layernorm(0, 64, 128, 192, M=4, D=64, eps=1e-5, dtype=NpuDtype.FP32).disassemble()
    assert "VEC_GELU" in insn_vec_gelu(0, 64, count=128, dtype=NpuDtype.BF16).disassemble()
    assert "VEC_SCALE" in insn_vec_scale(0, 64, count=128, alpha=0.22, dtype=NpuDtype.BF16).disassemble()
    d_moe = insn_mat_moe_swiglu(0, 64, M=1, H=1024, I=512, num_experts=32, top_k=8, k_start=2, k_end=4).disassemble()
    assert "MAT_MOE_SWIGLU" in d_moe and "[2:4]" in d_moe

    # 2. Verify _im2col_1d output shape for Whisper Conv2 (stride=2, k=3, pad=1)
    col, t_out = _im2col_1d([1.0] * (4 * 16), c_in=4, t_in=16, k=3, stride=2, pad=1)
    assert t_out == 8 and len(col) == 8 * 4 * 3

    # 3. Verify Cross-Attention (Sq=4 != Skv=12, causal=False) bit-exact between 1-core and 4-core
    rng = random.Random(404)
    Sq, Skv, D, H = 4, 12, 64, 2
    g = Graph("Whisper_CrossAttn")
    q = Tensor("q", (Sq, D), "float32"); k = Tensor("k", (Skv, D), "float32"); v = Tensor("v", (Skv, D), "float32")
    g.add_input(q); g.add_input(k); g.add_input(v)
    out = Tensor("out", (Sq, D), "float32")
    g.add_node(OpNode("attention", [q, k, v], [out], name="xattn", attrs={"num_heads": H, "num_kv_heads": H, "causal": False}))
    g.set_outputs([out])

    qv = [rng.uniform(-1, 1) for _ in range(Sq * D)]
    kv = [rng.uniform(-1, 1) for _ in range(Skv * D)]
    vv = [rng.uniform(-1, 1) for _ in range(Skv * D)]
    outs = {}
    for nc in (1, 4):
        import copy
        gc = copy.deepcopy(g)
        art, mrep = compile_graph_to_cloud_npu(gc, profile=CloudNpuProfile(num_cores=nc))
        tmap = {t.name: t for t in gc.get_all_tensors()}
        sim = AetherNpuSimulator(CloudNpuProfile(num_cores=1), hbm_sim_bytes=mrep.total_hbm_bytes) if nc == 1 else MultiCoreNpuSimulator(CloudNpuProfile(num_cores=4), hbm_sim_bytes=mrep.total_hbm_bytes)
        sim.write_hbm_f32(tmap["q"].allocated_offset, qv)
        sim.write_hbm_f32(tmap["k"].allocated_offset, kv)
        sim.write_hbm_f32(tmap["v"].allocated_offset, vv)
        if nc == 1:
            sim.run_binary(art.binary)
        else:
            sim.run_binaries(art.core_binaries)
        outs[nc] = sim.read_hbm_f32(tmap["out"].allocated_offset, Sq * D)
    assert max(abs(a - b) for a, b in zip(outs[1], outs[4])) < 1e-5
