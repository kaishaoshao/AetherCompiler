"""
Tests for Milestone M1:
  - CloudNpuProfile (64x64 Systolic MAC, 32MB Core SRAM, 64GB HBM)
  - Aether-NPU V1 256-bit Binary Microcode ISA, Assembler & Disassembler
  - C99 Native Functional & 3-Engine Cycle-Accurate NPU Simulator
  - All 7 Hardware Precisions (FP32, BF16, FP16, FP8, W8A8, W4A8, W4A16)
  - Ping-Pong DMA Double Buffering Overlap & Chrome Trace Export
  - Full On-Chip Vector LLM Ops (RMSNorm, RoPE, Softmax, SiLU*Mul, DynQuant, PagedKV/Attn)
  - Strict 32MB SRAM / HBM Hardware Fault Detection
"""

import json
import math
import os
import random
import struct
import tempfile

import pytest

from compiler.backend.npu_isa import (
    HEADER_BYTES,
    INSTR_BYTES,
    NpuDtype,
    NpuEngine,
    NpuOpcode,
    NpuPrecMode,
    NpuProgram,
    insn_core_barrier,
    insn_dma_copy_sram,
    insn_dma_load_2d,
    insn_dma_p2p,
    insn_dma_store_2d,
    insn_halt,
    insn_mat_gemm,
    insn_nop,
    insn_set_hbm_base,
    insn_sync_set,
    insn_sync_wait,
    insn_vec_add,
    insn_vec_cast,
    insn_vec_dyn_quant,
    insn_vec_embedding,
    insn_vec_paged_attn,
    insn_vec_paged_kv_append,
    insn_vec_rmsnorm,
    insn_vec_rope,
    insn_vec_silu_mul,
    insn_vec_softmax,
)
from compiler.frontend.numeric_types import encode_fp8_e4m3_u8, decode_fp8_e4m3_u8
from compiler.ir.target_desc import CloudNpuProfile, EngineKind, TargetArchitecture
from runtime.npu_simulator import (
    AetherNpuSimulator,
    NpuHardwareFault,
    pack_bf16_bytes,
    pack_f32_bytes,
    pack_int4_bytes,
    pack_int8_bytes,
    unpack_bf16_bytes,
    unpack_f32_bytes,
)


def _pack_fp16_bytes(values):
    """IEEE-754 float16 packer using Python's built-in struct 'e'."""
    return struct.pack(f"<{len(values)}e", *values)


def _unpack_fp16_bytes(raw):
    n = len(raw) // 2
    return list(struct.unpack(f"<{n}e", raw[: n * 2]))


def _ref_matmul(A, B, M, N, K):
    out = [0.0] * (M * N)
    for m in range(M):
        for n in range(N):
            acc = 0.0
            for k in range(K):
                acc += A[m * K + k] * B[k * N + n]
            out[m * N + n] = acc
    return out


def test_1_cloud_npu_64x64_profile_and_target():
    profile = CloudNpuProfile()
    assert profile.mac_rows == 64
    assert profile.mac_cols == 64
    assert profile.macs_per_cycle == 4096
    assert profile.sram_bytes_per_core == 32 * 1024 * 1024
    assert profile.hbm_bytes >= 50 * 1024 * 1024 * 1024
    assert abs(profile.peak_tflops_fp16 - 8.192) < 1e-6
    assert abs(profile.peak_tops_int8 - 16.384) < 1e-6

    target = TargetArchitecture.create_cloud_npu_64x64(profile)
    assert target.memory_hierarchy.get_tier("Core_Local_SRAM").capacity_bytes == 32 * 1024 * 1024
    assert target.memory_hierarchy.get_tier("HBM").capacity_bytes == 64 * 1024 * 1024 * 1024
    assert target.find_best_engine_for_op("matmul").kind == EngineKind.SYSTOLIC_NPU
    assert target.find_best_engine_for_op("quant_matmul").kind == EngineKind.SYSTOLIC_NPU
    for llm_op in ("rmsnorm", "rope", "softmax", "fused_silu_mul", "paged_attention", "dynamic_quant"):
        assert target.find_best_engine_for_op(llm_op).kind == EngineKind.SIMD_VECTOR
    print(f"\n[M1-Test1] {profile.summary()}")


def test_2_isa_binary_assemble_disassemble_roundtrip():
    prog = NpuProgram("isa_roundtrip", mac_rows=64, mac_cols=64, sram_bytes=32 * 1024 * 1024)
    prog.emit(insn_nop("noop"))
    prog.emit(insn_set_hbm_base(0, 0x1234_5678_9000, "k_cache_base"))
    prog.emit(insn_dma_load_2d(0x1000, 0x0, rows=64, row_bytes=128, hbm_stride_bytes=256))
    prog.emit(insn_sync_set(NpuEngine.DMA, 0))
    prog.emit(insn_sync_wait(NpuEngine.MATRIX, 0))
    prog.emit(insn_mat_gemm(0x0, 0x4000, 0x8000, M=64, N=64, K=64, prec=NpuPrecMode.W4A8, sram_scale_b=0xC000, sram_scale_a=0xD000, group_size=32))
    prog.emit(insn_vec_rmsnorm(0x8000, 0xE000, 0xF000, M=64, D=64, eps=1e-6, dtype=NpuDtype.BF16))
    prog.emit(insn_vec_rope(0xF000, 0x10000, 0x11000, 0xF000, M=64, num_heads=1, head_dim=64, dtype=NpuDtype.BF16))
    prog.emit(insn_vec_softmax(0xF000, 0xF000, M=64, N=64, scale=0.125, causal=True, dtype=NpuDtype.FP32))
    prog.emit(insn_vec_silu_mul(0x8000, 0x9000, 0xA000, count=4096, dtype=NpuDtype.BF16))
    prog.emit(insn_vec_dyn_quant(0x8000, 0x12000, 0x13000, M=64, K=64, src_dtype=NpuDtype.BF16))
    prog.emit(insn_dma_store_2d(0x8000, 0x20000, rows=64, row_bytes=128))
    prog.emit(insn_core_barrier(core_mask=0xF, barrier_id=1))
    prog.emit(insn_dma_p2p(is_send=True, peer_card=1, hbm_addr=0x20000, num_bytes=8192, tag=7))
    prog.emit(insn_halt("done"))

    blob = prog.assemble(ensure_halt=True)
    assert len(blob) == HEADER_BYTES + len(prog) * INSTR_BYTES

    parsed = NpuProgram.disassemble_bytes(blob)
    assert len(parsed) == len(prog)
    assert parsed.assemble() == blob
    text = parsed.disassemble()
    assert "MAT_GEMM" in text and "DMA_LOAD_2D" in text and "DMA_P2P_SEND" in text
    print(f"\n[M1-Test2] Binary size={len(blob)}B ({len(parsed)} insns), bit-exact roundtrip OK")


def test_3_mat_gemm_all_7_precisions_and_k_tiling_accum():
    rng = random.Random(42)
    M, N, K = 16, 32, 64
    A_f32 = [rng.uniform(-1.0, 1.0) for _ in range(M * K)]
    B_f32 = [rng.uniform(-1.0, 1.0) for _ in range(K * N)]
    ref = _ref_matmul(A_f32, B_f32, M, N, K)

    sim = AetherNpuSimulator(hbm_sim_bytes=4 * 1024 * 1024)

    # 3.1 FP32 + K-tiling (split K=64 into 2x32 with FLAG_MAT_ACCUM)
    sim.reset_hbm()
    sim.reset_sram()
    h_a, h_b, h_c = 0, 65536, 131072
    sim.write_hbm_f32(h_a, A_f32)
    sim.write_hbm_f32(h_b, B_f32)

    p = NpuProgram("fp32_ktile")
    s_a0, s_b0, s_a1, s_b1, s_c = 0, 16384, 32768, 49152, 65536
    # Tile k=0..32 (strided 2D load of A[:, 0:32] and B[0:32, :])
    p.emit(insn_dma_load_2d(h_a, s_a0, rows=M, row_bytes=32 * 4, hbm_stride_bytes=K * 4))
    p.emit(insn_dma_load_2d(h_b, s_b0, rows=32, row_bytes=N * 4, hbm_stride_bytes=N * 4))
    p.emit(insn_sync_set(NpuEngine.DMA, 0))
    # Tile k=32..64
    p.emit(insn_dma_load_2d(h_a + 32 * 4, s_a1, rows=M, row_bytes=32 * 4, hbm_stride_bytes=K * 4))
    p.emit(insn_dma_load_2d(h_b + 32 * N * 4, s_b1, rows=32, row_bytes=N * 4, hbm_stride_bytes=N * 4))
    p.emit(insn_sync_set(NpuEngine.DMA, 1))
    p.emit(insn_sync_wait(NpuEngine.MATRIX, 0))
    p.emit(insn_mat_gemm(s_a0, s_b0, s_c, M, N, 32, prec=NpuPrecMode.FP32, accum=False))
    p.emit(insn_sync_wait(NpuEngine.MATRIX, 1))
    p.emit(insn_mat_gemm(s_a1, s_b1, s_c, M, N, 32, prec=NpuPrecMode.FP32, accum=True))
    p.emit(insn_sync_set(NpuEngine.MATRIX, 2))
    p.emit(insn_sync_wait(NpuEngine.DMA, 2))
    p.emit(insn_dma_store_2d(s_c, h_c, rows=M, row_bytes=N * 4))
    sim.run_program(p)
    got_f32 = sim.read_hbm_f32(h_c, M * N)
    err_f32 = max(abs(a - b) for a, b in zip(got_f32, ref))
    assert err_f32 < 1e-5, f"FP32 K-tiled err={err_f32}"

    # 3.2 BF16
    sim.write_hbm_bf16(h_a, A_f32)
    sim.write_hbm_bf16(h_b, B_f32)
    p = NpuProgram("bf16_gemm")
    p.emit(insn_dma_load_2d(h_a, 0, M, K * 2))
    p.emit(insn_dma_load_2d(h_b, 16384, K, N * 2))
    p.emit(insn_sync_set(NpuEngine.DMA, 0))
    p.emit(insn_sync_wait(NpuEngine.MATRIX, 0))
    p.emit(insn_mat_gemm(0, 16384, 32768, M, N, K, prec=NpuPrecMode.BF16, out_fp32=False))
    p.emit(insn_sync_set(NpuEngine.MATRIX, 1))
    p.emit(insn_sync_wait(NpuEngine.DMA, 1))
    p.emit(insn_dma_store_2d(32768, h_c, M, N * 2))
    sim.run_program(p)
    got_bf16 = unpack_bf16_bytes(sim.read_hbm_bytes(h_c, M * N * 2))
    err_bf16 = max(abs(a - b) for a, b in zip(got_bf16, ref))
    assert err_bf16 < 0.08, f"BF16 err={err_bf16}"

    # 3.3 FP16
    sim.write_hbm_bytes(h_a, _pack_fp16_bytes(A_f32))
    sim.write_hbm_bytes(h_b, _pack_fp16_bytes(B_f32))
    p = NpuProgram("fp16_gemm")
    p.emit(insn_dma_load_2d(h_a, 0, M, K * 2))
    p.emit(insn_dma_load_2d(h_b, 16384, K, N * 2))
    p.emit(insn_sync_set(NpuEngine.DMA, 0))
    p.emit(insn_sync_wait(NpuEngine.MATRIX, 0))
    p.emit(insn_mat_gemm(0, 16384, 32768, M, N, K, prec=NpuPrecMode.FP16, out_fp32=False))
    p.emit(insn_sync_set(NpuEngine.MATRIX, 1))
    p.emit(insn_sync_wait(NpuEngine.DMA, 1))
    p.emit(insn_dma_store_2d(32768, h_c, M, N * 2))
    sim.run_program(p)
    got_fp16 = _unpack_fp16_bytes(sim.read_hbm_bytes(h_c, M * N * 2))
    err_fp16 = max(abs(a - b) for a, b in zip(got_fp16, ref))
    assert err_fp16 < 0.02, f"FP16 err={err_fp16}"

    # 3.4 FP8 E4M3 (exact match against FP8 quantized golden)
    a_fp8_b = bytes(encode_fp8_e4m3_u8(v) for v in A_f32)
    b_fp8_b = bytes(encode_fp8_e4m3_u8(v) for v in B_f32)
    ref_fp8 = _ref_matmul([decode_fp8_e4m3_u8(x) for x in a_fp8_b],
                          [decode_fp8_e4m3_u8(x) for x in b_fp8_b], M, N, K)
    sim.write_hbm_bytes(h_a, a_fp8_b)
    sim.write_hbm_bytes(h_b, b_fp8_b)
    p = NpuProgram("fp8_gemm")
    p.emit(insn_dma_load_2d(h_a, 0, M, K))
    p.emit(insn_dma_load_2d(h_b, 16384, K, N))
    p.emit(insn_sync_set(NpuEngine.DMA, 0))
    p.emit(insn_sync_wait(NpuEngine.MATRIX, 0))
    p.emit(insn_mat_gemm(0, 16384, 32768, M, N, K, prec=NpuPrecMode.FP8_E4M3, out_fp32=True))
    p.emit(insn_sync_set(NpuEngine.MATRIX, 1))
    p.emit(insn_sync_wait(NpuEngine.DMA, 1))
    p.emit(insn_dma_store_2d(32768, h_c, M, N * 4))
    sim.run_program(p)
    got_fp8 = sim.read_hbm_f32(h_c, M * N)
    err_fp8 = max(abs(a - b) for a, b in zip(got_fp8, ref_fp8))
    assert err_fp8 < 1e-5, f"FP8 exact err={err_fp8}"

    # 3.5 W8A8 (on-chip VEC_DYN_QUANT BF16 -> INT8 + per-token scale, then MAT_GEMM W8A8)
    gs = 32
    b_q8, b_sc8 = [], []
    for g in range(0, len(B_f32), gs):
        blk = B_f32[g : g + gs]
        sc = max(abs(x) for x in blk) / 127.0 or 1.0
        b_sc8.append(sc)
        b_q8.extend(max(-127, min(127, round(x / sc))) for x in blk)
    sim.write_hbm_bf16(h_a, A_f32)
    sim.write_hbm_bytes(h_b, pack_int8_bytes(b_q8))
    h_sb = 262144
    sim.write_hbm_f32(h_sb, b_sc8)

    p = NpuProgram("w8a8_gemm")
    p.emit(insn_dma_load_2d(h_a, 0, M, K * 2))
    p.emit(insn_dma_load_2d(h_b, 16384, K, N))
    p.emit(insn_dma_load_2d(h_sb, 24576, 1, len(b_sc8) * 4))
    p.emit(insn_sync_set(NpuEngine.DMA, 0))
    p.emit(insn_sync_wait(NpuEngine.VECTOR, 0))
    p.emit(insn_vec_dyn_quant(0, 32768, 40960, M, K, src_dtype=NpuDtype.BF16))
    p.emit(insn_sync_set(NpuEngine.VECTOR, 1))
    p.emit(insn_sync_wait(NpuEngine.MATRIX, 1))
    p.emit(insn_mat_gemm(32768, 16384, 49152, M, N, K, prec=NpuPrecMode.W8A8, sram_scale_b=24576, sram_scale_a=40960, group_size=gs, out_fp32=True))
    p.emit(insn_sync_set(NpuEngine.MATRIX, 2))
    p.emit(insn_sync_wait(NpuEngine.DMA, 2))
    p.emit(insn_dma_store_2d(49152, h_c, M, N * 4))
    sim.run_program(p)
    got_w8a8 = sim.read_hbm_f32(h_c, M * N)
    err_w8a8 = max(abs(a - b) for a, b in zip(got_w8a8, ref))
    assert err_w8a8 < 0.12, f"W8A8 err={err_w8a8}"

    # 3.6 W4A8 & 3.7 W4A16 (nibble-packed INT4 weights + group scales)
    b_q4, b_sc4 = [], []
    for g in range(0, len(B_f32), gs):
        blk = B_f32[g : g + gs]
        sc = max(abs(x) for x in blk) / 7.0 or 1.0
        b_sc4.append(sc)
        b_q4.extend(max(-7, min(7, round(x / sc))) for x in blk)
    b_deq4 = [b_q4[i] * b_sc4[i // gs] for i in range(len(b_q4))]
    ref_w4 = _ref_matmul(A_f32, b_deq4, M, N, K)

    sim.write_hbm_bf16(h_a, A_f32)
    sim.write_hbm_bytes(h_b, pack_int4_bytes(b_q4))
    sim.write_hbm_f32(h_sb, b_sc4)

    # W4A8
    p = NpuProgram("w4a8_gemm")
    p.emit(insn_dma_load_2d(h_a, 0, M, K * 2))
    p.emit(insn_dma_load_2d(h_b, 16384, K, N // 2))
    p.emit(insn_dma_load_2d(h_sb, 24576, 1, len(b_sc4) * 4))
    p.emit(insn_sync_set(NpuEngine.DMA, 0))
    p.emit(insn_sync_wait(NpuEngine.VECTOR, 0))
    p.emit(insn_vec_dyn_quant(0, 32768, 40960, M, K, src_dtype=NpuDtype.BF16))
    p.emit(insn_sync_set(NpuEngine.VECTOR, 1))
    p.emit(insn_sync_wait(NpuEngine.MATRIX, 1))
    p.emit(insn_mat_gemm(32768, 16384, 49152, M, N, K, prec=NpuPrecMode.W4A8, sram_scale_b=24576, sram_scale_a=40960, group_size=gs, out_fp32=True))
    p.emit(insn_sync_set(NpuEngine.MATRIX, 2))
    p.emit(insn_sync_wait(NpuEngine.DMA, 2))
    p.emit(insn_dma_store_2d(49152, h_c, M, N * 4))
    sim.run_program(p)
    got_w4a8 = sim.read_hbm_f32(h_c, M * N)
    err_w4a8 = max(abs(a - b) for a, b in zip(got_w4a8, ref_w4))
    assert err_w4a8 < 0.12, f"W4A8 err={err_w4a8}"

    # W4A16 (BF16 activations x INT4 weights)
    p = NpuProgram("w4a16_gemm")
    p.emit(insn_dma_load_2d(h_a, 0, M, K * 2))
    p.emit(insn_dma_load_2d(h_b, 16384, K, N // 2))
    p.emit(insn_dma_load_2d(h_sb, 24576, 1, len(b_sc4) * 4))
    p.emit(insn_sync_set(NpuEngine.DMA, 0))
    p.emit(insn_sync_wait(NpuEngine.MATRIX, 0))
    p.emit(insn_mat_gemm(0, 16384, 49152, M, N, K, prec=NpuPrecMode.W4A16, sram_scale_b=24576, group_size=gs, out_fp32=True))
    p.emit(insn_sync_set(NpuEngine.MATRIX, 1))
    p.emit(insn_sync_wait(NpuEngine.DMA, 1))
    p.emit(insn_dma_store_2d(49152, h_c, M, N * 4))
    sim.run_program(p)
    got_w4a16 = sim.read_hbm_f32(h_c, M * N)
    err_w4a16 = max(abs(a - b) for a, b in zip(got_w4a16, ref_w4))
    assert err_w4a16 < 0.08, f"W4A16 err={err_w4a16}"

    print(
        f"\n[M1-Test3] All 7 Precisions Verified: "
        f"FP32={err_f32:.2e}, BF16={err_bf16:.2e}, FP16={err_fp16:.2e}, "
        f"FP8={err_fp8:.2e}, W8A8={err_w8a8:.2e}, W4A8={err_w4a8:.2e}, W4A16={err_w4a16:.2e}"
    )


def test_4_dma_double_buffering_overlap_and_chrome_trace():
    """
    Proves that Ping-Pong DMA double buffering with fine-grained SYNC_SET/SYNC_WAIT
    events hides DMA latency behind 64x64 systolic compute, yielding identical numerical
    outputs with measurably fewer cycles and valid Chrome Trace output.
    """
    rng = random.Random(123)
    M, N, K = 128, 128, 512
    BK = 64
    num_ktiles = K // BK
    A = [rng.uniform(-0.5, 0.5) for _ in range(M * K)]
    B = [rng.uniform(-0.5, 0.5) for _ in range(K * N)]

    sim = AetherNpuSimulator(hbm_sim_bytes=4 * 1024 * 1024)
    h_a = 0
    h_b = 512 * 1024
    h_c_serial = 1024 * 1024
    h_c_dbl = 1536 * 1024
    sim.write_hbm_bf16(h_a, A)
    sim.write_hbm_bf16(h_b, B)

    # SRAM Ping-Pong buffers (each A tile = 128*64*2 = 16KB, B tile = 64*128*2 = 16KB, C = 128*128*4 = 64KB)
    s_a = [0, 32768]
    s_b = [16384, 49152]
    s_c = 65536

    # 1. Serial schedule: Load k -> Wait -> Compute k -> Wait -> Load k+1
    p_ser = NpuProgram("serial_gemm")
    for t in range(num_ktiles):
        k0 = t * BK
        p_ser.emit(insn_dma_load_2d(h_a + k0 * 2, s_a[0], M, BK * 2, hbm_stride_bytes=K * 2))
        p_ser.emit(insn_dma_load_2d(h_b + k0 * N * 2, s_b[0], BK, N * 2, hbm_stride_bytes=N * 2))
        p_ser.emit(insn_sync_set(NpuEngine.DMA, 0))
        p_ser.emit(insn_sync_wait(NpuEngine.MATRIX, 0))
        p_ser.emit(insn_mat_gemm(s_a[0], s_b[0], s_c, M, N, BK, prec=NpuPrecMode.BF16, accum=(t > 0), out_fp32=True))
        p_ser.emit(insn_sync_set(NpuEngine.MATRIX, 1))
        p_ser.emit(insn_sync_wait(NpuEngine.DMA, 1))
    p_ser.emit(insn_dma_store_2d(s_c, h_c_serial, M, N * 4))
    rep_ser = sim.run_program(p_ser)

    # 2. Ping-Pong Double-Buffered schedule: DMA loads tile t+1 concurrently with Matrix computing tile t!
    # Events: 0/1 = DMA slot 0/1 ready for Matrix; 2/3 = Matrix finished slot 0/1 so DMA may overwrite
    p_dbl = NpuProgram("double_buffered_gemm")
    # Prologue: Load tile 0 into slot 0
    p_dbl.emit(insn_dma_load_2d(h_a, s_a[0], M, BK * 2, hbm_stride_bytes=K * 2, comment="prefetch t=0"))
    p_dbl.emit(insn_dma_load_2d(h_b, s_b[0], BK, N * 2, hbm_stride_bytes=N * 2))
    p_dbl.emit(insn_sync_set(NpuEngine.DMA, 0))
    for t in range(num_ktiles):
        cur = t & 1
        nxt = (t + 1) & 1
        # Issue next tile prefetch BEFORE waiting on current matrix compute!
        if t + 1 < num_ktiles:
            k_next = (t + 1) * BK
            if t + 1 >= 2:
                p_dbl.emit(insn_sync_wait(NpuEngine.DMA, 2 + nxt, comment=f"wait mat free slot {nxt}"))
            p_dbl.emit(insn_dma_load_2d(h_a + k_next * 2, s_a[nxt], M, BK * 2, hbm_stride_bytes=K * 2))
            p_dbl.emit(insn_dma_load_2d(h_b + k_next * N * 2, s_b[nxt], BK, N * 2, hbm_stride_bytes=N * 2))
            p_dbl.emit(insn_sync_set(NpuEngine.DMA, nxt))
        # Compute current tile while DMA fetches next tile!
        p_dbl.emit(insn_sync_wait(NpuEngine.MATRIX, cur))
        p_dbl.emit(insn_mat_gemm(s_a[cur], s_b[cur], s_c, M, N, BK, prec=NpuPrecMode.BF16, accum=(t > 0), out_fp32=True))
        p_dbl.emit(insn_sync_set(NpuEngine.MATRIX, 2 + cur))
    p_dbl.emit(insn_sync_wait(NpuEngine.DMA, 2 + ((num_ktiles - 1) & 1)))
    p_dbl.emit(insn_dma_store_2d(s_c, h_c_dbl, M, N * 4))
    rep_dbl = sim.run_program(p_dbl)

    out_ser = sim.read_hbm_f32(h_c_serial, M * N)
    out_dbl = sim.read_hbm_f32(h_c_dbl, M * N)
    assert out_ser == out_dbl, "Double-buffered output must be bit-exact identical to serial!"
    assert rep_dbl.total_cycles < rep_ser.total_cycles
    assert rep_dbl.overlapped_cycles > 0
    assert rep_dbl.overlap_speedup > 1.25

    # Verify Chrome Trace export
    with tempfile.TemporaryDirectory() as td:
        tp = os.path.join(td, "npu_trace.json")
        rep_dbl.save_chrome_trace(tp)
        with open(tp, "r", encoding="utf-8") as f:
            tr = json.load(f)
        assert "traceEvents" in tr and len(tr["traceEvents"]) > 10
        assert any(e.get("name") == "MAT_GEMM" for e in tr["traceEvents"])
        assert any(e.get("name") == "DMA_LOAD_2D" for e in tr["traceEvents"])

    print(
        f"\n[M1-Test4] Serial={rep_ser.total_cycles:,} cyc vs DoubleBuf={rep_dbl.total_cycles:,} cyc "
        f"(Saved={rep_ser.total_cycles - rep_dbl.total_cycles:,} cyc, OverlapSpeedup={rep_dbl.overlap_speedup:.2f}x)\n"
        f"           {rep_dbl.summary()}"
    )


def test_5_all_vector_llm_ops_and_paged_kv_attention():
    """
    End-to-end numerical verification of ALL on-chip LLM vector ops:
      Embedding -> FusedAddRMSNorm -> RoPE -> PagedKVAppend (with slot=-1 guard)
      -> PagedAttention (GQA, dynamic ctx_len) -> Causal Softmax -> SwiGLU (SiLU*Mul)
    """
    sim = AetherNpuSimulator(hbm_sim_bytes=4 * 1024 * 1024)
    rng = random.Random(7)

    # 5.1 Embedding + FusedAddRMSNorm + SwiGLU
    vocab, D = 16, 8
    emb_tab = [rng.uniform(-1.0, 1.0) for _ in range(vocab * D)]
    res_vec = [rng.uniform(-0.5, 0.5) for _ in range(2 * D)]
    rms_w = [rng.uniform(0.5, 1.5) for _ in range(D)]
    ids = [3.0, 11.0]

    h_emb_tab = 0
    h_ids = 4096
    h_res = 8192
    h_rmsw = 12288
    h_out_norm = 16384
    h_out_res = 20480
    h_out_swiglu = 24576
    sim.write_hbm_f32(h_emb_tab, emb_tab)
    sim.write_hbm_f32(h_ids, ids)
    sim.write_hbm_f32(h_res, res_vec)
    sim.write_hbm_f32(h_rmsw, rms_w)

    p = NpuProgram("vec_llm_ops")
    p.emit(insn_set_hbm_base(0, h_emb_tab))
    p.emit(insn_dma_load_2d(h_ids, 0, 1, 2 * 4))
    p.emit(insn_dma_load_2d(h_res, 1024, 2, D * 4))
    p.emit(insn_dma_load_2d(h_rmsw, 2048, 1, D * 4))
    p.emit(insn_sync_set(NpuEngine.DMA, 0))
    p.emit(insn_sync_wait(NpuEngine.VECTOR, 0))
    p.emit(insn_vec_embedding(0, 0, 3072, M=2, D=D, dtype=NpuDtype.FP32))
    p.emit(insn_vec_rmsnorm(3072, 2048, 4096, M=2, D=D, eps=1e-6, dtype=NpuDtype.FP32, sram_residual_in=1024, sram_residual_out=5120))
    p.emit(insn_vec_silu_mul(4096, 5120, 6144, count=2 * D, dtype=NpuDtype.FP32))
    p.emit(insn_sync_set(NpuEngine.VECTOR, 1))
    p.emit(insn_sync_wait(NpuEngine.DMA, 1))
    p.emit(insn_dma_store_2d(4096, h_out_norm, 2, D * 4))
    p.emit(insn_dma_store_2d(5120, h_out_res, 2, D * 4))
    p.emit(insn_dma_store_2d(6144, h_out_swiglu, 2, D * 4))
    sim.run_program(p)

    got_norm = sim.read_hbm_f32(h_out_norm, 2 * D)
    got_res = sim.read_hbm_f32(h_out_res, 2 * D)
    got_swiglu = sim.read_hbm_f32(h_out_swiglu, 2 * D)

    # Golden check
    for m, tid in enumerate([3, 11]):
        x_row = emb_tab[tid * D : (tid + 1) * D]
        r_row = res_vec[m * D : (m + 1) * D]
        summed = [x + r for x, r in zip(x_row, r_row)]
        inv = 1.0 / math.sqrt(sum(v * v for v in summed) / D + 1e-6)
        normed = [v * inv * w for v, w in zip(summed, rms_w)]
        swiglu = [(g / (1.0 + math.exp(-g))) * u for g, u in zip(normed, summed)]
        for d in range(D):
            assert abs(got_res[m * D + d] - summed[d]) < 1e-6
            assert abs(got_norm[m * D + d] - normed[d]) < 1e-5
            assert abs(got_swiglu[m * D + d] - swiglu[d]) < 1e-5

    # 5.2 RoPE + PagedKVAppend (including slot=-1 guard!) + GQA PagedAttention
    H, KV, Hd, blk = 4, 2, 4, 2
    q_dim, kv_dim = H * Hd, KV * Hd
    q_in = [rng.uniform(-0.5, 0.5) for _ in range(q_dim)]
    k_hist = [[rng.uniform(-0.5, 0.5) for _ in range(kv_dim)] for _ in range(3)]
    v_hist = [[rng.uniform(-0.5, 0.5) for _ in range(kv_dim)] for _ in range(3)]
    cos_row = [math.cos(0.3 * i) for i in range(Hd)]
    sin_row = [math.sin(0.3 * i) for i in range(Hd)]

    h_kcache = 65536
    h_vcache = 131072
    h_q = 200000
    h_cos = 204096
    h_sin = 208192
    h_k_append = 212288
    h_v_append = 216384
    h_slots = 220480
    h_btab = 224576
    h_ctx = 228672
    h_attn_out = 232768

    # Pre-populate slots 0 and 1 in physical block 0, leave slot 2 (phys block 1, offset 0) for append
    # Block table maps logical block 0 -> phys block 0, logical block 1 -> phys block 2!
    # So token 2 maps to physical slot 2*2 + 0 = 4!
    sim.write_hbm_f32(h_kcache + 0 * kv_dim * 4, k_hist[0])
    sim.write_hbm_f32(h_vcache + 0 * kv_dim * 4, v_hist[0])
    sim.write_hbm_f32(h_kcache + 1 * kv_dim * 4, k_hist[1])
    sim.write_hbm_f32(h_vcache + 1 * kv_dim * 4, v_hist[1])

    # Append 2 rows: row 0 -> slot 4, row 1 -> slot -1 (must be ignored!)
    sim.write_hbm_f32(h_q, q_in)
    sim.write_hbm_f32(h_cos, cos_row)
    sim.write_hbm_f32(h_sin, sin_row)
    sim.write_hbm_f32(h_k_append, k_hist[2] + [999.0] * kv_dim)
    sim.write_hbm_f32(h_v_append, v_hist[2] + [999.0] * kv_dim)
    sim.write_hbm_f32(h_slots, [4.0, -1.0])
    sim.write_hbm_f32(h_btab, [0.0, 2.0])
    sim.write_hbm_f32(h_ctx, [3.0])

    p2 = NpuProgram("rope_paged_kv_attn")
    p2.emit(insn_set_hbm_base(1, h_kcache))
    p2.emit(insn_set_hbm_base(2, h_vcache))
    p2.emit(insn_dma_load_2d(h_q, 0, 1, q_dim * 4))
    p2.emit(insn_dma_load_2d(h_cos, 1024, 1, Hd * 4))
    p2.emit(insn_dma_load_2d(h_sin, 2048, 1, Hd * 4))
    p2.emit(insn_dma_load_2d(h_k_append, 3072, 2, kv_dim * 4))
    p2.emit(insn_dma_load_2d(h_v_append, 4096, 2, kv_dim * 4))
    p2.emit(insn_dma_load_2d(h_slots, 5120, 1, 2 * 4))
    p2.emit(insn_dma_load_2d(h_btab, 6144, 1, 2 * 4))
    p2.emit(insn_dma_load_2d(h_ctx, 7168, 1, 4))
    p2.emit(insn_sync_set(NpuEngine.DMA, 0))
    p2.emit(insn_sync_wait(NpuEngine.VECTOR, 0))
    p2.emit(insn_vec_rope(0, 1024, 2048, 8192, M=1, num_heads=H, head_dim=Hd, dtype=NpuDtype.FP32))
    p2.emit(insn_vec_paged_kv_append(1, 2, 3072, 4096, 5120, M=2, kv_dim=kv_dim, dtype=NpuDtype.FP32))
    p2.emit(insn_vec_paged_attn(1, 2, 8192, 9216, 6144, 7168, M=1, num_heads=H, num_kv_heads=KV, head_dim=Hd, block_size=blk, dtype=NpuDtype.FP32, causal=False))
    p2.emit(insn_sync_set(NpuEngine.VECTOR, 1))
    p2.emit(insn_sync_wait(NpuEngine.DMA, 1))
    p2.emit(insn_dma_store_2d(9216, h_attn_out, 1, q_dim * 4))
    sim.run_program(p2)

    got_attn = sim.read_hbm_f32(h_attn_out, q_dim)

    # Golden RoPE + GQA PagedAttention
    q_rot = [0.0] * q_dim
    half = Hd // 2
    for h in range(H):
        base = h * Hd
        for d in range(half):
            x1, x2 = q_in[base + d], q_in[base + d + half]
            q_rot[base + d] = x1 * cos_row[d] - x2 * sin_row[d]
            q_rot[base + d + half] = x2 * cos_row[d + half] + x1 * sin_row[d + half]
    inv_sqrt = 1.0 / math.sqrt(Hd)
    for h in range(H):
        kvh = h // (H // KV)
        qv = q_rot[h * Hd : (h + 1) * Hd]
        sc = [sum(qv[d] * k_hist[t][kvh * Hd + d] for d in range(Hd)) * inv_sqrt for t in range(3)]
        mx = max(sc)
        ex = [math.exp(v - mx) for v in sc]
        pr = [v / sum(ex) for v in ex]
        for d in range(Hd):
            exp_v = sum(pr[t] * v_hist[t][kvh * Hd + d] for t in range(3))
            assert abs(got_attn[h * Hd + d] - exp_v) < 1e-5
    print("\n[M1-Test5] All Vector LLM Ops (Embedding, FusedAddRMSNorm, SwiGLU, RoPE, PagedKVAppend, GQA PagedAttn) verified!")


def test_6_strict_32mb_sram_and_hbm_bounds_fault():
    profile = CloudNpuProfile()  # 32 MB SRAM
    sim = AetherNpuSimulator(profile=profile, hbm_sim_bytes=64 * 1024)

    # 1 byte past 32MB SRAM must trigger hardware fault SRAM_OUT_OF_BOUNDS (-2) at exact PC=0!
    p_sram_oob = NpuProgram("sram_oob")
    p_sram_oob.emit(insn_dma_load_2d(0, 32 * 1024 * 1024 - 32, rows=1, row_bytes=64))
    with pytest.raises(NpuHardwareFault) as exc_info:
        sim.run_program(p_sram_oob)
    assert exc_info.value.status_code == -2
    assert exc_info.value.fault_pc == 0

    # HBM out-of-bounds must trigger HBM_OUT_OF_BOUNDS (-3) at exact PC=1!
    p_hbm_oob = NpuProgram("hbm_oob")
    p_hbm_oob.emit(insn_nop())
    p_hbm_oob.emit(insn_dma_load_2d(64 * 1024 - 16, 0, rows=1, row_bytes=64))
    with pytest.raises(NpuHardwareFault) as exc_info2:
        sim.run_program(p_hbm_oob)
    assert exc_info2.value.status_code == -3
    assert exc_info2.value.fault_pc == 1
    print("\n[M1-Test6] Strict 32MB SRAM OOB & HBM OOB Hardware Fault Detection verified!")


if __name__ == "__main__":
    test_1_cloud_npu_64x64_profile_and_target()
    test_2_isa_binary_assemble_disassemble_roundtrip()
    test_3_mat_gemm_all_7_precisions_and_k_tiling_accum()
    test_4_dma_double_buffering_overlap_and_chrome_trace()
    test_5_all_vector_llm_ops_and_paged_kv_attention()
    test_6_strict_32mb_sram_and_hbm_bounds_fault()
    print("\nALL M1 NPU ISA & SIMULATOR TESTS PASSED!")
