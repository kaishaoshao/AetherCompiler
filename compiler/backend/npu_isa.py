"""
Backend: Aether-NPU V1 Binary Microcode ISA, Assembler, and Disassembler.

Targets the Cloud AI NPU/DSA architecture (`CloudNpuProfile`):
  - Matrix Engine : 64x64 Systolic MAC Array (BF16/FP16/FP8/W8A8/W4A8/W4A16/FP32)
  - Vector Engine : 64-lane SIMD LLM Unit (RMSNorm, RoPE, Softmax, SiLU*Mul, DynQuant, PagedKV/Attn)
  - DMA Engine    : Async 2D Strided DMA (HBM <-> 32MB On-Chip SRAM) + Ping-Pong Double Buffering
  - Control Unit  : 16 Hardware Scoreboard Events (`SYNC_SET` / `SYNC_WAIT`) + 16x64-bit HBM Base Regs
  - Multi-Core / Multi-Card Reserved Opcodes: `CORE_BARRIER`, `DMA_P2P_SEND`, `DMA_P2P_RECV`

Instruction Encoding:
  - Fixed-width 256-bit (32-byte, 8 x uint32_t little-endian) microcode descriptor.
  - Every word-0 carries:
      bits [7:0]   : opcode (NpuOpcode)
      bits [15:8]  : flags  (instruction-specific bitmask)
      bits [23:16] : dtype / precision mode (NpuDtype / NpuPrecMode)
      bits [31:24] : aux / engine / sub-param
  - Program Binary Container (`.aether_npu` / `.bin`):
      32-byte header (magic b"ANPU", version=1, num_instrs, mac_rows, mac_cols, sram_bytes, ...)
      followed by `num_instrs * 32` raw little-endian bytes.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from enum import IntEnum
from typing import Any, Dict, List, Optional, Sequence, Tuple


INSTR_BYTES = 32
HEADER_BYTES = 32
BINARY_MAGIC = b"ANPU"
ISA_VERSION = 1
SRAM_ADDR_NONE = 0xFFFFFFFF


class NpuEngine(IntEnum):
    CONTROL = 0
    DMA = 1
    MATRIX = 2
    VECTOR = 3


class NpuOpcode(IntEnum):
    # Control & Synchronization (0x00 - 0x0F)
    NOP = 0x00
    HALT = 0x01
    SYNC_SET = 0x02          # Signal scoreboard event_id when engine finishes current queue
    SYNC_WAIT = 0x03         # Stall engine until scoreboard event_id has been signaled
    CORE_BARRIER = 0x04      # Phase-2 multi-core barrier across core_mask
    SET_HBM_BASE = 0x05      # Load 64-bit HBM address into hardware base register R[0..15]

    # DMA Engine (0x10 - 0x1F)
    DMA_LOAD_2D = 0x10       # Async 2D strided HBM -> SRAM transfer
    DMA_STORE_2D = 0x11      # Async 2D strided SRAM -> HBM transfer
    DMA_COPY_SRAM = 0x12     # On-chip SRAM -> SRAM copy (or zero-fill when FLAG_DMA_ZERO)
    DMA_P2P_SEND = 0x14      # Phase-2 PCIe multi-card P2P send
    DMA_P2P_RECV = 0x15      # Phase-2 PCIe multi-card P2P recv

    # Matrix Systolic Engine 64x64 (0x20 - 0x2F)
    MAT_GEMM = 0x20          # C[M,N] (+)= A[M,K] @ B[K,N] (or B^T[N,K]) in SRAM
    MAT_MOE_SWIGLU = 0x21    # Sparse Top-K MoE: Router -> TopK-Softmax -> Active Experts SwiGLU FFN

    # Vector LLM Engine 64-lane (0x30 - 0x4F)
    VEC_RMSNORM = 0x30       # RMSNorm (or Fused Add + RMSNorm when FLAG_VEC_RESIDUAL)
    VEC_ROPE = 0x31          # Per-head GQA Rotary Position Embedding
    VEC_SOFTMAX = 0x32       # Row-wise Softmax (optional causal mask + scale)
    VEC_SILU_MUL = 0x33      # SwiGLU: silu(gate) * up
    VEC_ADD = 0x34           # Elementwise add (or row-broadcast bias add when FLAG_VEC_BCAST_B)
    VEC_MUL = 0x35           # Elementwise mul
    VEC_CAST = 0x36          # Packed dtype conversion in SRAM (FP32/BF16/FP16/FP8)
    VEC_DYN_QUANT = 0x37     # Dynamic per-token / per-group INT8 activation quant + FP32 scales
    VEC_EMBEDDING = 0x38     # Token ID embedding lookup (HBM_REG[reg] -> SRAM)
    VEC_PAGED_KV_APPEND = 0x39  # In-place Paged KV-Cache append (SRAM -> HBM_REG[k/v]) with slot>=0 guard
    VEC_PAGED_ATTN = 0x3A    # Dynamic context_len GQA PagedAttention (SRAM Q + HBM K/V -> SRAM Out)
    VEC_LAYERNORM = 0x3B     # Mean/variance LayerNorm (gamma + optional beta) for Whisper/ViT/BERT
    VEC_GELU = 0x3C          # Exact GELU (or fused GeGLU gelu(gate)*up when sram_up != NONE)
    VEC_SCALE = 0x3D         # Scalar multiply (or fused residual + alpha * x when sram_res != NONE)


class NpuDtype(IntEnum):
    FP32 = 0
    BF16 = 1
    FP16 = 2
    FP8_E4M3 = 3
    INT8 = 4
    INT4 = 5


class NpuPrecMode(IntEnum):
    """Matrix Systolic Engine precision modes."""
    FP32 = 0      # A: FP32, B: FP32 -> Acc: FP32
    BF16 = 1      # A: BF16, B: BF16 -> Acc: FP32
    FP16 = 2      # A: FP16, B: FP16 -> Acc: FP32
    FP8_E4M3 = 3  # A: FP8,  B: FP8  -> Acc: FP32
    W8A8 = 4      # A: INT8 (+scale_a), B: INT8 (+scale_b) -> Acc: FP32
    W4A8 = 5      # A: INT8 (+scale_a), B: INT4 packed (+scale_b) -> Acc: FP32
    W4A16 = 6     # A: BF16/FP16, B: INT4 packed (+scale_b) -> Acc: FP32 (FLAG_MAT_A_FP16 selects FP16 vs BF16)


# Instruction bitflags (word-0 bits [15:8])
FLAG_MAT_ACCUM = 1 << 0        # Accumulate into existing C tile instead of overwriting
FLAG_MAT_OUT_FP32 = 1 << 1     # Keep C output in FP32 (for K-tile accumulation) instead of downcasting
FLAG_MAT_TRANSPOSE_B = 1 << 2  # B is stored as [N, K] row-major instead of [K, N]
FLAG_MAT_A_FP16 = 1 << 3       # For W4A16: A is FP16 (default 0 = BF16)
FLAG_MAT_RELU = 1 << 4         # Fused ReLU epilogue on matrix drain

FLAG_DMA_ZERO = 1 << 0         # For DMA_COPY_SRAM: zero-fill destination

FLAG_VEC_RESIDUAL = 1 << 0     # For VEC_RMSNORM: fused add(x, residual) before RMSNorm
FLAG_VEC_BCAST_B = 1 << 1      # For VEC_ADD: broadcast B[N] across M rows (bias add)
FLAG_VEC_CAUSAL = 1 << 2       # For VEC_SOFTMAX / VEC_PAGED_ATTN: causal masking
FLAG_VEC_OUT_FP32 = 1 << 3     # Keep vector output in FP32
FLAG_VEC_PER_GROUP = 1 << 4    # For VEC_DYN_QUANT: per-group instead of per-token
FLAG_VEC_RELU = 1 << 5         # For VEC_ADD: fused ReLU epilogue after add/bias


def dtype_name_to_code(name: str) -> NpuDtype:
    d = (name or "float32").lower()
    if d in ("float32", "fp32", "f32"):
        return NpuDtype.FP32
    if d in ("bfloat16", "bf16"):
        return NpuDtype.BF16
    if d in ("float16", "fp16", "f16", "half"):
        return NpuDtype.FP16
    if d in ("fp8_e4m3", "fp8", "f8e4m3"):
        return NpuDtype.FP8_E4M3
    if d in ("int8", "i8"):
        return NpuDtype.INT8
    if d in ("int4", "i4"):
        return NpuDtype.INT4
    raise ValueError(f"Unsupported NPU dtype: {name!r}")


def dtype_byte_size(dt: NpuDtype) -> float:
    if dt == NpuDtype.FP32:
        return 4.0
    if dt in (NpuDtype.BF16, NpuDtype.FP16):
        return 2.0
    if dt in (NpuDtype.FP8_E4M3, NpuDtype.INT8):
        return 1.0
    if dt == NpuDtype.INT4:
        return 0.5
    raise ValueError(f"Unknown NpuDtype: {dt}")


def float_to_u32(val: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(val)))[0]


def u32_to_float(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", bits & 0xFFFFFFFF))[0]


def _pack_w0(opcode: int, flags: int = 0, mode: int = 0, aux: int = 0) -> int:
    return (
        (opcode & 0xFF)
        | ((flags & 0xFF) << 8)
        | ((mode & 0xFF) << 16)
        | ((aux & 0xFF) << 24)
    )


def _unpack_w0(w0: int) -> Tuple[int, int, int, int]:
    return (w0 & 0xFF, (w0 >> 8) & 0xFF, (w0 >> 16) & 0xFF, (w0 >> 24) & 0xFF)


@dataclass(frozen=True)
class NpuInstruction:
    """One fixed-width 256-bit (8 x uint32_t) hardware microcode descriptor."""
    w0: int = 0
    w1: int = 0
    w2: int = 0
    w3: int = 0
    w4: int = 0
    w5: int = 0
    w6: int = 0
    w7: int = 0
    comment: str = ""

    @property
    def opcode(self) -> NpuOpcode:
        return NpuOpcode(self.w0 & 0xFF)

    @property
    def flags(self) -> int:
        return (self.w0 >> 8) & 0xFF

    @property
    def mode(self) -> int:
        return (self.w0 >> 16) & 0xFF

    @property
    def aux(self) -> int:
        return (self.w0 >> 24) & 0xFF

    def encode(self) -> bytes:
        return struct.pack(
            "<8I",
            self.w0 & 0xFFFFFFFF, self.w1 & 0xFFFFFFFF,
            self.w2 & 0xFFFFFFFF, self.w3 & 0xFFFFFFFF,
            self.w4 & 0xFFFFFFFF, self.w5 & 0xFFFFFFFF,
            self.w6 & 0xFFFFFFFF, self.w7 & 0xFFFFFFFF,
        )

    @classmethod
    def decode(cls, raw: bytes) -> "NpuInstruction":
        if len(raw) != INSTR_BYTES:
            raise ValueError(f"Expected {INSTR_BYTES} bytes, got {len(raw)}")
        words = struct.unpack("<8I", raw)
        return cls(*words)

    def disassemble(self) -> str:
        op = self.opcode
        fl, mode, aux = self.flags, self.mode, self.aux
        if op == NpuOpcode.NOP:
            s = "NOP"
        elif op == NpuOpcode.HALT:
            s = "HALT"
        elif op in (NpuOpcode.SYNC_SET, NpuOpcode.SYNC_WAIT):
            eng = NpuEngine(aux).name
            s = f"{op.name:<18} engine={eng}, event={self.w1}"
        elif op == NpuOpcode.CORE_BARRIER:
            s = f"CORE_BARRIER       core_mask=0x{self.w1:08x}, barrier_id={self.w2}"
        elif op == NpuOpcode.SET_HBM_BASE:
            addr64 = (self.w2 << 32) | self.w1
            s = f"SET_HBM_BASE       R{aux} = 0x{addr64:012x}"
        elif op in (NpuOpcode.DMA_LOAD_2D, NpuOpcode.DMA_STORE_2D):
            hbm = (self.w2 << 32) | self.w1
            sram = self.w3
            rows = self.w4 & 0xFFFF
            row_bytes = (self.w4 >> 16) & 0xFFFF
            h_str, s_str = self.w5, self.w6
            direction = f"HBM[0x{hbm:x}] -> SRAM[0x{sram:x}]" if op == NpuOpcode.DMA_LOAD_2D else f"SRAM[0x{sram:x}] -> HBM[0x{hbm:x}]"
            s = f"{op.name:<18} {direction}, rows={rows}, row_bytes={row_bytes}, h_stride={h_str}, s_stride={s_str}"
        elif op == NpuOpcode.DMA_COPY_SRAM:
            kind = "ZERO" if (fl & FLAG_DMA_ZERO) else f"SRAM[0x{self.w1:x}] ->"
            if self.w4 != 0:
                rows = self.w4 & 0xFFFF
                rb = (self.w4 >> 16) & 0xFFFF
                s = f"DMA_COPY_SRAM_2D   {kind} SRAM[0x{self.w2:x}], rows={rows}, row_bytes={rb}, s_str={self.w5}, d_str={self.w6}"
            else:
                s = f"DMA_COPY_SRAM      {kind} SRAM[0x{self.w2:x}], bytes={self.w3}"
        elif op in (NpuOpcode.DMA_P2P_SEND, NpuOpcode.DMA_P2P_RECV):
            hbm = (self.w2 << 32) | self.w1
            s = f"{op.name:<18} peer_card={aux}, hbm=0x{hbm:x}, bytes={self.w3}, tag={self.w4}"
        elif op == NpuOpcode.MAT_GEMM:
            prec = NpuPrecMode(mode).name
            M = self.w6 & 0xFFFF
            N = (self.w6 >> 16) & 0xFFFF
            K = self.w7 & 0xFFFF
            gs = 1 << aux if aux > 0 else 0
            f_tags = []
            if fl & FLAG_MAT_ACCUM:
                f_tags.append("ACCUM")
            if fl & FLAG_MAT_OUT_FP32:
                f_tags.append("OUT_FP32")
            if fl & FLAG_MAT_TRANSPOSE_B:
                f_tags.append("TRANS_B")
            if fl & FLAG_MAT_A_FP16:
                f_tags.append("A_FP16")
            if fl & FLAG_MAT_RELU:
                f_tags.append("RELU")
            ft = "|".join(f_tags) if f_tags else "NONE"
            s = (
                f"MAT_GEMM           prec={prec} [{M}x{K}]x[{K}x{N}] "
                f"A=0x{self.w1:x} B=0x{self.w2:x} C=0x{self.w3:x} "
                f"sB=0x{self.w4:x} sA=0x{self.w5:x} gs={gs} flags={ft}"
            )
        elif op == NpuOpcode.VEC_RMSNORM:
            dt = NpuDtype(mode).name
            M = self.w6 & 0xFFFF
            D = (self.w6 >> 16) & 0xFFFF
            eps = u32_to_float(self.w7)
            fused = f" res=0x{self.w4:x} res_out=0x{self.w5:x}" if (fl & FLAG_VEC_RESIDUAL) else ""
            s = f"VEC_RMSNORM        dt={dt} [{M}x{D}] x=0x{self.w1:x} w=0x{self.w2:x} out=0x{self.w3:x}{fused} eps={eps:g}"
        elif op == NpuOpcode.VEC_ROPE:
            dt = NpuDtype(mode).name
            M = self.w5 & 0xFFFF
            n_heads = (self.w5 >> 16) & 0xFFFF
            hd = self.w6 & 0xFFFF
            s = f"VEC_ROPE           dt={dt} M={M} H={n_heads} Hd={hd} in=0x{self.w1:x} cos=0x{self.w2:x} sin=0x{self.w3:x} out=0x{self.w4:x}"
        elif op == NpuOpcode.VEC_SOFTMAX:
            dt = NpuDtype(mode).name
            M = self.w3 & 0xFFFF
            N = (self.w3 >> 16) & 0xFFFF
            scale = u32_to_float(self.w4)
            s = f"VEC_SOFTMAX        dt={dt} [{M}x{N}] in=0x{self.w1:x} out=0x{self.w2:x} scale={scale:g} causal={int(bool(fl & FLAG_VEC_CAUSAL))}"
        elif op == NpuOpcode.VEC_SILU_MUL:
            dt = NpuDtype(mode).name
            s = f"VEC_SILU_MUL       dt={dt} n={self.w4} gate=0x{self.w1:x} up=0x{self.w2:x} out=0x{self.w3:x}"
        elif op in (NpuOpcode.VEC_ADD, NpuOpcode.VEC_MUL):
            dt = NpuDtype(mode).name
            bcast = f" bcast_cols={self.w5}" if (fl & FLAG_VEC_BCAST_B) else ""
            s = f"{op.name:<18} dt={dt} n={self.w4} a=0x{self.w1:x} b=0x{self.w2:x} out=0x{self.w3:x}{bcast}"
        elif op == NpuOpcode.VEC_CAST:
            src_dt = NpuDtype(mode).name
            dst_dt = NpuDtype(aux).name
            s = f"VEC_CAST           {src_dt}->{dst_dt} n={self.w3} src=0x{self.w1:x} dst=0x{self.w2:x}"
        elif op == NpuOpcode.VEC_DYN_QUANT:
            src_dt = NpuDtype(mode).name
            M = self.w4 & 0xFFFF
            K = (self.w4 >> 16) & 0xFFFF
            gs = self.w5
            s = f"VEC_DYN_QUANT      {src_dt}->INT8 [{M}x{K}] gs={gs} src=0x{self.w1:x} q_out=0x{self.w2:x} scales=0x{self.w3:x}"
        elif op == NpuOpcode.VEC_EMBEDDING:
            dt = NpuDtype(mode).name
            M = self.w3 & 0xFFFF
            D = (self.w3 >> 16) & 0xFFFF
            s = f"VEC_EMBEDDING      dt={dt} tab=R{aux} M={M} D={D} ids=0x{self.w1:x} out=0x{self.w2:x}"
        elif op == NpuOpcode.VEC_PAGED_KV_APPEND:
            dt = NpuDtype(mode).name
            k_reg = aux & 0xF
            v_reg = (aux >> 4) & 0xF
            M = self.w4 & 0xFFFF
            kv_dim = (self.w4 >> 16) & 0xFFFF
            s = f"VEC_PAGED_KV_APP   dt={dt} kR=R{k_reg} vR=R{v_reg} M={M} kv_dim={kv_dim} k=0x{self.w1:x} v=0x{self.w2:x} slots=0x{self.w3:x}"
        elif op == NpuOpcode.VEC_PAGED_ATTN:
            dt = NpuDtype(mode).name
            k_reg = aux & 0xF
            v_reg = (aux >> 4) & 0xF
            M = self.w5 & 0xFFFF
            n_heads = (self.w5 >> 16) & 0xFFFF
            n_kv = self.w6 & 0xFFFF
            hd = (self.w6 >> 16) & 0xFFFF
            blk = self.w7 & 0xFFFF
            s = (
                f"VEC_PAGED_ATTN     dt={dt} kR=R{k_reg} vR=R{v_reg} M={M} H={n_heads} KV={n_kv} Hd={hd} blk={blk} "
                f"q=0x{self.w1:x} out=0x{self.w2:x} btab=0x{self.w3:x} ctx=0x{self.w4:x}"
            )
        elif op == NpuOpcode.VEC_LAYERNORM:
            dt = NpuDtype(mode).name
            M = self.w5 & 0xFFFF
            D = (self.w5 >> 16) & 0xFFFF
            eps = u32_to_float(self.w6)
            s = f"VEC_LAYERNORM      dt={dt} [{M}x{D}] x=0x{self.w1:x} g=0x{self.w2:x} b=0x{self.w3:x} out=0x{self.w4:x} eps={eps:g}"
        elif op == NpuOpcode.VEC_GELU:
            dt = NpuDtype(mode).name
            up_s = f" up=0x{self.w2:x}" if self.w2 != SRAM_ADDR_NONE else ""
            s = f"VEC_GELU           dt={dt} n={self.w4} x=0x{self.w1:x}{up_s} out=0x{self.w3:x}"
        elif op == NpuOpcode.VEC_SCALE:
            dt = NpuDtype(mode).name
            alpha = u32_to_float(self.w5)
            res_s = f" res=0x{self.w2:x}" if self.w2 != SRAM_ADDR_NONE else ""
            s = f"VEC_SCALE          dt={dt} n={self.w4} alpha={alpha:g} x=0x{self.w1:x}{res_s} out=0x{self.w3:x}"
        elif op == NpuOpcode.MAT_MOE_SWIGLU:
            dt = NpuDtype(mode).name
            M = self.w3 & 0xFFFF
            H = (self.w3 >> 16) & 0xFFFF
            I = self.w4 & 0xFFFF
            E = (self.w4 >> 16) & 0xFFFF
            ks = self.w6 & 0xFF
            ke = (self.w6 >> 8) & 0xFF
            kslice = f"[{ks}:{ke}]" if ke > 0 else f"[0:{aux}]"
            s = f"MAT_MOE_SWIGLU     dt={dt} M={M} H={H} I={I} E={E} topK={aux}{kslice} x=0x{self.w1:x} out=0x{self.w2:x}"
        else:
            s = f"OP_{int(op):02x} w1=0x{self.w1:x} w2=0x{self.w2:x} w3=0x{self.w3:x}"
        return f"{s}  ; {self.comment}" if self.comment else s


# --- Builder Helpers for Clean Microcode Emission ---

def insn_nop(comment: str = "") -> NpuInstruction:
    return NpuInstruction(_pack_w0(NpuOpcode.NOP), comment=comment)


def insn_halt(comment: str = "") -> NpuInstruction:
    return NpuInstruction(_pack_w0(NpuOpcode.HALT), comment=comment)


def insn_sync_set(engine: NpuEngine, event_id: int, comment: str = "") -> NpuInstruction:
    assert 0 <= event_id < 16, f"event_id must be 0..15, got {event_id}"
    return NpuInstruction(_pack_w0(NpuOpcode.SYNC_SET, aux=int(engine)), w1=event_id, comment=comment)


def insn_sync_wait(engine: NpuEngine, event_id: int, comment: str = "") -> NpuInstruction:
    assert 0 <= event_id < 16, f"event_id must be 0..15, got {event_id}"
    return NpuInstruction(_pack_w0(NpuOpcode.SYNC_WAIT, aux=int(engine)), w1=event_id, comment=comment)


def insn_core_barrier(core_mask: int, barrier_id: int = 0, comment: str = "") -> NpuInstruction:
    return NpuInstruction(_pack_w0(NpuOpcode.CORE_BARRIER), w1=core_mask, w2=barrier_id, comment=comment)


def insn_set_hbm_base(reg_id: int, hbm_addr: int, comment: str = "") -> NpuInstruction:
    assert 0 <= reg_id < 16, f"HBM base reg_id must be 0..15, got {reg_id}"
    assert hbm_addr >= 0
    return NpuInstruction(
        _pack_w0(NpuOpcode.SET_HBM_BASE, aux=reg_id),
        w1=hbm_addr & 0xFFFFFFFF,
        w2=(hbm_addr >> 32) & 0xFFFFFFFF,
        comment=comment,
    )


def insn_dma_load_2d(
    hbm_addr: int,
    sram_addr: int,
    rows: int,
    row_bytes: int,
    hbm_stride_bytes: Optional[int] = None,
    sram_stride_bytes: Optional[int] = None,
    comment: str = "",
) -> NpuInstruction:
    h_str = row_bytes if hbm_stride_bytes is None else hbm_stride_bytes
    s_str = row_bytes if sram_stride_bytes is None else sram_stride_bytes
    assert 0 <= rows <= 0xFFFF and 0 <= row_bytes <= 0xFFFF
    return NpuInstruction(
        _pack_w0(NpuOpcode.DMA_LOAD_2D, aux=int(NpuEngine.DMA)),
        w1=hbm_addr & 0xFFFFFFFF,
        w2=(hbm_addr >> 32) & 0xFFFFFFFF,
        w3=sram_addr & 0xFFFFFFFF,
        w4=(rows & 0xFFFF) | ((row_bytes & 0xFFFF) << 16),
        w5=h_str & 0xFFFFFFFF,
        w6=s_str & 0xFFFFFFFF,
        comment=comment,
    )


def insn_dma_store_2d(
    sram_addr: int,
    hbm_addr: int,
    rows: int,
    row_bytes: int,
    hbm_stride_bytes: Optional[int] = None,
    sram_stride_bytes: Optional[int] = None,
    comment: str = "",
) -> NpuInstruction:
    h_str = row_bytes if hbm_stride_bytes is None else hbm_stride_bytes
    s_str = row_bytes if sram_stride_bytes is None else sram_stride_bytes
    assert 0 <= rows <= 0xFFFF and 0 <= row_bytes <= 0xFFFF
    return NpuInstruction(
        _pack_w0(NpuOpcode.DMA_STORE_2D, aux=int(NpuEngine.DMA)),
        w1=hbm_addr & 0xFFFFFFFF,
        w2=(hbm_addr >> 32) & 0xFFFFFFFF,
        w3=sram_addr & 0xFFFFFFFF,
        w4=(rows & 0xFFFF) | ((row_bytes & 0xFFFF) << 16),
        w5=h_str & 0xFFFFFFFF,
        w6=s_str & 0xFFFFFFFF,
        comment=comment,
    )


def insn_dma_copy_sram(
    src_sram: int,
    dst_sram: int,
    num_bytes: int,
    zero_fill: bool = False,
    rows: int = 0,
    row_bytes: int = 0,
    src_stride: int = 0,
    dst_stride: int = 0,
    comment: str = "",
) -> NpuInstruction:
    flags = FLAG_DMA_ZERO if zero_fill else 0
    w4 = ((rows & 0xFFFF) | ((row_bytes & 0xFFFF) << 16)) if (rows > 0 and row_bytes > 0) else 0
    return NpuInstruction(
        _pack_w0(NpuOpcode.DMA_COPY_SRAM, flags=flags, aux=int(NpuEngine.DMA)),
        w1=src_sram & 0xFFFFFFFF,
        w2=dst_sram & 0xFFFFFFFF,
        w3=num_bytes & 0xFFFFFFFF,
        w4=w4,
        w5=src_stride & 0xFFFFFFFF,
        w6=dst_stride & 0xFFFFFFFF,
        comment=comment,
    )


def insn_dma_p2p(
    is_send: bool,
    peer_card: int,
    hbm_addr: int,
    num_bytes: int,
    tag: int = 0,
    comment: str = "",
) -> NpuInstruction:
    op = NpuOpcode.DMA_P2P_SEND if is_send else NpuOpcode.DMA_P2P_RECV
    return NpuInstruction(
        _pack_w0(op, aux=peer_card & 0xFF),
        w1=hbm_addr & 0xFFFFFFFF,
        w2=(hbm_addr >> 32) & 0xFFFFFFFF,
        w3=num_bytes & 0xFFFFFFFF,
        w4=tag & 0xFFFFFFFF,
        comment=comment,
    )


def insn_mat_gemm(
    sram_a: int,
    sram_b: int,
    sram_c: int,
    M: int,
    N: int,
    K: int,
    prec: NpuPrecMode = NpuPrecMode.BF16,
    sram_scale_b: int = SRAM_ADDR_NONE,
    sram_scale_a: int = SRAM_ADDR_NONE,
    group_size: int = 0,
    accum: bool = False,
    out_fp32: bool = False,
    transpose_b: bool = False,
    a_fp16: bool = False,
    relu: bool = False,
    comment: str = "",
) -> NpuInstruction:
    flags = 0
    if accum:
        flags |= FLAG_MAT_ACCUM
    if out_fp32:
        flags |= FLAG_MAT_OUT_FP32
    if transpose_b:
        flags |= FLAG_MAT_TRANSPOSE_B
    if a_fp16:
        flags |= FLAG_MAT_A_FP16
    if relu:
        flags |= FLAG_MAT_RELU
    gs_log2 = 0
    if group_size > 0:
        assert (group_size & (group_size - 1)) == 0, f"group_size must be power-of-2, got {group_size}"
        gs_log2 = group_size.bit_length() - 1
    assert 1 <= M <= 0xFFFF and 1 <= N <= 0xFFFF and 1 <= K <= 0xFFFF
    return NpuInstruction(
        _pack_w0(NpuOpcode.MAT_GEMM, flags=flags, mode=int(prec), aux=gs_log2),
        w1=sram_a & 0xFFFFFFFF,
        w2=sram_b & 0xFFFFFFFF,
        w3=sram_c & 0xFFFFFFFF,
        w4=sram_scale_b & 0xFFFFFFFF,
        w5=sram_scale_a & 0xFFFFFFFF,
        w6=(M & 0xFFFF) | ((N & 0xFFFF) << 16),
        w7=K & 0xFFFF,
        comment=comment,
    )


def insn_vec_rmsnorm(
    sram_x: int,
    sram_w: int,
    sram_out: int,
    M: int,
    D: int,
    eps: float = 1e-6,
    dtype: NpuDtype = NpuDtype.FP32,
    sram_residual_in: int = SRAM_ADDR_NONE,
    sram_residual_out: int = SRAM_ADDR_NONE,
    comment: str = "",
) -> NpuInstruction:
    flags = FLAG_VEC_RESIDUAL if sram_residual_in != SRAM_ADDR_NONE else 0
    return NpuInstruction(
        _pack_w0(NpuOpcode.VEC_RMSNORM, flags=flags, mode=int(dtype), aux=int(NpuEngine.VECTOR)),
        w1=sram_x & 0xFFFFFFFF,
        w2=sram_w & 0xFFFFFFFF,
        w3=sram_out & 0xFFFFFFFF,
        w4=sram_residual_in & 0xFFFFFFFF,
        w5=sram_residual_out & 0xFFFFFFFF,
        w6=(M & 0xFFFF) | ((D & 0xFFFF) << 16),
        w7=float_to_u32(eps),
        comment=comment,
    )


def insn_vec_rope(
    sram_in: int,
    sram_cos: int,
    sram_sin: int,
    sram_out: int,
    M: int,
    num_heads: int,
    head_dim: int,
    dtype: NpuDtype = NpuDtype.FP32,
    comment: str = "",
) -> NpuInstruction:
    return NpuInstruction(
        _pack_w0(NpuOpcode.VEC_ROPE, mode=int(dtype), aux=int(NpuEngine.VECTOR)),
        w1=sram_in & 0xFFFFFFFF,
        w2=sram_cos & 0xFFFFFFFF,
        w3=sram_sin & 0xFFFFFFFF,
        w4=sram_out & 0xFFFFFFFF,
        w5=(M & 0xFFFF) | ((num_heads & 0xFFFF) << 16),
        w6=head_dim & 0xFFFF,
        comment=comment,
    )


def insn_vec_softmax(
    sram_in: int,
    sram_out: int,
    M: int,
    N: int,
    scale: float = 1.0,
    causal: bool = False,
    dtype: NpuDtype = NpuDtype.FP32,
    comment: str = "",
) -> NpuInstruction:
    flags = FLAG_VEC_CAUSAL if causal else 0
    return NpuInstruction(
        _pack_w0(NpuOpcode.VEC_SOFTMAX, flags=flags, mode=int(dtype), aux=int(NpuEngine.VECTOR)),
        w1=sram_in & 0xFFFFFFFF,
        w2=sram_out & 0xFFFFFFFF,
        w3=(M & 0xFFFF) | ((N & 0xFFFF) << 16),
        w4=float_to_u32(scale),
        comment=comment,
    )


def insn_vec_silu_mul(
    sram_gate: int,
    sram_up: int,
    sram_out: int,
    count: int,
    dtype: NpuDtype = NpuDtype.FP32,
    comment: str = "",
) -> NpuInstruction:
    return NpuInstruction(
        _pack_w0(NpuOpcode.VEC_SILU_MUL, mode=int(dtype), aux=int(NpuEngine.VECTOR)),
        w1=sram_gate & 0xFFFFFFFF,
        w2=sram_up & 0xFFFFFFFF,
        w3=sram_out & 0xFFFFFFFF,
        w4=count & 0xFFFFFFFF,
        comment=comment,
    )


def insn_vec_add(
    sram_a: int,
    sram_b: int,
    sram_out: int,
    count: int,
    dtype: NpuDtype = NpuDtype.FP32,
    broadcast_cols: int = 0,
    relu: bool = False,
    comment: str = "",
) -> NpuInstruction:
    flags = FLAG_VEC_BCAST_B if broadcast_cols > 0 else 0
    if relu:
        flags |= FLAG_VEC_RELU
    return NpuInstruction(
        _pack_w0(NpuOpcode.VEC_ADD, flags=flags, mode=int(dtype), aux=int(NpuEngine.VECTOR)),
        w1=sram_a & 0xFFFFFFFF,
        w2=sram_b & 0xFFFFFFFF,
        w3=sram_out & 0xFFFFFFFF,
        w4=count & 0xFFFFFFFF,
        w5=broadcast_cols & 0xFFFFFFFF,
        comment=comment,
    )


def insn_vec_mul(
    sram_a: int,
    sram_b: int,
    sram_out: int,
    count: int,
    dtype: NpuDtype = NpuDtype.FP32,
    comment: str = "",
) -> NpuInstruction:
    return NpuInstruction(
        _pack_w0(NpuOpcode.VEC_MUL, mode=int(dtype), aux=int(NpuEngine.VECTOR)),
        w1=sram_a & 0xFFFFFFFF,
        w2=sram_b & 0xFFFFFFFF,
        w3=sram_out & 0xFFFFFFFF,
        w4=count & 0xFFFFFFFF,
        comment=comment,
    )


def insn_vec_cast(
    sram_src: int,
    sram_dst: int,
    count: int,
    src_dtype: NpuDtype,
    dst_dtype: NpuDtype,
    comment: str = "",
) -> NpuInstruction:
    return NpuInstruction(
        _pack_w0(NpuOpcode.VEC_CAST, mode=int(src_dtype), aux=int(dst_dtype)),
        w1=sram_src & 0xFFFFFFFF,
        w2=sram_dst & 0xFFFFFFFF,
        w3=count & 0xFFFFFFFF,
        comment=comment,
    )


def insn_vec_dyn_quant(
    sram_src: int,
    sram_q_out: int,
    sram_scales: int,
    M: int,
    K: int,
    src_dtype: NpuDtype = NpuDtype.BF16,
    group_size: int = 0,
    comment: str = "",
) -> NpuInstruction:
    flags = FLAG_VEC_PER_GROUP if group_size > 0 else 0
    return NpuInstruction(
        _pack_w0(NpuOpcode.VEC_DYN_QUANT, flags=flags, mode=int(src_dtype), aux=int(NpuEngine.VECTOR)),
        w1=sram_src & 0xFFFFFFFF,
        w2=sram_q_out & 0xFFFFFFFF,
        w3=sram_scales & 0xFFFFFFFF,
        w4=(M & 0xFFFF) | ((K & 0xFFFF) << 16),
        w5=group_size & 0xFFFFFFFF,
        comment=comment,
    )


def insn_vec_embedding(
    table_hbm_reg: int,
    sram_ids: int,
    sram_out: int,
    M: int,
    D: int,
    dtype: NpuDtype = NpuDtype.FP32,
    comment: str = "",
) -> NpuInstruction:
    assert 0 <= table_hbm_reg < 16
    return NpuInstruction(
        _pack_w0(NpuOpcode.VEC_EMBEDDING, mode=int(dtype), aux=table_hbm_reg),
        w1=sram_ids & 0xFFFFFFFF,
        w2=sram_out & 0xFFFFFFFF,
        w3=(M & 0xFFFF) | ((D & 0xFFFF) << 16),
        comment=comment,
    )


def insn_vec_paged_kv_append(
    k_hbm_reg: int,
    v_hbm_reg: int,
    sram_k: int,
    sram_v: int,
    sram_slot_ids: int,
    M: int,
    kv_dim: int,
    dtype: NpuDtype = NpuDtype.FP32,
    comment: str = "",
) -> NpuInstruction:
    assert 0 <= k_hbm_reg < 16 and 0 <= v_hbm_reg < 16
    aux = (k_hbm_reg & 0xF) | ((v_hbm_reg & 0xF) << 4)
    return NpuInstruction(
        _pack_w0(NpuOpcode.VEC_PAGED_KV_APPEND, mode=int(dtype), aux=aux),
        w1=sram_k & 0xFFFFFFFF,
        w2=sram_v & 0xFFFFFFFF,
        w3=sram_slot_ids & 0xFFFFFFFF,
        w4=(M & 0xFFFF) | ((kv_dim & 0xFFFF) << 16),
        comment=comment,
    )


def insn_vec_paged_attn(
    k_hbm_reg: int,
    v_hbm_reg: int,
    sram_q: int,
    sram_out: int,
    sram_block_table: int,
    sram_ctx_len: int,
    M: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    block_size: int,
    dtype: NpuDtype = NpuDtype.FP32,
    causal: bool = True,
    scale: float = 0.0,
    comment: str = "",
) -> NpuInstruction:
    assert 0 <= k_hbm_reg < 16 and 0 <= v_hbm_reg < 16
    aux = (k_hbm_reg & 0xF) | ((v_hbm_reg & 0xF) << 4)
    flags = FLAG_VEC_CAUSAL if causal else 0
    # Optional custom attention scale (e.g. Granite attention_multiplier=0.015625) encoded as BF16 in w7[31:16]
    sc_bf16 = ((float_to_u32(scale) + 0x7FFF) >> 16) & 0xFFFF if scale > 0.0 else 0
    return NpuInstruction(
        _pack_w0(NpuOpcode.VEC_PAGED_ATTN, flags=flags, mode=int(dtype), aux=aux),
        w1=sram_q & 0xFFFFFFFF,
        w2=sram_out & 0xFFFFFFFF,
        w3=sram_block_table & 0xFFFFFFFF,
        w4=sram_ctx_len & 0xFFFFFFFF,
        w5=(M & 0xFFFF) | ((num_heads & 0xFFFF) << 16),
        w6=(num_kv_heads & 0xFFFF) | ((head_dim & 0xFFFF) << 16),
        w7=(block_size & 0xFFFF) | (sc_bf16 << 16),
        comment=comment,
    )


def insn_vec_layernorm(
    sram_x: int,
    sram_gamma: int,
    sram_beta: int,
    sram_out: int,
    M: int,
    D: int,
    eps: float = 1e-5,
    dtype: NpuDtype = NpuDtype.FP32,
    comment: str = "",
) -> NpuInstruction:
    return NpuInstruction(
        _pack_w0(NpuOpcode.VEC_LAYERNORM, mode=int(dtype), aux=int(NpuEngine.VECTOR)),
        w1=sram_x & 0xFFFFFFFF,
        w2=sram_gamma & 0xFFFFFFFF,
        w3=sram_beta & 0xFFFFFFFF,
        w4=sram_out & 0xFFFFFFFF,
        w5=(M & 0xFFFF) | ((D & 0xFFFF) << 16),
        w6=float_to_u32(eps),
        comment=comment,
    )


def insn_vec_gelu(
    sram_x: int,
    sram_out: int,
    count: int,
    sram_up: int = SRAM_ADDR_NONE,
    dtype: NpuDtype = NpuDtype.FP32,
    comment: str = "",
) -> NpuInstruction:
    return NpuInstruction(
        _pack_w0(NpuOpcode.VEC_GELU, mode=int(dtype), aux=int(NpuEngine.VECTOR)),
        w1=sram_x & 0xFFFFFFFF,
        w2=sram_up & 0xFFFFFFFF,
        w3=sram_out & 0xFFFFFFFF,
        w4=count & 0xFFFFFFFF,
        comment=comment,
    )


def insn_vec_scale(
    sram_x: int,
    sram_out: int,
    count: int,
    alpha: float,
    sram_residual: int = SRAM_ADDR_NONE,
    dtype: NpuDtype = NpuDtype.FP32,
    comment: str = "",
) -> NpuInstruction:
    return NpuInstruction(
        _pack_w0(NpuOpcode.VEC_SCALE, mode=int(dtype), aux=int(NpuEngine.VECTOR)),
        w1=sram_x & 0xFFFFFFFF,
        w2=sram_residual & 0xFFFFFFFF,
        w3=sram_out & 0xFFFFFFFF,
        w4=count & 0xFFFFFFFF,
        w5=float_to_u32(alpha),
        comment=comment,
    )


def insn_mat_moe_swiglu(
    sram_x: int,
    sram_out: int,
    M: int,
    H: int,
    I: int,
    num_experts: int,
    top_k: int,
    act_dtype: NpuDtype = NpuDtype.BF16,
    w_prec_code: int = 0,  # 0 = act_dtype, 1 = INT8, 2 = INT4
    group_size: int = 0,
    k_start: int = 0,
    k_end: int = 0,
    comment: str = "",
) -> NpuInstruction:
    """
    Hardware Sparse Top-K MoE SwiGLU FFN instruction.
    Expects HBM base registers pre-loaded via SET_HBM_BASE:
      R4 = router_w [E, H] (act_dtype)
      R5 = input_w  [E, 2*I, H] (w_prec)
      R6 = output_w [E, H, I]   (w_prec)
      R7 = input_scales  (FP32, if w_prec > 0)
      R8 = output_scales (FP32, if w_prec > 0)
    Optional `k_start` / `k_end` (`k_end > 0`) partitions active top-K experts across cores!
    """
    gs_log2 = (group_size.bit_length() - 1) if group_size > 0 else 0
    flags = (w_prec_code & 0x0F) | ((gs_log2 & 0x0F) << 4)
    w6 = ((k_start & 0xFF) | ((k_end & 0xFF) << 8)) if k_end > 0 else 0
    return NpuInstruction(
        _pack_w0(NpuOpcode.MAT_MOE_SWIGLU, flags=flags, mode=int(act_dtype), aux=top_k & 0xFF),
        w1=sram_x & 0xFFFFFFFF,
        w2=sram_out & 0xFFFFFFFF,
        w3=(M & 0xFFFF) | ((H & 0xFFFF) << 16),
        w4=(I & 0xFFFF) | ((num_experts & 0xFFFF) << 16),
        w6=w6,
        comment=comment,
    )


class NpuProgram:
    """
    Container for an Aether-NPU V1 microcode instruction stream.
    Handles binary assembly (`.bin` / `.aether_npu`) and human-readable disassembly.
    """

    def __init__(
        self,
        name: str = "npu_kernel",
        mac_rows: int = 64,
        mac_cols: int = 64,
        sram_bytes: int = 32 * 1024 * 1024,
        instructions: Optional[List[NpuInstruction]] = None,
    ):
        self.name = name
        self.mac_rows = mac_rows
        self.mac_cols = mac_cols
        self.sram_bytes = sram_bytes
        self.instructions: List[NpuInstruction] = list(instructions or [])

    def emit(self, insn: NpuInstruction) -> "NpuProgram":
        self.instructions.append(insn)
        return self

    def extend(self, insns: Sequence[NpuInstruction]) -> "NpuProgram":
        self.instructions.extend(insns)
        return self

    def __len__(self) -> int:
        return len(self.instructions)

    def assemble(self, ensure_halt: bool = True) -> bytes:
        """Assembles the microcode stream into a self-contained binary image."""
        insns = list(self.instructions)
        if ensure_halt and (not insns or insns[-1].opcode != NpuOpcode.HALT):
            insns.append(insn_halt("auto-halt"))
        header = struct.pack(
            "<4s7I",
            BINARY_MAGIC,
            ISA_VERSION,
            len(insns),
            self.mac_rows,
            self.mac_cols,
            self.sram_bytes,
            0,  # flags
            0,  # reserved
        )
        assert len(header) == HEADER_BYTES
        body = b"".join(ins.encode() for ins in insns)
        return header + body

    @classmethod
    def disassemble_bytes(cls, blob: bytes, name: str = "disassembled") -> "NpuProgram":
        """Parses a binary `.bin` microcode image back into an NpuProgram."""
        if len(blob) < HEADER_BYTES:
            raise ValueError(f"Binary too small ({len(blob)} bytes < {HEADER_BYTES})")
        magic, ver, n_insns, mac_r, mac_c, sram_b, _flags, _res = struct.unpack("<4s7I", blob[:HEADER_BYTES])
        if magic != BINARY_MAGIC:
            raise ValueError(f"Invalid Aether-NPU binary magic: {magic!r}")
        if ver != ISA_VERSION:
            raise ValueError(f"Unsupported ISA version: {ver} (expected {ISA_VERSION})")
        expected_len = HEADER_BYTES + n_insns * INSTR_BYTES
        if len(blob) != expected_len:
            raise ValueError(f"Truncated/corrupt binary: got {len(blob)} bytes, expected {expected_len}")
        insns = [
            NpuInstruction.decode(blob[HEADER_BYTES + i * INSTR_BYTES : HEADER_BYTES + (i + 1) * INSTR_BYTES])
            for i in range(n_insns)
        ]
        return cls(name=name, mac_rows=mac_r, mac_cols=mac_c, sram_bytes=sram_b, instructions=insns)

    def disassemble(self) -> str:
        lines = [
            f"; Aether-NPU V1 Microcode Program '{self.name}' "
            f"({len(self.instructions)} insns, {self.mac_rows}x{self.mac_cols} MAC, "
            f"SRAM={self.sram_bytes // (1024 * 1024)}MB)"
        ]
        for pc, ins in enumerate(self.instructions):
            lines.append(f"  {pc:04d} (0x{pc * INSTR_BYTES:05x}): {ins.disassemble()}")
        return "\n".join(lines)

    def save_binary(self, path: str, ensure_halt: bool = True) -> int:
        data = self.assemble(ensure_halt=ensure_halt)
        with open(path, "wb") as f:
            f.write(data)
        return len(data)

    @classmethod
    def load_binary(cls, path: str) -> "NpuProgram":
        with open(path, "rb") as f:
            blob = f.read()
        return cls.disassemble_bytes(blob, name=path)
