"""
Backend: Explicit 32MB On-Chip SRAM Allocator, Liveness Residency Manager, & 64x64 Tiling Solver.

Designed for the Cloud AI NPU/DSA (`CloudNpuProfile`: 64x64 MAC, 32MB explicit SRAM):
  1. `SramArena`:
     - Partitions the 32MB Core Local SRAM into two explicit zones:
       a) **Resident Activation Zone** (lower SRAM, free-list managed by exact graph liveness):
          keeps intermediate LLM activations (`norm1`, `q`, `k`, `v`, `q_rot`, `ctx_out`, `gate`, `up`, ...)
          strictly ON-CHIP across consecutive operators, eliminating redundant HBM round-trips!
       b) **Transient Workspace / Ping-Pong Tile Zone** (upper SRAM above resident watermark):
          bump-allocated per operator for 3-Stage Ping-Pong DMA Double Buffering (`A[0/1]`, `B[0/1]`,
          `scale_b[0/1]`, `C_accum`, `Bias`, `Vector_scratch`), reset cleanly after each op!
     - Enforces strict 64-byte DMA alignment and guarantees `peak_sram_bytes <= sram_capacity_bytes`.
  2. `solve_gemm_sram_tiling(...)`:
     - Given `(M, N, K)`, operand dtypes/precisions, and available workspace bytes, selects optimal
       `(BM, BN, BK)` multiples of `64` (64x64 systolic array granularity) maximizing arithmetic
       intensity while strictly fitting Ping-Pong double buffers inside the available SRAM slice.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from compiler.backend.npu_isa import NpuDtype, NpuPrecMode, dtype_byte_size
from compiler.ir.target_desc import CloudNpuProfile


def align_up(val: int, alignment: int = 64) -> int:
    if alignment <= 1:
        return val
    return ((val + alignment - 1) // alignment) * alignment


def elem_storage_bytes(num_elems: int, dtype: NpuDtype) -> int:
    if dtype == NpuDtype.INT4:
        return (num_elems + 1) // 2
    return int(num_elems * dtype_byte_size(dtype))


@dataclass
class SramSlot:
    """An active resident tensor allocation inside On-Chip SRAM."""
    tensor_name: str
    offset: int
    size_bytes: int
    dtype: NpuDtype
    shape: Tuple[int, ...]


@dataclass
class GemmSramTilePlan:
    """Concrete Ping-Pong SRAM tile layout for one tiled MatMul / QuantMatMul."""
    M: int
    N: int
    K: int
    BM: int
    BN: int
    BK: int
    double_buffered: bool
    a_dtype: NpuDtype
    b_dtype: NpuDtype
    c_dtype: NpuDtype
    a_slots: Tuple[int, int]         # (ping_addr, pong_addr)
    b_slots: Tuple[int, int]         # (ping_addr, pong_addr)
    scale_b_slots: Tuple[int, int]   # (ping_addr, pong_addr) or (NONE, NONE)
    a_quant_slots: Tuple[int, int]   # For W8A8/W4A8 on-chip dynamic quant INT8 A
    scale_a_slots: Tuple[int, int]   # For W8A8/W4A8 per-token FP32 A scales
    c_accum_addr: int                # FP32 accumulator tile [BM, BN]
    c_out_addr: int                  # Final typed tile [BM, BN] (may alias c_accum_addr if FP32)
    bias_addr: int                   # Optional [BN] bias buffer in SRAM
    workspace_bytes: int

    @property
    def num_m_tiles(self) -> int:
        return (self.M + self.BM - 1) // self.BM

    @property
    def num_n_tiles(self) -> int:
        return (self.N + self.BN - 1) // self.BN

    @property
    def num_k_tiles(self) -> int:
        return (self.K + self.BK - 1) // self.BK

    @property
    def total_tiles(self) -> int:
        return self.num_m_tiles * self.num_n_tiles * self.num_k_tiles


class SramArena:
    """
    Explicit 32MB Core-Local SRAM Manager supporting:
      - Liveness-driven Resident Tensor caching (free-list allocator in lower SRAM)
      - Transient Ping-Pong Workspace allocation (bump allocator above resident frontier)
      - Exact high-water mark & SRAM-fusion HBM traffic savings telemetry
    """

    def __init__(
        self,
        capacity_bytes: int = 32 * 1024 * 1024,
        alignment: int = 64,
        max_resident_ratio: float = 0.375,
    ):
        self.capacity_bytes = int(capacity_bytes)
        self.alignment = int(alignment)
        # Strictly disjoint partitions:
        #   [0, workspace_base)              -> Resident Activation Zone (free-list managed)
        #   [workspace_base, capacity_bytes) -> Transient Ping-Pong Workspace Zone (bump per op)
        self.max_resident_bytes = align_up(int(capacity_bytes * max_resident_ratio), alignment) if max_resident_ratio > 0 else 0
        self._workspace_base: int = self.max_resident_bytes

        # Free-list of (offset, size) sorted by offset for resident region [0, resident_frontier)
        self._resident_slots: Dict[str, SramSlot] = {}
        self._free_blocks: List[Tuple[int, int]] = []
        self._resident_frontier: int = 0

        # Transient workspace pointer always starts at disjoint _workspace_base
        self._ws_cursor: int = self._workspace_base
        self.peak_sram_bytes: int = 0
        self.peak_workspace_bytes: int = 0
        self.peak_resident_bytes: int = 0
        self.hbm_bytes_saved_by_residency: int = 0
        self.resident_hits: int = 0

    @property
    def resident_frontier(self) -> int:
        return self._resident_frontier

    @property
    def available_workspace_bytes(self) -> int:
        return max(0, self.capacity_bytes - self._workspace_base)

    def has_resident(self, tensor_name: str) -> bool:
        return tensor_name in self._resident_slots

    def get_resident(self, tensor_name: str) -> Optional[SramSlot]:
        slot = self._resident_slots.get(tensor_name)
        if slot is not None:
            self.resident_hits += 1
        return slot

    def try_alloc_resident(
        self,
        tensor_name: str,
        size_bytes: int,
        dtype: NpuDtype,
        shape: Tuple[int, ...],
    ) -> Optional[SramSlot]:
        """Attempts to keep a tensor resident in on-chip SRAM; returns None if budget exceeded."""
        if tensor_name in self._resident_slots:
            return self._resident_slots[tensor_name]

        aligned = max(self.alignment, align_up(size_bytes, self.alignment))
        # First-fit in free blocks
        for idx, (off, blk_sz) in enumerate(self._free_blocks):
            if blk_sz >= aligned:
                if blk_sz > aligned:
                    self._free_blocks[idx] = (off + aligned, blk_sz - aligned)
                else:
                    self._free_blocks.pop(idx)
                slot = SramSlot(tensor_name, off, aligned, dtype, shape)
                self._resident_slots[tensor_name] = slot
                self._update_peaks()
                return slot

        # Extend resident frontier if within resident budget
        if self._resident_frontier + aligned > self.max_resident_bytes:
            return None
        off = self._resident_frontier
        self._resident_frontier += aligned
        slot = SramSlot(tensor_name, off, aligned, dtype, shape)
        self._resident_slots[tensor_name] = slot
        self._update_peaks()
        return slot

    def free_resident(self, tensor_name: str) -> None:
        slot = self._resident_slots.pop(tensor_name, None)
        if slot is None:
            return
        self._free_blocks.append((slot.offset, slot.size_bytes))
        self._free_blocks.sort(key=lambda x: x[0])
        # Coalesce adjacent free blocks
        merged: List[Tuple[int, int]] = []
        for off, sz in self._free_blocks:
            if merged and merged[-1][0] + merged[-1][1] == off:
                merged[-1] = (merged[-1][0], merged[-1][1] + sz)
            else:
                merged.append((off, sz))
        self._free_blocks = merged
        # Shrink frontier if last free block touches frontier
        while self._free_blocks and (self._free_blocks[-1][0] + self._free_blocks[-1][1] == self._resident_frontier):
            off, _ = self._free_blocks.pop()
            self._resident_frontier = off

    def reset_workspace(self) -> None:
        """Resets transient per-op workspace cursor to the disjoint workspace partition base."""
        self._ws_cursor = self._workspace_base

    def alloc_workspace(self, size_bytes: int) -> int:
        """Allocates an aligned transient SRAM block for the current op; raises on overflow."""
        aligned = max(self.alignment, align_up(size_bytes, self.alignment))
        if self._ws_cursor < self._workspace_base:
            self._ws_cursor = self._workspace_base
        addr = self._ws_cursor
        end = addr + aligned
        if end > self.capacity_bytes:
            raise MemoryError(
                f"On-chip SRAM overflow: needed {end:,} B > capacity {self.capacity_bytes:,} B "
                f"(workspace_base={self._workspace_base:,} B)"
            )
        self._ws_cursor = end
        ws_used = end - self._workspace_base
        if ws_used > self.peak_workspace_bytes:
            self.peak_workspace_bytes = ws_used
        total_used = self._resident_frontier + ws_used
        if total_used > self.peak_sram_bytes:
            self.peak_sram_bytes = total_used
        return addr

    def _update_peaks(self) -> None:
        if self._resident_frontier > self.peak_resident_bytes:
            self.peak_resident_bytes = self._resident_frontier
        total_used = self._resident_frontier + max(0, self._ws_cursor - self._workspace_base)
        if total_used > self.peak_sram_bytes:
            self.peak_sram_bytes = total_used


def _candidate_tile_sizes(dim: int, unit: int, max_tile: int) -> List[int]:
    """Generates clean candidate tile sizes aligned to `unit` (64), from largest to smallest."""
    if dim <= unit:
        return [dim]
    cands: List[int] = []
    # Prefer multiples of `unit` up to min(dim, max_tile)
    cap = min(dim, max_tile)
    # Power-of-2 multiples of unit plus exact dim if <= max_tile
    val = unit
    while val <= cap:
        cands.append(val)
        val *= 2
    if cap not in cands:
        # Also include largest multiple of unit <= cap
        mult = (cap // unit) * unit
        if mult >= unit and mult not in cands:
            cands.append(mult)
        if dim <= max_tile and dim not in cands:
            cands.append(dim)
    # Sort descending (prefer largest tile that fits in 32MB SRAM -> highest arithmetic intensity!)
    return sorted(set(cands), reverse=True)


def solve_gemm_sram_tiling(
    M: int,
    N: int,
    K: int,
    prec: NpuPrecMode,
    a_dtype: NpuDtype,
    b_dtype: NpuDtype,
    c_dtype: NpuDtype,
    arena: SramArena,
    profile: CloudNpuProfile,
    has_bias: bool = False,
    has_scale_b: bool = False,
    group_size: int = 0,
    enable_double_buffering: bool = True,
    a_resident_addr: Optional[int] = None,
) -> GemmSramTilePlan:
    """
    Solves optimal 64x64-aligned `(BM, BN, BK)` and assigns explicit Ping-Pong SRAM addresses
    inside `arena` for `C[M,N] = A[M,K] @ B[K,N]`.

    Note: DMA_LOAD_2D has `row_bytes <= 65535` (uint16_t), so `BK * bpe(A)` and `BN * bpe(B)`
    are automatically constrained to <= 65535 bytes (single 2D DMA instruction per tile!).
    """
    arena.reset_workspace()
    ws_budget = arena.available_workspace_bytes
    align = profile.dma_alignment_bytes
    unit = profile.mac_rows  # 64
    need_dyn_quant = prec in (NpuPrecMode.W8A8, NpuPrecMode.W4A8)

    # Max row elements so a single 2D DMA instruction fits uint16_t row_bytes <= 65535
    bpe_a = max(1, int(math.ceil(dtype_byte_size(a_dtype))))
    bpe_b = max(1, int(math.ceil(dtype_byte_size(b_dtype)))) if b_dtype != NpuDtype.INT4 else 1
    bpe_c = max(1, int(math.ceil(dtype_byte_size(c_dtype))))
    max_bk_dma = max(unit, (32768 // bpe_a // unit) * unit)
    max_bn_dma = max(unit, (32768 // max(bpe_b, bpe_c) // unit) * unit)

    # Keep tile sizes well-balanced for double buffering:
    # - When A is already resident in SRAM, prefer keeping BK=K (zero-copy direct A reads!)
    #   and splitting N into >=2 tiles so DMA Ping-Pong prefetches B weights with zero A-copy cost.
    # - Otherwise, prefer splitting K into >=2 tiles so DMA overlaps both A and B prefetches.
    bm_cands = _candidate_tile_sizes(M, unit, 512)
    bn_cands = _candidate_tile_sizes(N, unit, min(1024, max_bn_dma))
    bk_cands = _candidate_tile_sizes(K, unit, min(1024, max_bk_dma))

    if enable_double_buffering:
        if a_resident_addr is not None and K <= max_bk_dma and N >= 2 * unit:
            # Prefer full K (zero A SRAM copy) + split N for Ping-Pong B prefetch!
            bk_cands = [K] + [bk for bk in bk_cands if bk != K]
            split_bn = [bn for bn in bn_cands if bn < N]
            if split_bn:
                bn_cands = split_bn + [N]
        elif K >= 2 * unit:
            split_bk = [bk for bk in bk_cands if bk < K]
            if split_bk:
                bk_cands = split_bk + [K]

    def _calc_footprint(bm: int, bn: int, bk: int, dbl: bool) -> int:
        slots = 2 if dbl else 1
        # A tile (if not fully resident or if K-tiled, we stage A tiles in ping-pong)
        a_sz = align_up(elem_storage_bytes(bm * bk, a_dtype), align)
        b_sz = align_up(elem_storage_bytes(bk * bn, b_dtype), align)
        sb_sz = 0
        if has_scale_b:
            cnt = ((bk * bn + group_size - 1) // group_size) if group_size > 0 else bn
            sb_sz = align_up(cnt * 4, align)
        aq_sz = align_up(bm * bk, align) if need_dyn_quant else 0
        sa_sz = align_up(bm * 4, align) if need_dyn_quant else 0
        c_acc_sz = align_up(bm * bn * 4, align)
        c_out_sz = 0 if c_dtype == NpuDtype.FP32 else align_up(elem_storage_bytes(bm * bn, c_dtype), align)
        bias_sz = align_up(elem_storage_bytes(bn, c_dtype), align) if has_bias else 0
        return slots * (a_sz + b_sz + sb_sz + aq_sz + sa_sz) + c_acc_sz + c_out_sz + bias_sz

    best_cfg: Optional[Tuple[float, int, int, int, bool]] = None
    for dbl in ([True, False] if enable_double_buffering else [False]):
        for bm in bm_cands:
            for bn in bn_cands:
                for bk in bk_cands:
                    if b_dtype == NpuDtype.INT4 and (bn % 2 != 0):
                        continue
                    fp = _calc_footprint(bm, bn, bk, dbl)
                    if fp <= ws_budget:
                        # Score: arithmetic intensity (FLOPs / bytes moved) + preference for 64-aligned & double-buf
                        bytes_tile = max(1, elem_storage_bytes(bm * bk, a_dtype) + elem_storage_bytes(bk * bn, b_dtype))
                        ai = (2.0 * bm * bn * bk) / float(bytes_tile)
                        overlap_bonus = 1.65 if (dbl and ((K > bk) or (N > bn))) else 1.0
                        zero_copy_a_bonus = 1.5 if (a_resident_addr is not None and bm == M and bk == K) else 1.0
                        score = ai * overlap_bonus * zero_copy_a_bonus
                        if best_cfg is None or score > best_cfg[0]:
                            best_cfg = (score, bm, bn, bk, dbl)
        if best_cfg is not None:
            break

    if best_cfg is None:
        # Ultra-safe fallback tile (fits even in tiny SRAM)
        bm = min(M, 32)
        bn = min(N, 32)
        bk = min(K, 32)
        dbl = False
    else:
        _, bm, bn, bk, dbl = best_cfg

    # Commit exact SRAM workspace offsets inside `arena`
    a_sz = align_up(elem_storage_bytes(bm * bk, a_dtype), align)
    b_sz = align_up(elem_storage_bytes(bk * bn, b_dtype), align)
    a0 = arena.alloc_workspace(a_sz)
    a1 = arena.alloc_workspace(a_sz) if dbl else a0
    b0 = arena.alloc_workspace(b_sz)
    b1 = arena.alloc_workspace(b_sz) if dbl else b0

    if has_scale_b:
        cnt = ((bk * bn + group_size - 1) // group_size) if group_size > 0 else bn
        sb_sz = align_up(cnt * 4, align)
        sb0 = arena.alloc_workspace(sb_sz)
        sb1 = arena.alloc_workspace(sb_sz) if dbl else sb0
    else:
        sb0 = sb1 = 0xFFFFFFFF

    if need_dyn_quant:
        aq0 = arena.alloc_workspace(align_up(bm * bk, align))
        aq1 = arena.alloc_workspace(align_up(bm * bk, align)) if dbl else aq0
        sa0 = arena.alloc_workspace(align_up(bm * 4, align))
        sa1 = arena.alloc_workspace(align_up(bm * 4, align)) if dbl else sa0
    else:
        aq0 = aq1 = 0xFFFFFFFF
        sa0 = sa1 = 0xFFFFFFFF

    c_acc = arena.alloc_workspace(align_up(bm * bn * 4, align))
    if c_dtype == NpuDtype.FP32:
        c_out = c_acc
    else:
        c_out = arena.alloc_workspace(align_up(elem_storage_bytes(bm * bn, c_dtype), align))

    bias_addr = arena.alloc_workspace(align_up(elem_storage_bytes(bn, c_dtype), align)) if has_bias else 0xFFFFFFFF
    ws_used = arena._ws_cursor - arena._workspace_base

    return GemmSramTilePlan(
        M=M, N=N, K=K, BM=bm, BN=bn, BK=bk,
        double_buffered=dbl,
        a_dtype=a_dtype, b_dtype=b_dtype, c_dtype=c_dtype,
        a_slots=(a0, a1),
        b_slots=(b0, b1),
        scale_b_slots=(sb0, sb1),
        a_quant_slots=(aq0, aq1),
        scale_a_slots=(sa0, sa1),
        c_accum_addr=c_acc,
        c_out_addr=c_out,
        bias_addr=bias_addr,
        workspace_bytes=ws_used,
    )
