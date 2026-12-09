"""
Backend: Cloud NPU/DSA Binary Microcode Compiler (`CloudNpuCodegen`).

Compiles an optimized & memory-planned Aether `Graph` directly into an executable
Aether-NPU V1 binary microcode stream (`.bin` / `NpuProgram`) targeting the
`64x64 MAC Systolic Array + 64-lane Vector LLM Unit + 32MB Explicit SRAM + 64GB HBM`:

  1. Explicit 32MB On-Chip SRAM Allocation & Activation Residency (`SramArena`):
     - Keeps intermediate LLM activations (`norm`, `q/k/v`, `q_rot`, `ctx_out`, `gate`, `up`, ...)
       strictly on-chip inside 32MB SRAM across producer -> consumer chains (`enable_sram_fusion=True`),
       eliminating redundant HBM round-trips and freeing slots immediately at last-use liveness!
  2. 3-Stage Ping-Pong DMA Double Buffering (`enable_double_buffering=True`):
     - Flattens `(m_tile, n_tile, k_tile)` GEMM tiles into a race-free Ping-Pong software pipeline
       synchronized via hardware Scoreboard events (`SYNC_SET` / `SYNC_WAIT`):
         Stage 1 (DMA)    : Prefetch next tile (A/B/scales) into Pong SRAM slot
         Stage 2 (Matrix) : Execute 64x64 Systolic `MAT_GEMM` on Ping SRAM slot (with optional on-chip
                            `VEC_DYN_QUANT` for W8A8/W4A8!)
         Stage 3 (Vec/DMA): Bias/Cast epilogue + store completed tile (or write directly to SRAM resident!)
  3. On-Chip SRAM-Resident Prefill GQA Attention:
     - Compiles `attention` directly into 64x64 Matrix `Q@K^T` -> Vector `VEC_SOFTMAX(causal)` ->
       64x64 Matrix `P@V` with `[S, S]` scores strictly resident in 32MB SRAM (zero HBM score spills!).
  4. Full LLM Operator & 7-Precision Support:
     - `FP32`, `BF16`, `FP16`, `FP8_E4M3`, `W8A8` (with on-chip `VEC_DYN_QUANT`), `W4A8`, `W4A16`.
     - `embedding`, `rmsnorm`, `fused_add_rmsnorm`, `matmul`, `fused_matmul_add[_relu]`,
       `quant_matmul`, `fused_horizontal_qkv_matmul`, `rope`, `paged_kv_append`,
       `fused_rope_paged_kv_append`, `attention`, `paged_attention`, `fused_silu_mul`,
       `silu`, `add`, `mul`, `cast`, `softmax`, `dma_transfer`.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from compiler.backend.npu_isa import (
    NpuDtype,
    NpuEngine,
    NpuPrecMode,
    NpuProgram,
    SRAM_ADDR_NONE,
    dtype_name_to_code,
    insn_dma_copy_sram,
    insn_dma_load_2d,
    insn_dma_store_2d,
    insn_halt,
    insn_mat_gemm,
    insn_mat_moe_swiglu,
    insn_set_hbm_base,
    insn_sync_set,
    insn_sync_wait,
    insn_vec_add,
    insn_vec_cast,
    insn_vec_dyn_quant,
    insn_vec_embedding,
    insn_vec_gelu,
    insn_vec_layernorm,
    insn_vec_mul,
    insn_vec_paged_attn,
    insn_vec_paged_kv_append,
    insn_vec_rmsnorm,
    insn_vec_rope,
    insn_vec_scale,
    insn_vec_silu_mul,
    insn_vec_softmax,
)
from compiler.backend.npu_sram_planner import (
    GemmSramTilePlan,
    SramArena,
    SramSlot,
    align_up,
    elem_storage_bytes,
    solve_gemm_sram_tiling,
)
from compiler.frontend.nd_utils import flatten_nd, unflatten_nd
from compiler.frontend.numeric_types import (
    decode_bf16_u16,
    decode_fp8_e4m3_u8,
    encode_bf16_u16,
    encode_fp16_u16,
    encode_fp8_e4m3_u8,
)
from compiler.ir.target_desc import CloudNpuProfile
from runtime.npu_simulator import (
    AetherNpuSimulator,
    NpuExecutionReport,
    pack_bf16_bytes,
    pack_f32_bytes,
    pack_int8_bytes,
    unpack_bf16_bytes,
    unpack_f32_bytes,
)


def _tensor_npu_dtype(t: Any) -> NpuDtype:
    dt = (getattr(t, "dtype", "float32") or "float32").lower()
    if dt == "uint8":
        return NpuDtype.INT4
    return dtype_name_to_code(dt)


def _tensor_byte_size(t: Any) -> int:
    dt = (getattr(t, "dtype", "float32") or "float32").lower()
    n = int(t.num_elements)
    if dt in ("uint8", "int8", "fp8_e4m3", "fp8"):
        return n
    if dt in ("bfloat16", "bf16", "float16", "fp16"):
        return n * 2
    if dt == "int4":
        return (n + 1) // 2
    return n * 4


def pack_tensor_values_to_bytes(values: Sequence[Any], dtype: str) -> bytes:
    """Packs flat numeric tensor values into exact hardware HBM byte representation."""
    dt = (dtype or "float32").lower()
    if dt in ("float32", "fp32"):
        return pack_f32_bytes([float(x) for x in values])
    if dt in ("bfloat16", "bf16"):
        return pack_bf16_bytes([float(x) for x in values])
    if dt in ("float16", "fp16"):
        return struct.pack(f"<{len(values)}H", *[encode_fp16_u16(float(x)) for x in values])
    if dt in ("fp8_e4m3", "fp8"):
        return bytes(encode_fp8_e4m3_u8(float(x)) for x in values)
    if dt == "int8":
        return pack_int8_bytes([int(round(float(x))) for x in values])
    if dt == "uint8":
        return bytes(int(round(float(x))) & 0xFF for x in values)
    return pack_f32_bytes([float(x) for x in values])


def unpack_bytes_to_floats(raw: bytes, num_elements: int, dtype: str) -> List[float]:
    dt = (dtype or "float32").lower()
    if dt in ("float32", "fp32"):
        return unpack_f32_bytes(raw[: num_elements * 4])
    if dt in ("bfloat16", "bf16"):
        return unpack_bf16_bytes(raw[: num_elements * 2])
    if dt in ("float16", "fp16"):
        return list(struct.unpack(f"<{num_elements}e", raw[: num_elements * 2]))
    if dt in ("fp8_e4m3", "fp8"):
        return [decode_fp8_e4m3_u8(b) for b in raw[:num_elements]]
    if dt == "int8":
        return [float(x) for x in struct.unpack(f"<{num_elements}b", raw[:num_elements])]
    if dt == "uint8":
        return [float(b) for b in raw[:num_elements]]
    return unpack_f32_bytes(raw[: num_elements * 4])


@dataclass
class CloudNpuCompiledArtifact:
    """Self-contained compiled Cloud NPU binary executable + HBM memory manifest."""
    name: str
    profile: CloudNpuProfile
    program: NpuProgram
    binary: bytes
    hbm_bytes_required: int
    peak_sram_bytes: int
    peak_resident_sram_bytes: int
    hbm_bytes_saved_by_sram_fusion: int
    sram_resident_hits: int
    double_buffered_gemms: int
    tensor_hbm_offsets: Dict[str, int]
    tensor_dtypes: Dict[str, str]
    tensor_shapes: Dict[str, Tuple[int, ...]]
    input_names: List[str]
    output_names: List[str]
    constant_blobs: Dict[str, bytes] = field(default_factory=dict)

    def create_simulator(self, extra_hbm_bytes: int = 0) -> AetherNpuSimulator:
        """Instantiates an AetherNpuSimulator preloaded with all compiled constant weights."""
        hbm_cap = align_up(max(64 * 1024, self.hbm_bytes_required + extra_hbm_bytes), 4096)
        sim = AetherNpuSimulator(profile=self.profile, hbm_sim_bytes=hbm_cap)
        for name, blob in self.constant_blobs.items():
            sim.write_hbm_bytes(self.tensor_hbm_offsets[name], blob)
        return sim

    def execute(
        self,
        inputs: Dict[str, Any],
        sim: Optional[AetherNpuSimulator] = None,
        max_trace_events: int = 8192,
    ) -> Tuple[List[Any], NpuExecutionReport]:
        """Writes inputs into HBM, runs assembled `.bin` microcode, and reads outputs back."""
        if sim is None:
            sim = self.create_simulator()
        for name, val in inputs.items():
            if name not in self.tensor_hbm_offsets:
                continue
            flat = flatten_nd(val) if isinstance(val, (list, tuple)) else [val]
            blob = pack_tensor_values_to_bytes(flat, self.tensor_dtypes[name])
            sim.write_hbm_bytes(self.tensor_hbm_offsets[name], blob)

        report = sim.run_binary(self.binary, max_trace_events=max_trace_events)

        outputs: List[Any] = []
        for out_name in self.output_names:
            off = self.tensor_hbm_offsets[out_name]
            shape = self.tensor_shapes[out_name]
            dt = self.tensor_dtypes[out_name]
            n_el = 1
            for d in shape:
                n_el *= int(d)
            n_bytes = int(n_el * (4 if dt in ("float32", "fp32") else (2 if dt in ("bfloat16", "bf16", "float16", "fp16") else 1)))
            raw = sim.read_hbm_bytes(off, n_bytes)
            flat_f = unpack_bytes_to_floats(raw, n_el, dt)
            outputs.append(unflatten_nd(flat_f, shape) if len(shape) > 1 else flat_f)
        return outputs, report

    def summary(self) -> str:
        return (
            f"CloudNpuArtifact[{self.name}]: {len(self.program)} insns ({len(self.binary):,} B microcode) | "
            f"HBM={self.hbm_bytes_required / 1e6:.2f} MB | "
            f"PeakSRAM={self.peak_sram_bytes / (1024 * 1024):.2f}/{self.profile.sram_bytes_per_core // (1024 * 1024)} MB "
            f"(Resident={self.peak_resident_sram_bytes / 1024:.1f} KB, Hits={self.sram_resident_hits}, "
            f"HBM Saved={self.hbm_bytes_saved_by_sram_fusion / 1024:.1f} KB) | "
            f"DoubleBufGEMMs={self.double_buffered_gemms}"
        )


class CloudNpuCodegen:
    """
    Compiles an Aether `Graph` (post-fusion & memory-planning) into an Aether-NPU V1
    binary microcode program with explicit 32MB SRAM management and 3-stage DMA double buffering.
    """

    def __init__(
        self,
        profile: Optional[CloudNpuProfile] = None,
        enable_double_buffering: bool = True,
        enable_sram_fusion: bool = True,
        quant_activation_mode: str = "w4a8",  # "w4a8" or "w4a16" for INT4 quant_matmul
    ):
        self.profile = profile or CloudNpuProfile()
        self.enable_double_buffering = enable_double_buffering
        self.enable_sram_fusion = enable_sram_fusion
        self.quant_activation_mode = quant_activation_mode.lower()

    # --- Low-level DMA & Sync helpers ---

    def _emit_dma_1d(
        self,
        prog: NpuProgram,
        is_load: bool,
        hbm_addr: int,
        sram_addr: int,
        num_bytes: int,
        comment: str = "",
    ) -> None:
        """Emits 1D contiguous DMA transfer of arbitrary byte length (handles uint16 row_bytes)."""
        if num_bytes <= 0:
            return
        max_row = 32768  # 64B-aligned chunk safely <= 65535
        offset = 0
        rem = num_bytes
        if rem > max_row:
            full_rows = rem // max_row
            while full_rows > 0:
                chunk_rows = min(full_rows, 65535)
                if is_load:
                    prog.emit(insn_dma_load_2d(hbm_addr + offset, sram_addr + offset, chunk_rows, max_row, comment=comment))
                else:
                    prog.emit(insn_dma_store_2d(sram_addr + offset, hbm_addr + offset, chunk_rows, max_row, comment=comment))
                moved = chunk_rows * max_row
                offset += moved
                rem -= moved
                full_rows -= chunk_rows
                comment = ""
        if rem > 0:
            if is_load:
                prog.emit(insn_dma_load_2d(hbm_addr + offset, sram_addr + offset, 1, rem, comment=comment))
            else:
                prog.emit(insn_dma_store_2d(sram_addr + offset, hbm_addr + offset, 1, rem, comment=comment))

    def _stage_tensor_to_sram(
        self,
        prog: NpuProgram,
        tensor: Any,
        arena: SramArena,
        consumer_engine: NpuEngine,
        event_id: int = 0,
    ) -> Tuple[int, bool]:
        """
        Ensures `tensor` is available in SRAM for `consumer_engine`.
        Returns `(sram_addr, was_resident)`. If already resident in SRAM, emits ZERO DMA!
        """
        slot = arena.get_resident(tensor.name)
        if slot is not None:
            arena.hbm_bytes_saved_by_residency += _tensor_byte_size(tensor)
            return slot.offset, True

        nbytes = _tensor_byte_size(tensor)
        sram_addr = arena.alloc_workspace(nbytes)
        # Ensure prior Vector/Matrix readers finished using recycled transient workspace
        prog.emit(insn_sync_set(NpuEngine.VECTOR, 14))
        prog.emit(insn_sync_wait(NpuEngine.DMA, 14))
        self._emit_dma_1d(prog, True, int(tensor.allocated_offset), sram_addr, nbytes, comment=f"load {tensor.name}")
        prog.emit(insn_sync_set(NpuEngine.DMA, event_id))
        prog.emit(insn_sync_wait(consumer_engine, event_id))
        return sram_addr, False

    def _alloc_output_sram(
        self,
        tensor: Any,
        arena: SramArena,
        can_stay_resident: bool,
    ) -> Tuple[int, bool]:
        """Allocates SRAM destination for `tensor`; keeps resident if eligible and fits."""
        nbytes = _tensor_byte_size(tensor)
        if can_stay_resident:
            dt = _tensor_npu_dtype(tensor)
            slot = arena.try_alloc_resident(tensor.name, nbytes, dt, tuple(int(d) for d in tensor.shape))
            if slot is not None:
                arena.hbm_bytes_saved_by_residency += nbytes
                return slot.offset, True
        return arena.alloc_workspace(nbytes), False

    def _commit_output_to_hbm_if_needed(
        self,
        prog: NpuProgram,
        tensor: Any,
        sram_addr: int,
        is_resident: bool,
        producer_engine: NpuEngine,
        event_id: int = 1,
    ) -> None:
        if is_resident:
            return
        nbytes = _tensor_byte_size(tensor)
        prog.emit(insn_sync_set(producer_engine, event_id))
        prog.emit(insn_sync_wait(NpuEngine.DMA, event_id))
        self._emit_dma_1d(prog, False, int(tensor.allocated_offset), sram_addr, nbytes, comment=f"store {tensor.name}")

    # --- Matrix Engine: 3-Stage Ping-Pong Tiled GEMM / Quant-GEMM ---

    def _resolve_gemm_precision(
        self,
        op: str,
        A: Any,
        B: Any,
        C: Any,
        node_attrs: Dict[str, Any],
    ) -> Tuple[NpuPrecMode, NpuDtype, NpuDtype, NpuDtype, bool, int]:
        a_dt = _tensor_npu_dtype(A)
        c_dt = _tensor_npu_dtype(C)
        if op == "quant_matmul":
            qdt = (node_attrs.get("quant_dtype", "") or "").lower()
            is_int4 = (qdt == "int4") or (getattr(B, "dtype", "").lower() == "uint8")
            gs = int(node_attrs.get("group_size", 32))
            if is_int4:
                if self.quant_activation_mode == "w4a16":
                    # W4A16 accepts BF16 or FP16 activation directly (cast if FP32)
                    return NpuPrecMode.W4A16, a_dt, NpuDtype.INT4, c_dt, True, gs
                # Default W4A8: dynamically quantize A on Vector Engine -> INT8 x INT4 on 64x64 MAC!
                return NpuPrecMode.W4A8, a_dt, NpuDtype.INT4, c_dt, True, gs
            # INT8 weights -> W8A8 with on-chip dynamic activation quant!
            return NpuPrecMode.W8A8, a_dt, NpuDtype.INT8, c_dt, True, gs

        b_dt = _tensor_npu_dtype(B)
        if a_dt == NpuDtype.BF16 and b_dt == NpuDtype.BF16:
            return NpuPrecMode.BF16, a_dt, b_dt, c_dt, False, 0
        if a_dt == NpuDtype.FP16 and b_dt == NpuDtype.FP16:
            return NpuPrecMode.FP16, a_dt, b_dt, c_dt, False, 0
        if a_dt == NpuDtype.FP8_E4M3 and b_dt == NpuDtype.FP8_E4M3:
            return NpuPrecMode.FP8_E4M3, a_dt, b_dt, c_dt, False, 0
        if a_dt == NpuDtype.FP32 and b_dt == NpuDtype.FP32:
            return NpuPrecMode.FP32, a_dt, b_dt, c_dt, False, 0
        # Mixed float dtypes (e.g. FP32 input x BF16 weight): promote/cast in SRAM to higher-prec path
        return NpuPrecMode.BF16 if (NpuDtype.BF16 in (a_dt, b_dt)) else NpuPrecMode.FP32, a_dt, b_dt, c_dt, False, 0

    def _emit_tiled_gemm(
        self,
        prog: NpuProgram,
        node_name: str,
        op: str,
        A: Any,
        B: Any,
        C: Any,
        arena: SramArena,
        can_c_stay_resident: bool,
        bias_tensor: Optional[Any] = None,
        scales_tensor: Optional[Any] = None,
        node_attrs: Optional[Dict[str, Any]] = None,
        do_relu: bool = False,
    ) -> bool:
        """
        Emits a 3-Stage Ping-Pong DMA Double-Buffered tiled GEMM on the 64x64 Systolic Array.
        Returns True if genuine Ping-Pong double buffering (>1 tile) was activated.
        """
        attrs = node_attrs or {}
        M, K = int(A.shape[0]), int(A.shape[1])
        N = int(C.shape[1])
        prec, a_dt, b_dt, c_dt, is_quant, gs = self._resolve_gemm_precision(op, A, B, C, attrs)

        # If A is SRAM-resident, grab its slot before resetting workspace
        a_res_slot = arena.get_resident(A.name)
        if a_res_slot is not None:
            arena.hbm_bytes_saved_by_residency += _tensor_byte_size(A)

        # Reserve resident slot for C BEFORE solving workspace tiling so workspace never collides with C!
        c_res_slot: Optional[SramSlot] = None
        if can_c_stay_resident:
            c_res_slot = arena.try_alloc_resident(
                C.name, _tensor_byte_size(C), c_dt, tuple(int(d) for d in C.shape)
            )
            if c_res_slot is not None:
                arena.hbm_bytes_saved_by_residency += _tensor_byte_size(C)

        # Solve 64x64-aligned Ping-Pong SRAM tile plan strictly inside remaining SRAM!
        plan = solve_gemm_sram_tiling(
            M=M, N=N, K=K,
            prec=prec, a_dtype=a_dt, b_dtype=b_dt, c_dtype=c_dt,
            arena=arena, profile=self.profile,
            has_bias=(bias_tensor is not None),
            has_scale_b=is_quant,
            group_size=gs,
            enable_double_buffering=self.enable_double_buffering,
            a_resident_addr=(a_res_slot.offset if a_res_slot is not None else None),
        )

        # For flat group-wise quantized weights where N isn't cleanly divisible by group_size,
        # clamp to safe full-N / full-K single tile (only occurs on tiny synthetic shapes).
        if is_quant and gs > 0:
            if (N % gs != 0) or (plan.BN % gs != 0) or ((plan.BK * N) % gs != 0):
                # Re-plan with BN=N, BK=K if it fits in SRAM (always true for small odd shapes)
                arena.reset_workspace()
                a_sz = align_up(elem_storage_bytes(M * K, a_dt), 64)
                b_sz = align_up(elem_storage_bytes(K * N, b_dt), 64)
                sb_sz = align_up(((K * N + gs - 1) // gs) * 4, 64)
                need_dq = prec in (NpuPrecMode.W8A8, NpuPrecMode.W4A8)
                a0 = arena.alloc_workspace(a_sz)
                b0 = arena.alloc_workspace(b_sz)
                sb0 = arena.alloc_workspace(sb_sz)
                aq0 = arena.alloc_workspace(align_up(M * K, 64)) if need_dq else SRAM_ADDR_NONE
                sa0 = arena.alloc_workspace(align_up(M * 4, 64)) if need_dq else SRAM_ADDR_NONE
                c_acc = arena.alloc_workspace(align_up(M * N * 4, 64))
                c_out = c_acc if c_dt == NpuDtype.FP32 else arena.alloc_workspace(align_up(elem_storage_bytes(M * N, c_dt), 64))
                bias_a = arena.alloc_workspace(align_up(elem_storage_bytes(N, c_dt), 64)) if bias_tensor is not None else SRAM_ADDR_NONE
                plan = GemmSramTilePlan(
                    M=M, N=N, K=K, BM=M, BN=N, BK=K, double_buffered=False,
                    a_dtype=a_dt, b_dtype=b_dt, c_dtype=c_dt,
                    a_slots=(a0, a0), b_slots=(b0, b0), scale_b_slots=(sb0, sb0),
                    a_quant_slots=(aq0, aq0), scale_a_slots=(sa0, sa0),
                    c_accum_addr=c_acc, c_out_addr=c_out, bias_addr=bias_a,
                    workspace_bytes=arena._ws_cursor - arena._workspace_base,
                )

        # Extra scratch if W4A16 receives FP32 activation (must downcast A to BF16 in SRAM!)
        need_a_cast_to_bf16 = (prec == NpuPrecMode.W4A16 and a_dt == NpuDtype.FP32) or (
            prec == NpuPrecMode.BF16 and a_dt != NpuDtype.BF16
        )
        a_cast_slots = (SRAM_ADDR_NONE, SRAM_ADDR_NONE)
        if need_a_cast_to_bf16:
            csz = align_up(plan.BM * plan.BK * 2, 64)
            c0 = arena.alloc_workspace(csz)
            c1 = arena.alloc_workspace(csz) if plan.double_buffered else c0
            a_cast_slots = (c0, c1)

        # Build flat tile task list: (m0, mc, n0, nc, k0, kc, is_first_k, is_last_k)
        tasks: List[Tuple[int, int, int, int, int, int, bool, bool]] = []
        for m0 in range(0, M, plan.BM):
            mc = min(plan.BM, M - m0)
            for n0 in range(0, N, plan.BN):
                nc = min(plan.BN, N - n0)
                k_starts = list(range(0, K, plan.BK))
                for ki, k0 in enumerate(k_starts):
                    kc = min(plan.BK, K - k0)
                    tasks.append((m0, mc, n0, nc, k0, kc, ki == 0, ki == len(k_starts) - 1))

        use_dbl = plan.double_buffered and len(tasks) > 1
        need_dyn_quant = prec in (NpuPrecMode.W8A8, NpuPrecMode.W4A8)

        # Synchronize DMA/Matrix/Vector cleanly before starting this GEMM node
        prog.emit(insn_sync_set(NpuEngine.VECTOR, 14))
        prog.emit(insn_sync_set(NpuEngine.MATRIX, 15))
        prog.emit(insn_sync_wait(NpuEngine.DMA, 14))
        prog.emit(insn_sync_wait(NpuEngine.DMA, 15))

        hbm_a = int(A.allocated_offset)
        hbm_b = int(B.allocated_offset)
        hbm_c = int(C.allocated_offset)
        hbm_sb = int(scales_tensor.allocated_offset) if scales_tensor is not None else 0
        hbm_bias = int(bias_tensor.allocated_offset) if bias_tensor is not None else 0
        trans_b = bool(attrs.get("transpose_b", False) or getattr(B, "attrs", {}).get("transpose_b", False))

        a_row_stride_bytes = elem_storage_bytes(K, a_dt)
        b_row_stride_bytes = elem_storage_bytes(K, b_dt) if trans_b else elem_storage_bytes(N, b_dt)
        c_row_stride_bytes = elem_storage_bytes(N, c_dt)

        def _emit_load_tile(task_idx: int, slot_idx: int) -> None:
            m0, mc, n0, nc, k0, kc, _fk, _lk = tasks[task_idx]
            # 1. Load A tile (skip HBM DMA if A is already resident in SRAM!)
            if a_res_slot is None:
                a_tile_row_b = elem_storage_bytes(kc, a_dt)
                a_src = hbm_a + m0 * a_row_stride_bytes + elem_storage_bytes(k0, a_dt)
                prog.emit(insn_dma_load_2d(
                    a_src, plan.a_slots[slot_idx],
                    rows=mc, row_bytes=a_tile_row_b,
                    hbm_stride_bytes=a_row_stride_bytes, sram_stride_bytes=a_tile_row_b,
                    comment=f"{node_name} load A[{m0}:{m0+mc},{k0}:{k0+kc}] -> s{slot_idx}",
                ))
            elif (mc != M) or (kc != K):
                # Copy sub-tile from resident A into workspace A slot (pure on-chip SRAM copy!)
                a_tile_row_b = elem_storage_bytes(kc, a_dt)
                if kc == K:
                    prog.emit(insn_dma_copy_sram(
                        a_res_slot.offset + m0 * a_row_stride_bytes,
                        plan.a_slots[slot_idx],
                        mc * a_tile_row_b,
                    ))
                else:
                    prog.emit(insn_dma_copy_sram(
                        a_res_slot.offset + m0 * a_row_stride_bytes + elem_storage_bytes(k0, a_dt),
                        plan.a_slots[slot_idx],
                        mc * a_tile_row_b,
                        rows=mc, row_bytes=a_tile_row_b,
                        src_stride=a_row_stride_bytes, dst_stride=a_tile_row_b,
                    ))

            # 2. Load B tile from HBM (supports both [K, N] and transposed [N, K] e.g. tied lm_head!)
            if trans_b:
                b_tile_row_b = elem_storage_bytes(kc, b_dt)
                b_src = hbm_b + n0 * b_row_stride_bytes + elem_storage_bytes(k0, b_dt)
                prog.emit(insn_dma_load_2d(
                    b_src, plan.b_slots[slot_idx],
                    rows=nc, row_bytes=b_tile_row_b,
                    hbm_stride_bytes=b_row_stride_bytes, sram_stride_bytes=b_tile_row_b,
                    comment=f"{node_name} load B^T[{n0}:{n0+nc},{k0}:{k0+kc}] -> s{slot_idx}",
                ))
            else:
                b_tile_row_b = elem_storage_bytes(nc, b_dt)
                b_src = hbm_b + k0 * b_row_stride_bytes + elem_storage_bytes(n0, b_dt)
                prog.emit(insn_dma_load_2d(
                    b_src, plan.b_slots[slot_idx],
                    rows=kc, row_bytes=b_tile_row_b,
                    hbm_stride_bytes=b_row_stride_bytes, sram_stride_bytes=b_tile_row_b,
                    comment=f"{node_name} load B[{k0}:{k0+kc},{n0}:{n0+nc}] -> s{slot_idx}",
                ))

            # 3. Load Quantization Scales B if quantized
            if is_quant and scales_tensor is not None:
                if gs > 0 and (N % gs == 0) and (nc % gs == 0):
                    g_per_row = N // gs
                    tile_g_per_row = nc // gs
                    sc_src = hbm_sb + (k0 * g_per_row + (n0 // gs)) * 4
                    prog.emit(insn_dma_load_2d(
                        sc_src, plan.scale_b_slots[slot_idx],
                        rows=kc, row_bytes=tile_g_per_row * 4,
                        hbm_stride_bytes=g_per_row * 4, sram_stride_bytes=tile_g_per_row * 4,
                    ))
                else:
                    n_sc = (kc * nc + gs - 1) // gs if gs > 0 else nc
                    self._emit_dma_1d(prog, True, hbm_sb, plan.scale_b_slots[slot_idx], n_sc * 4)

        def _emit_epilogue_and_store(m0: int, mc: int, n0: int, nc: int) -> None:
            # Matrix finished writing C_accum -> signal Event 6
            prog.emit(insn_sync_set(NpuEngine.MATRIX, 6))
            need_vec = (bias_tensor is not None) or (c_dt != NpuDtype.FP32)
            if bias_tensor is not None:
                # Load bias slice [n0:n0+nc]
                b_bytes = elem_storage_bytes(nc, _tensor_npu_dtype(bias_tensor))
                prog.emit(insn_dma_load_2d(
                    hbm_bias + elem_storage_bytes(n0, _tensor_npu_dtype(bias_tensor)),
                    plan.bias_addr, rows=1, row_bytes=b_bytes,
                ))
                prog.emit(insn_sync_set(NpuEngine.DMA, 9))
                prog.emit(insn_sync_wait(NpuEngine.VECTOR, 9))

            if need_vec:
                prog.emit(insn_sync_wait(NpuEngine.VECTOR, 6))
                if bias_tensor is not None:
                    # Cast bias to FP32 if needed or add directly in FP32
                    b_dt_actual = _tensor_npu_dtype(bias_tensor)
                    if b_dt_actual == NpuDtype.FP32:
                        prog.emit(insn_vec_add(
                            plan.c_accum_addr, plan.bias_addr, plan.c_accum_addr,
                            count=mc * nc, dtype=NpuDtype.FP32, broadcast_cols=nc, relu=do_relu,
                        ))
                    else:
                        # Downcast C_accum first then add bias in c_dt
                        prog.emit(insn_vec_cast(plan.c_accum_addr, plan.c_out_addr, mc * nc, NpuDtype.FP32, c_dt))
                        prog.emit(insn_vec_add(
                            plan.c_out_addr, plan.bias_addr, plan.c_out_addr,
                            count=mc * nc, dtype=c_dt, broadcast_cols=nc, relu=do_relu,
                        ))
                        b_dt_actual = NpuDtype.INT4  # mark cast done
                    if b_dt_actual == NpuDtype.FP32 and c_dt != NpuDtype.FP32:
                        prog.emit(insn_vec_cast(plan.c_accum_addr, plan.c_out_addr, mc * nc, NpuDtype.FP32, c_dt))
                elif c_dt != NpuDtype.FP32:
                    prog.emit(insn_vec_cast(plan.c_accum_addr, plan.c_out_addr, mc * nc, NpuDtype.FP32, c_dt))
                prog.emit(insn_sync_set(NpuEngine.VECTOR, 7))
                store_wait_evt = 7
            else:
                store_wait_evt = 6

            c_src = plan.c_out_addr
            c_tile_row_b = elem_storage_bytes(nc, c_dt)
            prog.emit(insn_sync_wait(NpuEngine.DMA, store_wait_evt))
            if c_res_slot is not None:
                # Copy completed tile into SRAM-resident C (ZERO HBM write!)
                if nc == N:
                    prog.emit(insn_dma_copy_sram(c_src, c_res_slot.offset + m0 * c_row_stride_bytes, mc * c_tile_row_b))
                else:
                    prog.emit(insn_dma_copy_sram(
                        c_src,
                        c_res_slot.offset + m0 * c_row_stride_bytes + elem_storage_bytes(n0, c_dt),
                        mc * c_tile_row_b,
                        rows=mc, row_bytes=c_tile_row_b,
                        src_stride=c_tile_row_b, dst_stride=c_row_stride_bytes,
                    ))
            else:
                prog.emit(insn_dma_store_2d(
                    c_src, hbm_c + m0 * c_row_stride_bytes + elem_storage_bytes(n0, c_dt),
                    rows=mc, row_bytes=c_tile_row_b,
                    hbm_stride_bytes=c_row_stride_bytes, sram_stride_bytes=c_tile_row_b,
                    comment=f"{node_name} store C[{m0}:{m0+mc},{n0}:{n0+nc}]",
                ))
            prog.emit(insn_sync_set(NpuEngine.DMA, 8))

        # --- Execute Unified Ping-Pong vs Serial Schedule ---
        if use_dbl:
            # Prologue: Prefetch tile 0 into slot 0
            _emit_load_tile(0, 0)
            prog.emit(insn_sync_set(NpuEngine.DMA, 0))

            for idx, (m0, mc, n0, nc, k0, kc, is_first_k, is_last_k) in enumerate(tasks):
                cur = idx & 1
                nxt = (idx + 1) & 1

                # Issue prefetch for tile idx+1 BEFORE running Matrix on tile idx!
                if idx + 1 < len(tasks):
                    if idx + 1 >= 2:
                        prog.emit(insn_sync_wait(NpuEngine.DMA, 2 + nxt, comment=f"wait free slot {nxt}"))
                    _emit_load_tile(idx + 1, nxt)
                    prog.emit(insn_sync_set(NpuEngine.DMA, nxt))

                # Determine A source in SRAM
                a_in_sram = (
                    a_res_slot.offset
                    if (a_res_slot is not None and mc == M and kc == K)
                    else plan.a_slots[cur]
                )

                # If new (m0, n0) output tile after a previous store, ensure C_accum store finished
                if is_first_k and idx > 0:
                    prog.emit(insn_sync_wait(NpuEngine.MATRIX, 8))

                # Optional on-chip Vector preprocessing (Dynamic Quant for W8A8/W4A8 or Cast for W4A16)
                if need_dyn_quant:
                    prog.emit(insn_sync_wait(NpuEngine.VECTOR, cur))
                    prog.emit(insn_vec_dyn_quant(
                        a_in_sram, plan.a_quant_slots[cur], plan.scale_a_slots[cur],
                        M=mc, K=kc, src_dtype=a_dt,
                    ))
                    prog.emit(insn_sync_set(NpuEngine.VECTOR, 4 + cur))
                    prog.emit(insn_sync_wait(NpuEngine.MATRIX, 4 + cur))
                    mat_a = plan.a_quant_slots[cur]
                    mat_sa = plan.scale_a_slots[cur]
                elif need_a_cast_to_bf16:
                    prog.emit(insn_sync_wait(NpuEngine.VECTOR, cur))
                    prog.emit(insn_vec_cast(a_in_sram, a_cast_slots[cur], mc * kc, a_dt, NpuDtype.BF16))
                    prog.emit(insn_sync_set(NpuEngine.VECTOR, 4 + cur))
                    prog.emit(insn_sync_wait(NpuEngine.MATRIX, 4 + cur))
                    mat_a = a_cast_slots[cur]
                    mat_sa = SRAM_ADDR_NONE
                else:
                    prog.emit(insn_sync_wait(NpuEngine.MATRIX, cur))
                    mat_a = a_in_sram
                    mat_sa = SRAM_ADDR_NONE

                prog.emit(insn_mat_gemm(
                    mat_a, plan.b_slots[cur], plan.c_accum_addr,
                    M=mc, N=nc, K=kc,
                    prec=prec,
                    sram_scale_b=plan.scale_b_slots[cur],
                    sram_scale_a=mat_sa,
                    group_size=gs,
                    accum=(not is_first_k),
                    out_fp32=True,
                    transpose_b=trans_b,
                    a_fp16=(prec == NpuPrecMode.W4A16 and a_dt == NpuDtype.FP16),
                    relu=(do_relu and is_last_k and bias_tensor is None),
                    comment=f"{node_name} mat t={idx} [{mc}x{kc}]x[{kc}x{nc}]",
                ))
                prog.emit(insn_sync_set(NpuEngine.MATRIX, 2 + cur))

                if is_last_k:
                    _emit_epilogue_and_store(m0, mc, n0, nc)
        else:
            # Serial schedule (double_buffering=False or single tile)
            for idx, (m0, mc, n0, nc, k0, kc, is_first_k, is_last_k) in enumerate(tasks):
                _emit_load_tile(idx, 0)
                prog.emit(insn_sync_set(NpuEngine.DMA, 0))
                a_in_sram = (
                    a_res_slot.offset
                    if (a_res_slot is not None and mc == M and kc == K)
                    else plan.a_slots[0]
                )
                if need_dyn_quant:
                    prog.emit(insn_sync_wait(NpuEngine.VECTOR, 0))
                    prog.emit(insn_vec_dyn_quant(
                        a_in_sram, plan.a_quant_slots[0], plan.scale_a_slots[0],
                        M=mc, K=kc, src_dtype=a_dt,
                    ))
                    prog.emit(insn_sync_set(NpuEngine.VECTOR, 4))
                    prog.emit(insn_sync_wait(NpuEngine.MATRIX, 4))
                    mat_a, mat_sa = plan.a_quant_slots[0], plan.scale_a_slots[0]
                elif need_a_cast_to_bf16:
                    prog.emit(insn_sync_wait(NpuEngine.VECTOR, 0))
                    prog.emit(insn_vec_cast(a_in_sram, a_cast_slots[0], mc * kc, a_dt, NpuDtype.BF16))
                    prog.emit(insn_sync_set(NpuEngine.VECTOR, 4))
                    prog.emit(insn_sync_wait(NpuEngine.MATRIX, 4))
                    mat_a, mat_sa = a_cast_slots[0], SRAM_ADDR_NONE
                else:
                    prog.emit(insn_sync_wait(NpuEngine.MATRIX, 0))
                    mat_a, mat_sa = a_in_sram, SRAM_ADDR_NONE

                prog.emit(insn_mat_gemm(
                    mat_a, plan.b_slots[0], plan.c_accum_addr,
                    M=mc, N=nc, K=kc, prec=prec,
                    sram_scale_b=plan.scale_b_slots[0], sram_scale_a=mat_sa,
                    group_size=gs, accum=(not is_first_k), out_fp32=True,
                    transpose_b=trans_b,
                    a_fp16=(prec == NpuPrecMode.W4A16 and a_dt == NpuDtype.FP16),
                    relu=(do_relu and is_last_k and bias_tensor is None),
                ))
                prog.emit(insn_sync_set(NpuEngine.MATRIX, 2))
                prog.emit(insn_sync_wait(NpuEngine.DMA, 2))
                if is_last_k:
                    _emit_epilogue_and_store(m0, mc, n0, nc)

        # Ensure trailing DMA store finishes before subsequent ops reuse workspace
        prog.emit(insn_sync_wait(NpuEngine.MATRIX, 8))
        prog.emit(insn_sync_wait(NpuEngine.VECTOR, 8))
        return use_dbl

    # --- Prefill GQA Attention: 100% On-Chip SRAM (Matrix Q@K^T -> Vector Softmax -> Matrix P@V) ---

    def _emit_sram_prefill_gqa_attention(
        self,
        prog: NpuProgram,
        node: Any,
        arena: SramArena,
        can_out_stay_resident: bool,
    ) -> None:
        Q, K_t, V_t = node.inputs[0], node.inputs[1], node.inputs[2]
        Out = node.outputs[0]
        Sq, D = int(Q.shape[0]), int(Q.shape[1])
        Skv, KV = int(K_t.shape[0]), int(K_t.shape[1])
        H = int(node.attrs["num_heads"])
        G = int(node.attrs.get("num_kv_heads", H))
        hd = D // H
        gqa_ratio = max(1, H // G)
        causal = bool(node.attrs.get("causal", True))
        scale = float(node.attrs.get("scale", 1.0 / math.sqrt(hd)))
        dt = _tensor_npu_dtype(Q)
        prec = {
            NpuDtype.FP32: NpuPrecMode.FP32,
            NpuDtype.BF16: NpuPrecMode.BF16,
            NpuDtype.FP16: NpuPrecMode.FP16,
            NpuDtype.FP8_E4M3: NpuPrecMode.FP8_E4M3,
        }.get(dt, NpuPrecMode.FP32)

        arena.reset_workspace()
        q_sram, _ = self._stage_tensor_to_sram(prog, Q, arena, NpuEngine.DMA, event_id=0)
        k_sram, _ = self._stage_tensor_to_sram(prog, K_t, arena, NpuEngine.DMA, event_id=0)
        v_sram, _ = self._stage_tensor_to_sram(prog, V_t, arena, NpuEngine.DMA, event_id=0)
        out_sram, out_res = self._alloc_output_sram(Out, arena, can_out_stay_resident)

        # Allocate per-head contiguous SRAM scratchpad: Q_h[Sq, hd], K_h[Skv, hd], V_h[Skv, hd], S[Sq, Skv], O_h[Sq, hd]
        qh_sram = arena.alloc_workspace(elem_storage_bytes(Sq * hd, dt))
        kh_sram = arena.alloc_workspace(elem_storage_bytes(Skv * hd, dt))
        vh_sram = arena.alloc_workspace(elem_storage_bytes(Skv * hd, dt))
        sc_sram = arena.alloc_workspace(elem_storage_bytes(Sq * Skv, dt))
        oh_sram = arena.alloc_workspace(elem_storage_bytes(Sq * hd, dt))

        hd_b = elem_storage_bytes(hd, dt)
        q_stride = elem_storage_bytes(D, dt)
        kv_stride = elem_storage_bytes(KV, dt)

        # Sync DMA before gathering head slices in SRAM
        prog.emit(insn_sync_set(NpuEngine.VECTOR, 10))
        prog.emit(insn_sync_set(NpuEngine.MATRIX, 11))
        prog.emit(insn_sync_wait(NpuEngine.DMA, 10))
        prog.emit(insn_sync_wait(NpuEngine.DMA, 11))

        last_kvh = -1
        for h in range(H):
            kvh = h // gqa_ratio
            # Gather Q_h [Sq, hd] via single 2D strided on-chip SRAM copy
            prog.emit(insn_dma_copy_sram(
                q_sram + h * hd_b, qh_sram, Sq * hd_b,
                rows=Sq, row_bytes=hd_b, src_stride=q_stride, dst_stride=hd_b,
            ))
            if kvh != last_kvh:
                prog.emit(insn_dma_copy_sram(
                    k_sram + kvh * hd_b, kh_sram, Skv * hd_b,
                    rows=Skv, row_bytes=hd_b, src_stride=kv_stride, dst_stride=hd_b,
                ))
                prog.emit(insn_dma_copy_sram(
                    v_sram + kvh * hd_b, vh_sram, Skv * hd_b,
                    rows=Skv, row_bytes=hd_b, src_stride=kv_stride, dst_stride=hd_b,
                ))
                last_kvh = kvh
            prog.emit(insn_sync_set(NpuEngine.DMA, 0))
            prog.emit(insn_sync_wait(NpuEngine.MATRIX, 0))

            # 1. Scores[Sq, Skv] = Q_h[Sq, hd] @ K_h^T[hd, Skv] on 64x64 Systolic Array!
            prog.emit(insn_mat_gemm(
                qh_sram, kh_sram, sc_sram, M=Sq, N=Skv, K=hd,
                prec=prec, transpose_b=True, out_fp32=(dt == NpuDtype.FP32),
                comment=f"{node.name} h={h} QK^T",
            ))
            prog.emit(insn_sync_set(NpuEngine.MATRIX, 1))
            prog.emit(insn_sync_wait(NpuEngine.VECTOR, 1))

            # 2. P[Sq, Skv] = Softmax(Scores * scale, causal) on Vector Unit (100% in SRAM!)
            prog.emit(insn_vec_softmax(
                sc_sram, sc_sram, M=Sq, N=Skv, scale=scale, causal=causal, dtype=dt,
                comment=f"{node.name} h={h} Softmax",
            ))
            prog.emit(insn_sync_set(NpuEngine.VECTOR, 2))
            prog.emit(insn_sync_wait(NpuEngine.MATRIX, 2))

            # 3. O_h[Sq, hd] = P[Sq, Skv] @ V_h[Skv, hd] on 64x64 Systolic Array!
            prog.emit(insn_mat_gemm(
                sc_sram, vh_sram, oh_sram, M=Sq, N=hd, K=Skv,
                prec=prec, out_fp32=(dt == NpuDtype.FP32),
                comment=f"{node.name} h={h} PV",
            ))
            prog.emit(insn_sync_set(NpuEngine.MATRIX, 3))
            prog.emit(insn_sync_wait(NpuEngine.DMA, 3))

            # Scatter O_h back into out_sram [Sq, H*hd] via single 2D strided SRAM copy
            prog.emit(insn_dma_copy_sram(
                oh_sram, out_sram + h * hd_b, Sq * hd_b,
                rows=Sq, row_bytes=hd_b, src_stride=hd_b, dst_stride=q_stride,
            ))

        self._commit_output_to_hbm_if_needed(prog, Out, out_sram, out_res, NpuEngine.DMA, event_id=4)

    # --- Main Graph Compiler Entry Point ---

    def emit_graph(self, graph: Any) -> CloudNpuCompiledArtifact:
        """Compiles an Aether `Graph` (with allocated HBM offsets) into a `.bin` microcode artifact."""
        prog = NpuProgram(
            name=graph.name,
            mac_rows=self.profile.mac_rows,
            mac_cols=self.profile.mac_cols,
            sram_bytes=self.profile.sram_bytes_per_core,
        )
        arena = SramArena(
            capacity_bytes=self.profile.sram_bytes_per_core,
            alignment=self.profile.dma_alignment_bytes,
            max_resident_ratio=0.375 if self.enable_sram_fusion else 0.0,
        )

        # 1. Exact liveness analysis & HBM output / alias classification
        output_names_set: Set[str] = {t.name for t in graph.outputs}
        input_names_set: Set[str] = {t.name for t in graph.inputs}
        hbm_aliased_names: Set[str] = set()
        input_offsets: Set[int] = {
            int(t.allocated_offset) for t in graph.inputs if getattr(t, "allocated_offset", None) is not None
        }
        for t in graph.get_all_tensors():
            if t.name not in input_names_set and getattr(t, "allocated_offset", None) in input_offsets:
                hbm_aliased_names.add(t.name)

        last_use_idx: Dict[str, int] = {}
        for idx, node in enumerate(graph.nodes):
            for inp in node.inputs:
                last_use_idx[inp.name] = idx
        for out_t in graph.outputs:
            last_use_idx[out_t.name] = len(graph.nodes)

        def _can_stay_resident(t: Any) -> bool:
            if not self.enable_sram_fusion:
                return False
            if t.name in output_names_set or t.name in hbm_aliased_names:
                return False
            if last_use_idx.get(t.name, -1) < 0:
                return False
            # Keep activations up to 25% of SRAM resident (leaving >= 50% for Ping-Pong GEMM tiles)
            return _tensor_byte_size(t) <= (self.profile.sram_bytes_per_core // 4)

        double_buffered_gemms = 0

        # 2. Emit microcode node-by-node in topological order
        for idx, node in enumerate(graph.nodes):
            op = node.op_type
            arena.reset_workspace()

            if op in ("matmul", "fused_matmul_add", "fused_matmul_add_relu", "quant_matmul"):
                A = node.inputs[0]
                B = node.inputs[1]
                C = node.outputs[0]
                scales_t = node.inputs[2] if op == "quant_matmul" else None
                bias_t = None
                if op in ("fused_matmul_add", "fused_matmul_add_relu") and len(node.inputs) >= 3:
                    bias_t = node.inputs[2]
                elif op == "quant_matmul" and len(node.inputs) >= 4:
                    bias_t = node.inputs[3]
                used_dbl = self._emit_tiled_gemm(
                    prog, node.name, op, A, B, C, arena,
                    can_c_stay_resident=_can_stay_resident(C),
                    bias_tensor=bias_t,
                    scales_tensor=scales_t,
                    node_attrs=node.attrs,
                    do_relu=(op == "fused_matmul_add_relu") or (
                        op == "quant_matmul" and "relu" in str(node.attrs.get("epilogue", "")).lower()
                    ),
                )
                if used_dbl:
                    double_buffered_gemms += 1

            elif op == "fused_horizontal_qkv_matmul":
                X = node.inputs[0]
                for wi, (W, Y) in enumerate(zip(node.inputs[1:], node.outputs)):
                    used_dbl = self._emit_tiled_gemm(
                        prog, f"{node.name}_w{wi}", "matmul", X, W, Y, arena,
                        can_c_stay_resident=_can_stay_resident(Y),
                    )
                    if used_dbl:
                        double_buffered_gemms += 1

            elif op == "embedding":
                ids_t, tab_t = node.inputs[0], node.inputs[1]
                out_t = node.outputs[0]
                M = int(ids_t.num_elements)
                D = int(tab_t.shape[1])
                dt = _tensor_npu_dtype(out_t)
                ids_sram, _ = self._stage_tensor_to_sram(prog, ids_t, arena, NpuEngine.VECTOR, event_id=0)
                out_sram, out_res = self._alloc_output_sram(out_t, arena, _can_stay_resident(out_t))
                prog.emit(insn_set_hbm_base(0, int(tab_t.allocated_offset), comment=f"emb {tab_t.name}"))
                prog.emit(insn_vec_embedding(0, ids_sram, out_sram, M=M, D=D, dtype=dt, comment=node.name))
                self._commit_output_to_hbm_if_needed(prog, out_t, out_sram, out_res, NpuEngine.VECTOR, event_id=1)

            elif op == "rmsnorm":
                x_t, w_t = node.inputs[0], node.inputs[1]
                out_t = node.outputs[0]
                M, D = int(x_t.shape[0]), int(x_t.shape[1])
                hd_attr = int(node.attrs.get("head_dim", 0) or 0)
                if hd_attr > 0 and hd_attr < D:
                    if D % hd_attr != 0:
                        raise ValueError(f"Per-head rmsnorm width {D} not divisible by head_dim {hd_attr}")
                    M = M * (D // hd_attr)
                    D = hd_attr
                eps = float(node.attrs.get("eps", 1e-5))
                dt = _tensor_npu_dtype(x_t)
                x_sram, _ = self._stage_tensor_to_sram(prog, x_t, arena, NpuEngine.VECTOR, event_id=0)
                w_sram, _ = self._stage_tensor_to_sram(prog, w_t, arena, NpuEngine.VECTOR, event_id=1)
                out_sram, out_res = self._alloc_output_sram(out_t, arena, _can_stay_resident(out_t))
                prog.emit(insn_vec_rmsnorm(x_sram, w_sram, out_sram, M=M, D=D, eps=eps, dtype=dt, comment=node.name))
                self._commit_output_to_hbm_if_needed(prog, out_t, out_sram, out_res, NpuEngine.VECTOR, event_id=2)

            elif op == "fused_add_rmsnorm":
                x_t, branch_t, w_t = node.inputs[0], node.inputs[1], node.inputs[2]
                res_out_t, norm_out_t = node.outputs[0], node.outputs[1]
                M, D = int(x_t.shape[0]), int(x_t.shape[1])
                eps = float(node.attrs.get("eps", 1e-5))
                dt = _tensor_npu_dtype(x_t)
                x_sram, _ = self._stage_tensor_to_sram(prog, x_t, arena, NpuEngine.VECTOR, event_id=0)
                b_sram, _ = self._stage_tensor_to_sram(prog, branch_t, arena, NpuEngine.VECTOR, event_id=1)
                w_sram, _ = self._stage_tensor_to_sram(prog, w_t, arena, NpuEngine.VECTOR, event_id=2)
                res_sram, res_res = self._alloc_output_sram(res_out_t, arena, _can_stay_resident(res_out_t))
                norm_sram, norm_res = self._alloc_output_sram(norm_out_t, arena, _can_stay_resident(norm_out_t))
                prog.emit(insn_vec_rmsnorm(
                    x_sram, w_sram, norm_sram, M=M, D=D, eps=eps, dtype=dt,
                    sram_residual_in=b_sram, sram_residual_out=res_sram, comment=node.name,
                ))
                self._commit_output_to_hbm_if_needed(prog, res_out_t, res_sram, res_res, NpuEngine.VECTOR, event_id=3)
                self._commit_output_to_hbm_if_needed(prog, norm_out_t, norm_sram, norm_res, NpuEngine.VECTOR, event_id=4)

            elif op == "rope":
                x_t, cos_t, sin_t = node.inputs[0], node.inputs[1], node.inputs[2]
                out_t = node.outputs[0]
                M, width = int(x_t.shape[0]), int(x_t.shape[1])
                hd = int(node.attrs.get("head_dim", width))
                n_heads = width // hd
                dt = _tensor_npu_dtype(x_t)
                x_sram, _ = self._stage_tensor_to_sram(prog, x_t, arena, NpuEngine.VECTOR, event_id=0)
                cos_sram, _ = self._stage_tensor_to_sram(prog, cos_t, arena, NpuEngine.VECTOR, event_id=1)
                sin_sram, _ = self._stage_tensor_to_sram(prog, sin_t, arena, NpuEngine.VECTOR, event_id=2)
                out_sram, out_res = self._alloc_output_sram(out_t, arena, _can_stay_resident(out_t))
                prog.emit(insn_vec_rope(x_sram, cos_sram, sin_sram, out_sram, M=M, num_heads=n_heads, head_dim=hd, dtype=dt, comment=node.name))
                self._commit_output_to_hbm_if_needed(prog, out_t, out_sram, out_res, NpuEngine.VECTOR, event_id=3)

            elif op == "paged_kv_append":
                c_in, rows_t, slots_t = node.inputs[0], node.inputs[1], node.inputs[2]
                c_out = node.outputs[0]
                # Copy cache if not in-place aliased
                if int(c_in.allocated_offset) != int(c_out.allocated_offset):
                    n_cb = _tensor_byte_size(c_in)
                    tmp_sram = arena.alloc_workspace(min(n_cb, 1024 * 1024))
                    off = 0
                    while off < n_cb:
                        blk = min(n_cb - off, 1024 * 1024)
                        self._emit_dma_1d(prog, True, int(c_in.allocated_offset) + off, tmp_sram, blk)
                        self._emit_dma_1d(prog, False, int(c_out.allocated_offset) + off, tmp_sram, blk)
                        off += blk
                    prog.emit(insn_sync_set(NpuEngine.DMA, 12))
                    prog.emit(insn_sync_wait(NpuEngine.VECTOR, 12))
                    arena.reset_workspace()

                M, kv_dim = int(rows_t.shape[0]), int(rows_t.shape[1])
                dt = _tensor_npu_dtype(rows_t)
                rows_sram, _ = self._stage_tensor_to_sram(prog, rows_t, arena, NpuEngine.VECTOR, event_id=0)
                slots_sram, _ = self._stage_tensor_to_sram(prog, slots_t, arena, NpuEngine.VECTOR, event_id=1)
                prog.emit(insn_set_hbm_base(1, int(c_out.allocated_offset), comment=f"kv_cache {c_out.name}"))
                prog.emit(insn_vec_paged_kv_append(
                    1, 1, rows_sram, SRAM_ADDR_NONE, slots_sram, M=M, kv_dim=kv_dim, dtype=dt, comment=node.name
                ))

            elif op == "fused_rope_paged_kv_append":
                c_in, k_in, cos_t, sin_t, slots_t = node.inputs[:5]
                c_out = node.outputs[0]
                if int(c_in.allocated_offset) != int(c_out.allocated_offset):
                    n_cb = _tensor_byte_size(c_in)
                    tmp_sram = arena.alloc_workspace(min(n_cb, 1024 * 1024))
                    off = 0
                    while off < n_cb:
                        blk = min(n_cb - off, 1024 * 1024)
                        self._emit_dma_1d(prog, True, int(c_in.allocated_offset) + off, tmp_sram, blk)
                        self._emit_dma_1d(prog, False, int(c_out.allocated_offset) + off, tmp_sram, blk)
                        off += blk
                    prog.emit(insn_sync_set(NpuEngine.DMA, 12))
                    prog.emit(insn_sync_wait(NpuEngine.VECTOR, 12))
                    arena.reset_workspace()

                M, kv_dim = int(k_in.shape[0]), int(k_in.shape[1])
                hd = int(node.attrs.get("head_dim", kv_dim))
                n_kv = kv_dim // hd
                dt = _tensor_npu_dtype(k_in)
                k_sram, _ = self._stage_tensor_to_sram(prog, k_in, arena, NpuEngine.VECTOR, event_id=0)
                cos_sram, _ = self._stage_tensor_to_sram(prog, cos_t, arena, NpuEngine.VECTOR, event_id=1)
                sin_sram, _ = self._stage_tensor_to_sram(prog, sin_t, arena, NpuEngine.VECTOR, event_id=2)
                slots_sram, _ = self._stage_tensor_to_sram(prog, slots_t, arena, NpuEngine.VECTOR, event_id=3)
                k_rot_sram = arena.alloc_workspace(_tensor_byte_size(k_in))
                prog.emit(insn_vec_rope(k_sram, cos_sram, sin_sram, k_rot_sram, M=M, num_heads=n_kv, head_dim=hd, dtype=dt, comment=f"{node.name} rope"))
                prog.emit(insn_set_hbm_base(1, int(c_out.allocated_offset)))
                prog.emit(insn_vec_paged_kv_append(
                    1, 1, k_rot_sram, SRAM_ADDR_NONE, slots_sram, M=M, kv_dim=kv_dim, dtype=dt, comment=f"{node.name} append"
                ))

            elif op == "attention":
                self._emit_sram_prefill_gqa_attention(prog, node, arena, _can_stay_resident(node.outputs[0]))

            elif op == "paged_attention":
                q_t, kc_t, vc_t, bt_t = node.inputs[0], node.inputs[1], node.inputs[2], node.inputs[3]
                out_t = node.outputs[0]
                Sq, D = int(q_t.shape[0]), int(q_t.shape[1])
                H = int(node.attrs["num_heads"])
                G = int(node.attrs.get("num_kv_heads", H))
                hd = D // H
                bs = int(node.attrs["block_size"])
                causal = bool(node.attrs.get("causal", True))
                dt = _tensor_npu_dtype(q_t)

                q_sram, _ = self._stage_tensor_to_sram(prog, q_t, arena, NpuEngine.VECTOR, event_id=0)
                bt_sram, _ = self._stage_tensor_to_sram(prog, bt_t, arena, NpuEngine.VECTOR, event_id=1)
                if len(node.inputs) >= 5:
                    ctx_sram, _ = self._stage_tensor_to_sram(prog, node.inputs[4], arena, NpuEngine.VECTOR, event_id=2)
                else:
                    raise ValueError("CloudNpuCodegen: paged_attention requires dynamic context_len tensor input[4].")
                out_sram, out_res = self._alloc_output_sram(out_t, arena, _can_stay_resident(out_t))

                prog.emit(insn_set_hbm_base(2, int(kc_t.allocated_offset), comment=f"k_cache {kc_t.name}"))
                prog.emit(insn_set_hbm_base(3, int(vc_t.allocated_offset), comment=f"v_cache {vc_t.name}"))
                prog.emit(insn_vec_paged_attn(
                    2, 3, q_sram, out_sram, bt_sram, ctx_sram,
                    M=Sq, num_heads=H, num_kv_heads=G, head_dim=hd, block_size=bs,
                    dtype=dt, causal=causal, scale=float(node.attrs.get("scale", 0.0) or 0.0),
                    comment=node.name,
                ))
                self._commit_output_to_hbm_if_needed(prog, out_t, out_sram, out_res, NpuEngine.VECTOR, event_id=3)

            elif op == "layernorm":
                x_t, g_t = node.inputs[0], node.inputs[1]
                b_t = node.inputs[2] if len(node.inputs) >= 3 else None
                out_t = node.outputs[0]
                M, D = int(x_t.shape[0]), int(x_t.shape[1])
                eps = float(node.attrs.get("eps", 1e-5))
                dt = _tensor_npu_dtype(x_t)
                x_sram, _ = self._stage_tensor_to_sram(prog, x_t, arena, NpuEngine.VECTOR, event_id=0)
                g_sram, _ = self._stage_tensor_to_sram(prog, g_t, arena, NpuEngine.VECTOR, event_id=1)
                b_sram = self._stage_tensor_to_sram(prog, b_t, arena, NpuEngine.VECTOR, event_id=2)[0] if b_t is not None else SRAM_ADDR_NONE
                out_sram, out_res = self._alloc_output_sram(out_t, arena, _can_stay_resident(out_t))
                prog.emit(insn_vec_layernorm(x_sram, g_sram, b_sram, out_sram, M=M, D=D, eps=eps, dtype=dt, comment=node.name))
                self._commit_output_to_hbm_if_needed(prog, out_t, out_sram, out_res, NpuEngine.VECTOR, event_id=3)

            elif op in ("gelu", "fused_gelu_mul"):
                x_t = node.inputs[0]
                u_t = node.inputs[1] if (op == "fused_gelu_mul" and len(node.inputs) >= 2) else None
                out_t = node.outputs[0]
                dt = _tensor_npu_dtype(x_t)
                x_sram, _ = self._stage_tensor_to_sram(prog, x_t, arena, NpuEngine.VECTOR, event_id=0)
                u_sram = self._stage_tensor_to_sram(prog, u_t, arena, NpuEngine.VECTOR, event_id=1)[0] if u_t is not None else SRAM_ADDR_NONE
                out_sram, out_res = self._alloc_output_sram(out_t, arena, _can_stay_resident(out_t))
                prog.emit(insn_vec_gelu(x_sram, out_sram, count=int(out_t.num_elements), sram_up=u_sram, dtype=dt, comment=node.name))
                self._commit_output_to_hbm_if_needed(prog, out_t, out_sram, out_res, NpuEngine.VECTOR, event_id=2)

            elif op in ("scale", "scaled_add"):
                # `scale`: inputs=[x], attrs={"alpha": a}; `scaled_add`: inputs=[res, branch], attrs={"alpha": a}
                if op == "scaled_add":
                    res_t, x_t = node.inputs[0], node.inputs[1]
                else:
                    res_t, x_t = None, node.inputs[0]
                out_t = node.outputs[0]
                alpha = float(node.attrs.get("alpha", 1.0))
                dt = _tensor_npu_dtype(x_t)
                x_sram, _ = self._stage_tensor_to_sram(prog, x_t, arena, NpuEngine.VECTOR, event_id=0)
                res_sram = self._stage_tensor_to_sram(prog, res_t, arena, NpuEngine.VECTOR, event_id=1)[0] if res_t is not None else SRAM_ADDR_NONE
                out_sram, out_res = self._alloc_output_sram(out_t, arena, _can_stay_resident(out_t))
                prog.emit(insn_vec_scale(x_sram, out_sram, count=int(out_t.num_elements), alpha=alpha, sram_residual=res_sram, dtype=dt, comment=node.name))
                self._commit_output_to_hbm_if_needed(prog, out_t, out_sram, out_res, NpuEngine.VECTOR, event_id=2)

            elif op == "moe_swiglu":
                # inputs: [x, router_w, input_w, output_w] (+ optional [input_scales, output_scales])
                x_t, r_w, in_w, out_w = node.inputs[0], node.inputs[1], node.inputs[2], node.inputs[3]
                in_sc = node.inputs[4] if len(node.inputs) >= 6 else None
                out_sc = node.inputs[5] if len(node.inputs) >= 6 else None
                out_t = node.outputs[0]
                M, H = int(x_t.shape[0]), int(x_t.shape[1])
                E = int(node.attrs["num_experts"])
                I = int(node.attrs["intermediate_size"])
                top_k = int(node.attrs["top_k"])
                dt = _tensor_npu_dtype(x_t)
                q_dt = str(node.attrs.get("quant_dtype", "")).lower()
                w_prec_code = 2 if q_dt == "int4" else (1 if q_dt == "int8" else 0)
                gs = int(node.attrs.get("group_size", 0)) if w_prec_code > 0 else 0
                x_sram, _ = self._stage_tensor_to_sram(prog, x_t, arena, NpuEngine.MATRIX, event_id=0)
                out_sram, out_res = self._alloc_output_sram(out_t, arena, _can_stay_resident(out_t))
                prog.emit(insn_set_hbm_base(4, int(r_w.allocated_offset), comment=f"moe_r {r_w.name}"))
                prog.emit(insn_set_hbm_base(5, int(in_w.allocated_offset), comment=f"moe_in {in_w.name}"))
                prog.emit(insn_set_hbm_base(6, int(out_w.allocated_offset), comment=f"moe_out {out_w.name}"))
                if in_sc is not None and out_sc is not None:
                    prog.emit(insn_set_hbm_base(7, int(in_sc.allocated_offset)))
                    prog.emit(insn_set_hbm_base(8, int(out_sc.allocated_offset)))
                prog.emit(insn_mat_moe_swiglu(
                    x_sram, out_sram, M=M, H=H, I=I, num_experts=E, top_k=top_k,
                    act_dtype=dt, w_prec_code=w_prec_code, group_size=gs, comment=node.name,
                ))
                self._commit_output_to_hbm_if_needed(prog, out_t, out_sram, out_res, NpuEngine.MATRIX, event_id=1)

            elif op == "fused_silu_mul":
                g_t, u_t = node.inputs[0], node.inputs[1]
                out_t = node.outputs[0]
                dt = _tensor_npu_dtype(g_t)
                g_sram, _ = self._stage_tensor_to_sram(prog, g_t, arena, NpuEngine.VECTOR, event_id=0)
                u_sram, _ = self._stage_tensor_to_sram(prog, u_t, arena, NpuEngine.VECTOR, event_id=1)
                out_sram, out_res = self._alloc_output_sram(out_t, arena, _can_stay_resident(out_t))
                prog.emit(insn_vec_silu_mul(g_sram, u_sram, out_sram, count=int(out_t.num_elements), dtype=dt, comment=node.name))
                self._commit_output_to_hbm_if_needed(prog, out_t, out_sram, out_res, NpuEngine.VECTOR, event_id=2)

            elif op == "silu":
                x_t, out_t = node.inputs[0], node.outputs[0]
                dt = _tensor_npu_dtype(x_t)
                x_sram, _ = self._stage_tensor_to_sram(prog, x_t, arena, NpuEngine.VECTOR, event_id=0)
                out_sram, out_res = self._alloc_output_sram(out_t, arena, _can_stay_resident(out_t))
                prog.emit(insn_vec_silu_mul(x_sram, SRAM_ADDR_NONE, out_sram, count=int(out_t.num_elements), dtype=dt, comment=node.name))
                self._commit_output_to_hbm_if_needed(prog, out_t, out_sram, out_res, NpuEngine.VECTOR, event_id=1)

            elif op in ("add", "mul"):
                a_t, b_t, out_t = node.inputs[0], node.inputs[1], node.outputs[0]
                # CanonicalizePass may place constant 1D bias first (a_t < b_t); swap so b_t is broadcast operand!
                if a_t.num_elements < b_t.num_elements:
                    a_t, b_t = b_t, a_t
                dt = _tensor_npu_dtype(a_t)
                a_sram, _ = self._stage_tensor_to_sram(prog, a_t, arena, NpuEngine.VECTOR, event_id=0)
                b_sram, _ = self._stage_tensor_to_sram(prog, b_t, arena, NpuEngine.VECTOR, event_id=1)
                out_sram, out_res = self._alloc_output_sram(out_t, arena, _can_stay_resident(out_t))
                bcast = int(b_t.num_elements) if (op == "add" and b_t.num_elements < a_t.num_elements) else 0
                if op == "add":
                    prog.emit(insn_vec_add(a_sram, b_sram, out_sram, count=int(out_t.num_elements), dtype=dt, broadcast_cols=bcast, comment=node.name))
                else:
                    prog.emit(insn_vec_mul(a_sram, b_sram, out_sram, count=int(out_t.num_elements), dtype=dt, comment=node.name))
                self._commit_output_to_hbm_if_needed(prog, out_t, out_sram, out_res, NpuEngine.VECTOR, event_id=2)

            elif op == "cast":
                x_t, out_t = node.inputs[0], node.outputs[0]
                src_dt, dst_dt = _tensor_npu_dtype(x_t), _tensor_npu_dtype(out_t)
                x_sram, _ = self._stage_tensor_to_sram(prog, x_t, arena, NpuEngine.VECTOR, event_id=0)
                out_sram, out_res = self._alloc_output_sram(out_t, arena, _can_stay_resident(out_t))
                prog.emit(insn_vec_cast(x_sram, out_sram, count=int(out_t.num_elements), src_dtype=src_dt, dst_dtype=dst_dt, comment=node.name))
                self._commit_output_to_hbm_if_needed(prog, out_t, out_sram, out_res, NpuEngine.VECTOR, event_id=1)

            elif op == "softmax":
                x_t, out_t = node.inputs[0], node.outputs[0]
                M, N_s = int(x_t.shape[0]), int(x_t.shape[1])
                dt = _tensor_npu_dtype(x_t)
                x_sram, _ = self._stage_tensor_to_sram(prog, x_t, arena, NpuEngine.VECTOR, event_id=0)
                out_sram, out_res = self._alloc_output_sram(out_t, arena, _can_stay_resident(out_t))
                prog.emit(insn_vec_softmax(x_sram, out_sram, M=M, N=N_s, scale=1.0, causal=False, dtype=dt, comment=node.name))
                self._commit_output_to_hbm_if_needed(prog, out_t, out_sram, out_res, NpuEngine.VECTOR, event_id=1)

            elif op == "dma_transfer":
                src_t, dst_t = node.inputs[0], node.outputs[0]
                if int(src_t.allocated_offset) != int(dst_t.allocated_offset):
                    n_b = _tensor_byte_size(src_t)
                    tmp = arena.alloc_workspace(n_b)
                    self._emit_dma_1d(prog, True, int(src_t.allocated_offset), tmp, n_b, comment=node.name)
                    self._emit_dma_1d(prog, False, int(dst_t.allocated_offset), tmp, n_b)

            else:
                raise NotImplementedError(f"CloudNpuCodegen: unsupported operator '{op}' (node='{node.name}').")

            # 3. Free resident SRAM slots whose lifetime ended at this node!
            for inp in node.inputs:
                if last_use_idx.get(inp.name, -1) == idx and arena.has_resident(inp.name):
                    arena.free_resident(inp.name)

        prog.emit(insn_halt("program_complete"))
        binary = prog.assemble(ensure_halt=True)

        # 4. Collect HBM offsets, dtypes, shapes, and pre-packed constant blobs
        tensor_offsets: Dict[str, int] = {}
        tensor_dtypes: Dict[str, str] = {}
        tensor_shapes: Dict[str, Tuple[int, ...]] = {}
        constant_blobs: Dict[str, bytes] = {}
        produced = {t.name for n in graph.nodes for t in n.outputs}
        max_hbm_end = 0
        for t in graph.get_all_tensors():
            off = int(getattr(t, "allocated_offset", 0) or 0)
            tensor_offsets[t.name] = off
            tensor_dtypes[t.name] = t.dtype
            tensor_shapes[t.name] = tuple(int(d) for d in t.shape)
            end = off + _tensor_byte_size(t)
            if end > max_hbm_end:
                max_hbm_end = end
            if t.initial_value is not None and t.name not in produced:
                flat = flatten_nd(t.initial_value)
                constant_blobs[t.name] = pack_tensor_values_to_bytes(flat, t.dtype)

        return CloudNpuCompiledArtifact(
            name=graph.name,
            profile=self.profile,
            program=prog,
            binary=binary,
            hbm_bytes_required=align_up(max(64, max_hbm_end), 64),
            peak_sram_bytes=arena.peak_sram_bytes,
            peak_resident_sram_bytes=arena.peak_resident_bytes,
            hbm_bytes_saved_by_sram_fusion=arena.hbm_bytes_saved_by_residency,
            sram_resident_hits=arena.resident_hits,
            double_buffered_gemms=double_buffered_gemms,
            tensor_hbm_offsets=tensor_offsets,
            tensor_dtypes=tensor_dtypes,
            tensor_shapes=tensor_shapes,
            input_names=[t.name for t in graph.inputs],
            output_names=[t.name for t in graph.outputs],
            constant_blobs=constant_blobs,
        )
