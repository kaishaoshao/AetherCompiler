"""
Runtime: Multi-Core On-Chip (`CORE_BARRIER`) & Multi-Card PCIe (`DMA_P2P_SEND/RECV`) Cloud NPU Simulators.

Extends `runtime/npu_simulator.py` with genuine multi-core & multi-card binary microcode execution:
  1. `MultiCoreNpuSimulator`:
     - Models a single Cloud NPU chip with `num_cores` (`2, 4, 8, ...`) independent `64x64 MAC`
       systolic cores, each owning a strictly isolated `32MB` local SRAM, sharing one chip-wide HBM
       (`64 GB @ 1.0 TB/s`) and synchronizing via hardware `CORE_BARRIER` instructions.
     - Executes all cores' `.bin` microcode in C99 lockstep barrier epochs with real chip-level
       HBM bandwidth contention accounting and exports a unified Multi-Core Chrome Trace!
  2. `MultiCardPcieNpuSimulator`:
     - Models `num_cards` (`2, 4, ...`) Cloud NPU cards interconnected over PCIe Gen4/Gen5
       (`pcie_bw_gbs = 32 GB/s` or `64 GB/s`, `1.2 us` P2P latency).
     - Each card owns a completely isolated HBM buffer; `DMA_P2P_SEND` / `DMA_P2P_RECV` perform
       real cross-card HBM byte transfers while overlapping with Matrix compute on `ENG_MAT`!
"""

from __future__ import annotations

import ctypes
import json
import math
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from compiler.backend.npu_isa import NpuEngine, NpuOpcode, NpuProgram
from compiler.ir.target_desc import CloudNpuProfile
from runtime.npu_simulator import (
    NpuExecutionReport,
    NpuHardwareFault,
    TraceEvent,
    _C_NpuSimConfig,
    _C_NpuSimStats,
    _C_NpuTraceRecord,
    _get_compiled_npu_sim_lib,
    pack_bf16_bytes,
    pack_f32_bytes,
    unpack_bf16_bytes,
    unpack_f32_bytes,
)


NPU_STOP_BARRIER = 1
NPU_STOP_P2P = 2


class _C_NpuCoreState(ctypes.Structure):
    _fields_ = [
        ("pc", ctypes.c_uint32),
        ("num_insns", ctypes.c_uint32),
        ("halted", ctypes.c_int32),
        ("waiting_barrier", ctypes.c_int32),
        ("barrier_mask", ctypes.c_uint32),
        ("barrier_id", ctypes.c_uint32),
        ("waiting_p2p", ctypes.c_int32),
        ("p2p_is_send", ctypes.c_int32),
        ("p2p_peer", ctypes.c_uint32),
        ("p2p_tag", ctypes.c_uint32),
        ("p2p_hbm_addr", ctypes.c_uint64),
        ("p2p_bytes", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
        ("hbm_regs", ctypes.c_uint64 * 16),
        ("eng_clock", ctypes.c_uint64 * 4),
        ("event_ready", ctypes.c_uint64 * 16),
        ("stats", _C_NpuSimStats),
    ]


@dataclass
class MultiCoreExecutionReport:
    profile: CloudNpuProfile
    num_cores: int
    total_cycles: int
    barrier_count: int
    per_core_reports: List[NpuExecutionReport]

    @property
    def estimated_time_us(self) -> float:
        return self.total_cycles / (self.profile.clock_ghz * 1e3)

    @property
    def aggregate_macs(self) -> int:
        return sum(r.total_macs for r in self.per_core_reports)

    @property
    def aggregate_mac_util_pct(self) -> float:
        if self.total_cycles == 0:
            return 0.0
        peak = self.total_cycles * self.profile.macs_per_cycle * self.num_cores
        return 100.0 * self.aggregate_macs / peak

    @property
    def aggregate_hbm_read_bytes(self) -> int:
        return sum(r.hbm_read_bytes for r in self.per_core_reports)

    @property
    def aggregate_hbm_write_bytes(self) -> int:
        return sum(r.hbm_write_bytes for r in self.per_core_reports)

    @property
    def effective_chip_hbm_bw_gbs(self) -> float:
        if self.total_cycles == 0:
            return 0.0
        tot = self.aggregate_hbm_read_bytes + self.aggregate_hbm_write_bytes
        return (tot / self.total_cycles) * self.profile.clock_ghz

    @property
    def load_balance_efficiency_pct(self) -> float:
        busy = [r.dma_busy_cycles + r.matrix_busy_cycles + r.vector_busy_cycles for r in self.per_core_reports]
        mx = max(busy) if busy else 0
        if mx == 0:
            return 100.0
        return 100.0 * (sum(busy) / len(busy)) / mx

    def summary(self) -> str:
        return (
            f"[Multi-Core NPU Report ({self.num_cores}x 64x64 MAC)] "
            f"cycles={self.total_cycles:,} ({self.estimated_time_us:.2f} us @ {self.profile.clock_ghz:.2f}GHz) | "
            f"Barriers={self.barrier_count} | LoadBal={self.load_balance_efficiency_pct:.1f}% | "
            f"AggMACs={self.aggregate_macs:,} (Util={self.aggregate_mac_util_pct:.1f}%) | "
            f"ChipHBM R/W={self.aggregate_hbm_read_bytes / 1e6:.2f}/{self.aggregate_hbm_write_bytes / 1e6:.2f} MB "
            f"({self.effective_chip_hbm_bw_gbs:.1f} GB/s)"
        )

    def to_chrome_trace(self) -> Dict[str, Any]:
        events: List[Dict[str, Any]] = [
            {"name": "process_name", "ph": "M", "pid": 1, "tid": 0, "args": {"name": f"{self.profile.name} ({self.num_cores}-Core)"}},
        ]
        ns_per_cyc = 1.0 / max(self.profile.clock_ghz, 1e-6)
        for cid, rep in enumerate(self.per_core_reports):
            base_tid = cid * 10
            events.append({"name": "thread_name", "ph": "M", "pid": 1, "tid": base_tid + 1, "args": {"name": f"Core{cid}_DMA"}})
            events.append({"name": "thread_name", "ph": "M", "pid": 1, "tid": base_tid + 2, "args": {"name": f"Core{cid}_Matrix64x64"}})
            events.append({"name": "thread_name", "ph": "M", "pid": 1, "tid": base_tid + 3, "args": {"name": f"Core{cid}_VectorLLM"}})
            for ev in rep.trace:
                dur = max(1, ev.end_cycle - ev.start_cycle)
                events.append({
                    "name": ev.opcode.name,
                    "cat": f"C{cid}_{ev.engine.name}",
                    "ph": "X",
                    "pid": 1,
                    "tid": base_tid + int(ev.engine),
                    "ts": round(ev.start_cycle * ns_per_cyc * 1e-3, 4),
                    "dur": round(dur * ns_per_cyc * 1e-3, 4),
                    "args": {"core": cid, "pc": ev.pc, "cycles": dur, "bytes": ev.bytes_moved, "macs": ev.macs},
                })
        return {"traceEvents": events, "displayTimeUnit": "ns"}

    def save_chrome_trace(self, path: str) -> str:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_chrome_trace(), f, indent=2)
        return path


class MultiCoreNpuSimulator:
    """
    Single-Chip Multi-Core Cloud NPU Simulator:
      - 1 Shared Chip HBM buffer (`hbm_sim_bytes`)
      - `num_cores` strictly isolated private `32MB` SRAM buffers (`profile.sram_bytes_per_core`)
      - Native C99 lockstep `CORE_BARRIER` epoch execution with shared HBM bandwidth contention!
    """

    def __init__(
        self,
        profile: Optional[CloudNpuProfile] = None,
        hbm_sim_bytes: int = 16 * 1024 * 1024,
    ):
        self.profile = profile or CloudNpuProfile(num_cores=4)
        self.num_cores = max(1, int(self.profile.num_cores))
        self.hbm_size = int(hbm_sim_bytes)
        self.sram_size = int(self.profile.sram_bytes_per_core)
        self._hbm = (ctypes.c_uint8 * self.hbm_size)()
        self._srams = [(ctypes.c_uint8 * self.sram_size)() for _ in range(self.num_cores)]
        self._lib = _get_compiled_npu_sim_lib()

    def write_hbm_bytes(self, offset: int, data: bytes) -> None:
        if offset < 0 or offset + len(data) > self.hbm_size:
            raise ValueError(f"HBM write OOB: [{offset}, {offset + len(data)}) > {self.hbm_size}")
        ctypes.memmove(ctypes.addressof(self._hbm) + offset, data, len(data))

    def read_hbm_bytes(self, offset: int, num_bytes: int) -> bytes:
        if offset < 0 or offset + num_bytes > self.hbm_size:
            raise ValueError(f"HBM read OOB: [{offset}, {offset + num_bytes}) > {self.hbm_size}")
        return ctypes.string_at(ctypes.addressof(self._hbm) + offset, num_bytes)

    def write_hbm_f32(self, offset: int, values: Sequence[float]) -> None:
        self.write_hbm_bytes(offset, pack_f32_bytes(values))

    def read_hbm_f32(self, offset: int, count: int) -> List[float]:
        return unpack_f32_bytes(self.read_hbm_bytes(offset, count * 4))

    def load_hbm_from_file(self, offset: int, filepath: str) -> int:
        file_size = os.path.getsize(filepath)
        if offset < 0 or offset + file_size > self.hbm_size:
            raise ValueError(f"HBM file load OOB: [{offset}, {offset + file_size}) > {self.hbm_size}")
        mv = memoryview(self._hbm).cast("B")[offset : offset + file_size]
        with open(filepath, "rb") as f:
            n_read = f.readinto(mv)
        return int(n_read or 0)

    def run_binaries(
        self,
        core_binaries: Sequence[bytes],
        max_trace_per_core: int = 8192,
    ) -> MultiCoreExecutionReport:
        if len(core_binaries) != self.num_cores:
            raise ValueError(f"Expected {self.num_cores} core binaries, got {len(core_binaries)}")

        prog_bufs = [(ctypes.c_uint8 * len(b)).from_buffer_copy(b) for b in core_binaries]
        prog_ptrs = (ctypes.c_void_p * self.num_cores)(*[ctypes.addressof(pb) for pb in prog_bufs])
        prog_lens = (ctypes.c_uint64 * self.num_cores)(*[len(b) for b in core_binaries])
        sram_ptrs = (ctypes.c_void_p * self.num_cores)(*[ctypes.addressof(s) for s in self._srams])

        c_cfg = _C_NpuSimConfig(
            mac_rows=self.profile.mac_rows,
            mac_cols=self.profile.mac_cols,
            sram_bytes=self.sram_size,
            dma_startup_cycles=self.profile.dma_startup_cycles,
            matrix_drain_cycles=self.profile.matrix_pipeline_latency_cycles,
            vector_lanes=self.profile.vector_lanes,
            vector_startup_cycles=self.profile.vector_startup_cycles,
            clock_ghz=self.profile.clock_ghz,
            dma_bytes_per_cycle=self.profile.dma_bytes_per_cycle,
            sram_bytes_per_cycle=self.profile.sram_bw_gbs_per_core / max(self.profile.clock_ghz, 1e-6),
            pcie_bytes_per_cycle=self.profile.pcie_bytes_per_cycle,
            hbm_bytes_per_cycle=self.profile.hbm_bytes_per_cycle,
        )

        stats_arr = (_C_NpuSimStats * self.num_cores)()
        trace_arrs = [
            (_C_NpuTraceRecord * max(1, max_trace_per_core))() if max_trace_per_core > 0 else None
            for _ in range(self.num_cores)
        ]
        trace_ptr_arr = (ctypes.POINTER(_C_NpuTraceRecord) * self.num_cores)(
            *[
                ctypes.cast(ta, ctypes.POINTER(_C_NpuTraceRecord)) if ta is not None else ctypes.POINTER(_C_NpuTraceRecord)()
                for ta in trace_arrs
            ]
        )
        out_barriers = ctypes.c_uint32(0)

        rc = self._lib.npu_sim_execute_multicore(
            self.num_cores,
            prog_ptrs,
            prog_lens,
            ctypes.byref(self._hbm),
            self.hbm_size,
            sram_ptrs,
            self.sram_size,
            ctypes.byref(c_cfg),
            stats_arr,
            trace_ptr_arr if max_trace_per_core > 0 else None,
            max_trace_per_core,
            ctypes.byref(out_barriers),
        )
        if rc != 0:
            fault_pc = -1
            for c in range(self.num_cores):
                if stats_arr[c].status != 0:
                    fault_pc = stats_arr[c].fault_pc
                    break
            raise NpuHardwareFault(rc, fault_pc, f"multi-core status={rc}")

        per_core: List[NpuExecutionReport] = []
        for c in range(self.num_cores):
            cs = stats_arr[c]
            evs: List[TraceEvent] = []
            if trace_arrs[c] is not None:
                for i in range(cs.trace_count):
                    r = trace_arrs[c][i]
                    evs.append(TraceEvent(
                        pc=r.pc, opcode=NpuOpcode(r.opcode), engine=NpuEngine(r.engine),
                        start_cycle=r.start_cycle, end_cycle=r.end_cycle,
                        bytes_moved=r.bytes_moved, macs=r.macs,
                    ))
            per_core.append(NpuExecutionReport(
                profile=self.profile,
                instructions_executed=cs.instructions_executed,
                total_cycles=cs.total_cycles,
                dma_busy_cycles=cs.dma_busy_cycles,
                matrix_busy_cycles=cs.matrix_busy_cycles,
                vector_busy_cycles=cs.vector_busy_cycles,
                hbm_read_bytes=cs.hbm_read_bytes,
                hbm_write_bytes=cs.hbm_write_bytes,
                sram_copy_bytes=cs.sram_copy_bytes,
                pcie_bytes=cs.pcie_bytes,
                total_macs=cs.total_macs,
                total_vec_ops=cs.total_vec_ops,
                trace=evs,
            ))

        max_cyc = max((r.total_cycles for r in per_core), default=0)
        return MultiCoreExecutionReport(
            profile=self.profile,
            num_cores=self.num_cores,
            total_cycles=max_cyc,
            barrier_count=int(out_barriers.value),
            per_core_reports=per_core,
        )


# ---------------------------------------------------------------------------
# Multi-Card PCIe Tensor-Parallel Simulator (Isolated Per-Card HBM + P2P DMA)
# ---------------------------------------------------------------------------

@dataclass
class MultiCardExecutionReport:
    profile: CloudNpuProfile
    num_cards: int
    total_cycles: int
    pcie_transfers: int
    pcie_bytes_total: int
    pcie_busy_cycles: int
    per_card_reports: List[NpuExecutionReport]

    @property
    def estimated_time_us(self) -> float:
        return self.total_cycles / (self.profile.clock_ghz * 1e3)

    @property
    def aggregate_macs(self) -> int:
        return sum(r.total_macs for r in self.per_card_reports)

    def summary(self) -> str:
        return (
            f"[Multi-Card PCIe NPU Report ({self.num_cards} Cards @ PCIe {self.profile.pcie_bw_gbs:.0f}GB/s)] "
            f"cycles={self.total_cycles:,} ({self.estimated_time_us:.2f} us @ {self.profile.clock_ghz:.2f}GHz) | "
            f"PCIe Xfers={self.pcie_transfers} ({self.pcie_bytes_total / 1024:.1f} KB, "
            f"PCIeBusy={self.pcie_busy_cycles:,} cyc) | AggMACs={self.aggregate_macs:,}"
        )


class MultiCardPcieNpuSimulator:
    """
    Multi-Card PCIe Cloud NPU Simulator:
      - `num_cards` completely isolated HBM buffers + isolated 32MB SRAM buffers.
      - Executes `DMA_P2P_SEND` / `DMA_P2P_RECV` with REAL cross-card HBM byte transfers,
        PCIe startup latency (`pcie_latency_cycles = 1200`), PCIe link bandwidth (`pcie_bw_gbs`),
        and TRUE async Matrix-Compute vs PCIe-DMA overlap!
    """

    def __init__(
        self,
        profile: Optional[CloudNpuProfile] = None,
        hbm_sim_bytes_per_card: int = 8 * 1024 * 1024,
        pcie_latency_cycles: int = 1200,
    ):
        self.profile = profile or CloudNpuProfile(num_cards=2)
        self.num_cards = max(1, int(self.profile.num_cards))
        self.hbm_size = int(hbm_sim_bytes_per_card)
        self.sram_size = int(self.profile.sram_bytes_per_core)
        self.pcie_latency_cycles = int(pcie_latency_cycles)
        self._hbms = [(ctypes.c_uint8 * self.hbm_size)() for _ in range(self.num_cards)]
        self._srams = [(ctypes.c_uint8 * self.sram_size)() for _ in range(self.num_cards)]
        self._lib = _get_compiled_npu_sim_lib()

    def write_card_hbm_bytes(self, card_id: int, offset: int, data: bytes) -> None:
        if offset < 0 or offset + len(data) > self.hbm_size:
            raise ValueError(f"Card {card_id} HBM write OOB")
        ctypes.memmove(ctypes.addressof(self._hbms[card_id]) + offset, data, len(data))

    def read_card_hbm_bytes(self, card_id: int, offset: int, num_bytes: int) -> bytes:
        if offset < 0 or offset + num_bytes > self.hbm_size:
            raise ValueError(f"Card {card_id} HBM read OOB")
        return ctypes.string_at(ctypes.addressof(self._hbms[card_id]) + offset, num_bytes)

    def write_card_hbm_f32(self, card_id: int, offset: int, values: Sequence[float]) -> None:
        self.write_card_hbm_bytes(card_id, offset, pack_f32_bytes(values))

    def read_card_hbm_f32(self, card_id: int, offset: int, count: int) -> List[float]:
        return unpack_f32_bytes(self.read_card_hbm_bytes(card_id, offset, count * 4))

    def run_card_binaries(
        self,
        card_binaries: Sequence[bytes],
        max_trace_per_card: int = 8192,
    ) -> MultiCardExecutionReport:
        if len(card_binaries) != self.num_cards:
            raise ValueError(f"Expected {self.num_cards} card binaries, got {len(card_binaries)}")

        prog_bufs = [(ctypes.c_uint8 * len(b)).from_buffer_copy(b) for b in card_binaries]
        states = [_C_NpuCoreState() for _ in range(self.num_cards)]
        for r in range(self.num_cards):
            rc = self._lib.npu_sim_init_core(ctypes.byref(prog_bufs[r]), len(card_binaries[r]), ctypes.byref(states[r]))
            if rc != 0:
                raise NpuHardwareFault(rc, -1, f"card {r} init failed")

        c_cfg = _C_NpuSimConfig(
            mac_rows=self.profile.mac_rows,
            mac_cols=self.profile.mac_cols,
            sram_bytes=self.sram_size,
            dma_startup_cycles=self.profile.dma_startup_cycles,
            matrix_drain_cycles=self.profile.matrix_pipeline_latency_cycles,
            vector_lanes=self.profile.vector_lanes,
            vector_startup_cycles=self.profile.vector_startup_cycles,
            clock_ghz=self.profile.clock_ghz,
            dma_bytes_per_cycle=self.profile.dma_bytes_per_cycle,
            sram_bytes_per_cycle=self.profile.sram_bw_gbs_per_core / max(self.profile.clock_ghz, 1e-6),
            pcie_bytes_per_cycle=self.profile.pcie_bytes_per_cycle,
            hbm_bytes_per_cycle=self.profile.hbm_bytes_per_cycle,
        )

        trace_arrs = [
            (_C_NpuTraceRecord * max(1, max_trace_per_card))() if max_trace_per_card > 0 else None
            for _ in range(self.num_cards)
        ]

        # Pending PCIe P2P queue: (src_card, dst_card, tag) -> (bytes_payload, send_end_cycle)
        pending_sends: Dict[Tuple[int, int, int], Tuple[bytes, int]] = {}
        pcie_bpc = max(self.profile.pcie_bytes_per_cycle, 1e-6)
        pcie_xfers = 0
        pcie_bytes_total = 0
        pcie_busy_cycles = 0

        max_iters = 100000
        for _ in range(max_iters):
            if all(st.halted for st in states):
                break
            progressed = False
            for r in range(self.num_cards):
                st = states[r]
                if st.halted:
                    continue
                if st.waiting_p2p:
                    # Try to resolve pending SEND or RECV
                    if st.p2p_is_send:
                        peer = int(st.p2p_peer)
                        tag = int(st.p2p_tag)
                        nb = int(st.p2p_bytes)
                        payload = self.read_card_hbm_bytes(r, int(st.p2p_hbm_addr), nb)
                        cyc = self.pcie_latency_cycles + int(math.ceil(nb / pcie_bpc))
                        st_c = int(st.eng_clock[int(NpuEngine.DMA)])
                        end_c = st_c + cyc
                        st.eng_clock[int(NpuEngine.DMA)] = end_c
                        st.stats.dma_busy_cycles += cyc
                        st.stats.pcie_bytes += nb
                        pending_sends[(r, peer, tag)] = (payload, end_c)
                        pcie_xfers += 1
                        pcie_bytes_total += nb
                        pcie_busy_cycles += cyc
                        st.waiting_p2p = 0
                        progressed = True
                    else:
                        peer = int(st.p2p_peer)
                        tag = int(st.p2p_tag)
                        key = (peer, r, tag)
                        if key in pending_sends:
                            payload, send_end_c = pending_sends.pop(key)
                            nb = int(st.p2p_bytes)
                            self.write_card_hbm_bytes(r, int(st.p2p_hbm_addr), payload[:nb])
                            # Recv DMA finishes no earlier than peer's PCIe send arrival!
                            cur_dma = int(st.eng_clock[int(NpuEngine.DMA)])
                            st.eng_clock[int(NpuEngine.DMA)] = max(cur_dma, send_end_c)
                            st.stats.pcie_bytes += nb
                            st.waiting_p2p = 0
                            progressed = True
                        else:
                            continue

                # Step card r until next P2P op or HALT
                t_ptr = ctypes.cast(trace_arrs[r], ctypes.POINTER(_C_NpuTraceRecord)) if trace_arrs[r] is not None else None
                rc = self._lib.npu_sim_step_core(
                    ctypes.byref(prog_bufs[r]),
                    ctypes.byref(self._hbms[r]),
                    self.hbm_size,
                    ctypes.byref(self._srams[r]),
                    self.sram_size,
                    ctypes.byref(c_cfg),
                    ctypes.byref(st),
                    t_ptr,
                    max_trace_per_card,
                    0,  # stop_on_barrier
                    1,  # stop_on_p2p
                    1,  # allow_inner_omp
                )
                if rc < 0:
                    raise NpuHardwareFault(rc, st.stats.fault_pc, f"card {r} fault")
                progressed = True

            if not progressed:
                raise RuntimeError("Deadlock detected in MultiCardPcieNpuSimulator (unmatched DMA_P2P_SEND/RECV)!")

        reports: List[NpuExecutionReport] = []
        for r in range(self.num_cards):
            cs = states[r].stats
            cs.total_cycles = max(
                states[r].eng_clock[int(NpuEngine.DMA)],
                states[r].eng_clock[int(NpuEngine.MATRIX)],
                states[r].eng_clock[int(NpuEngine.VECTOR)],
            )
            evs: List[TraceEvent] = []
            if trace_arrs[r] is not None:
                for i in range(cs.trace_count):
                    tr = trace_arrs[r][i]
                    evs.append(TraceEvent(
                        pc=tr.pc, opcode=NpuOpcode(tr.opcode), engine=NpuEngine(tr.engine),
                        start_cycle=tr.start_cycle, end_cycle=tr.end_cycle,
                        bytes_moved=tr.bytes_moved, macs=tr.macs,
                    ))
            reports.append(NpuExecutionReport(
                profile=self.profile,
                instructions_executed=cs.instructions_executed,
                total_cycles=cs.total_cycles,
                dma_busy_cycles=cs.dma_busy_cycles,
                matrix_busy_cycles=cs.matrix_busy_cycles,
                vector_busy_cycles=cs.vector_busy_cycles,
                hbm_read_bytes=cs.hbm_read_bytes,
                hbm_write_bytes=cs.hbm_write_bytes,
                sram_copy_bytes=cs.sram_copy_bytes,
                pcie_bytes=cs.pcie_bytes,
                total_macs=cs.total_macs,
                total_vec_ops=cs.total_vec_ops,
                trace=evs,
            ))

        return MultiCardExecutionReport(
            profile=self.profile,
            num_cards=self.num_cards,
            total_cycles=max((r.total_cycles for r in reports), default=0),
            pcie_transfers=pcie_xfers,
            pcie_bytes_total=pcie_bytes_total,
            pcie_busy_cycles=pcie_busy_cycles,
            per_card_reports=reports,
        )
