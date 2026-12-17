"""AetherCompiler Explicit Engine State Contracts (`aether.state_contract.v1`).

Translates compiler-derived state dependencies (producer, read demand, stability,
update law) into deterministic, engine-agnostic runtime contracts:
  1. Producer-Keyed State Merging: groups consumers reading the same
     `(producer_key, coord_system)` and takes the UNION of retention bounds
     (`full` U `window(w)` = `full`; `window(w1)` U `window(w2)` = `window(max)`).
  2. Joint Prefix Recoverability `R(S) = intersect_i R_i(S_i)`:
     - Complete stable KV history supports arbitrary backward truncation.
     - Recurrent carries, linear-attention summaries, and bounded windows can
       ONLY recover at saved COW snapshots (direct truncation is forbidden!).
  3. Memory Footprint & Co-Design Estimator: quantifies savings from O(w) window
     retention and cross-branch/cross-layer producer sharing vs naive full-prefix.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Literal

STATE_CONTRACT_SCHEMA = "aether.state_contract.v1"

StateKind = Literal[
    "kv_full",
    "kv_window",
    "short_conv_window",
    "recurrent_carry",
    "linear_attn_summary",
]
RetentionKind = Literal["full", "window", "latest_only"]
RecoverabilityKind = Literal["arbitrary_truncate", "snapshot_only", "block_boundary"]


@dataclass
class StateDemand:
    """Single consumer's demand on a persistent state producer."""
    producer_key: str
    coord_system: str
    consumer_op: str
    kind: StateKind
    retention: RetentionKind
    window_size: int  # >0 for window; 0 for full or latest_only
    shape_per_token: tuple[int, ...]  # e.g. (num_kv_heads, head_dim) or carry shape
    dtype: str = "f32"
    num_tensors: int = 1  # 2 for (K, V) pair; 1 for carry / conv window / summary


@dataclass
class StateEntry:
    """Merged physical persistent state contract exported to runtime engines."""
    state_id: str
    producer_key: str
    coord_system: str
    kind: StateKind
    retention: RetentionKind
    window_size: int
    recoverability: RecoverabilityKind
    shape_per_token: list[int]
    dtype: str
    num_tensors: int
    consumers: list[str] = field(default_factory=list)
    carry_bytes: int = 0  # Non-zero for fixed-size carry / summary states

    def bytes_per_token(self) -> int:
        elem_bytes = {"f32": 4, "f16": 2, "bf16": 2, "fp8_e4m3fn": 1, "i8": 1}.get(self.dtype, 4)
        elems = 1
        for d in self.shape_per_token:
            elems *= max(int(d), 1)
        return elems * elem_bytes * self.num_tensors


@dataclass
class StateContract:
    """Whole-model deterministic state contract (`aether.state_contract.v1`)."""
    schema: str
    model_name: str
    time_axis: int
    incremental_safe: bool
    fallback_reason: str | None
    joint_recoverability: RecoverabilityKind
    states: list[StateEntry] = field(default_factory=list)
    logical_consumer_count: int = 0
    physical_state_count: int = 0
    shared_producer_count: int = 0

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return p

    def estimate_memory_bytes(self, seq_len: int) -> dict:
        """Compare physical state memory (with O(w) eviction + producer sharing)
        against naive unshared full-prefix caching at sequence length `seq_len`."""
        physical_bytes = 0
        naive_bytes = 0
        for st in self.states:
            bpt = st.bytes_per_token()
            n_cons = max(len(st.consumers), 1)
            if st.retention == "full":
                physical_bytes += bpt * seq_len
                naive_bytes += bpt * seq_len * n_cons
            elif st.retention == "window":
                w = max(st.window_size, 1)
                physical_bytes += bpt * min(seq_len, w)
                naive_bytes += bpt * seq_len * n_cons
            else:  # latest_only (fixed-size carry / linear-attn summary)
                cbytes = st.carry_bytes if st.carry_bytes > 0 else bpt
                physical_bytes += cbytes
                # Naive full-prefix without algebraic compression or carry stores O(seq_len)
                naive_bytes += bpt * seq_len * n_cons
        ratio = (naive_bytes / physical_bytes) if physical_bytes > 0 else 1.0
        return {
            "seq_len": seq_len,
            "physical_bytes": physical_bytes,
            "naive_full_unshared_bytes": naive_bytes,
            "compression_ratio": round(ratio, 2),
        }


def _recoverability_for_state(kind: StateKind, retention: RetentionKind) -> RecoverabilityKind:
    if kind == "kv_full" and retention == "full":
        return "arbitrary_truncate"
    return "snapshot_only"


def compute_joint_recoverability(states: list[StateEntry]) -> RecoverabilityKind:
    """InferGen §6.2 Theorem: R(S) = intersect_i R_i(S_i).
    Adding even ONE carry/summary/bounded-window state narrows whole-model recovery
    from arbitrary prefix truncation to saved COW snapshots only."""
    if not states:
        return "arbitrary_truncate"
    for st in states:
        if st.recoverability == "snapshot_only":
            return "snapshot_only"
    for st in states:
        if st.recoverability == "block_boundary":
            return "block_boundary"
    return "arbitrary_truncate"


def build_state_contract(
    model_name: str,
    time_axis: int,
    demands: list[StateDemand],
    *,
    incremental_safe: bool = True,
    fallback_reason: str | None = None,
) -> StateContract:
    """Merge consumer demands by `(producer_key, coord_system)` and derive joint R(S)."""
    if not incremental_safe:
        return StateContract(
            schema=STATE_CONTRACT_SCHEMA,
            model_name=model_name,
            time_axis=time_axis,
            incremental_safe=False,
            fallback_reason=fallback_reason or "prefix_stability_violated",
            joint_recoverability="snapshot_only",
            states=[],
            logical_consumer_count=len(demands),
            physical_state_count=0,
            shared_producer_count=0,
        )

    grouped: dict[tuple[str, str], list[StateDemand]] = {}
    for d in demands:
        key = (d.producer_key, d.coord_system)
        grouped.setdefault(key, []).append(d)

    entries: list[StateEntry] = []
    shared_cnt = 0
    for idx, ((pkey, csys), dlist) in enumerate(grouped.items()):
        # Union of retention demands across all consumers of the SAME producer
        kinds = {d.kind for d in dlist}
        rets = {d.retention for d in dlist}
        if "full" in rets:
            merged_ret: RetentionKind = "full"
            merged_win = 0
            merged_kind: StateKind = "kv_full" if ("kv_full" in kinds or "kv_window" in kinds) else dlist[0].kind
        elif "window" in rets:
            merged_ret = "window"
            merged_win = max(d.window_size for d in dlist)
            merged_kind = "kv_window" if "kv_window" in kinds else dlist[0].kind
        else:
            merged_ret = "latest_only"
            merged_win = 0
            merged_kind = dlist[0].kind

        rep = dlist[0]
        rec = _recoverability_for_state(merged_kind, merged_ret)
        elem_bytes = {"f32": 4, "f16": 2, "bf16": 2, "fp8_e4m3fn": 1, "i8": 1}.get(rep.dtype, 4)
        carry_bytes = 0
        if merged_ret == "latest_only":
            elems = 1
            for dim in rep.shape_per_token:
                elems *= max(int(dim), 1)
            carry_bytes = elems * elem_bytes * rep.num_tensors

        consumers = [d.consumer_op for d in dlist]
        if len(consumers) > 1:
            shared_cnt += 1

        entries.append(StateEntry(
            state_id=f"state_{idx}_{pkey}",
            producer_key=pkey,
            coord_system=csys,
            kind=merged_kind,
            retention=merged_ret,
            window_size=merged_win,
            recoverability=rec,
            shape_per_token=list(rep.shape_per_token),
            dtype=rep.dtype,
            num_tensors=rep.num_tensors,
            consumers=consumers,
            carry_bytes=carry_bytes,
        ))

    joint_rec = compute_joint_recoverability(entries)
    return StateContract(
        schema=STATE_CONTRACT_SCHEMA,
        model_name=model_name,
        time_axis=time_axis,
        incremental_safe=True,
        fallback_reason=None,
        joint_recoverability=joint_rec,
        states=entries,
        logical_consumer_count=len(demands),
        physical_state_count=len(entries),
        shared_producer_count=shared_cnt,
    )
