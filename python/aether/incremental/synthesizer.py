"""AetherCompiler Automatic Incremental Program Synthesizer (InferGen-Style on Aether IR).

Given an UNMODIFIED full-sequence training computation `Y = F(x_{1:T})` (ZERO KV cache,
ZERO buffer management, ZERO manual prefill/decode split!), this synthesizer:
  1. Propagates logical time coordinates & conservative prefix stability forward.
  2. Analyzes backward read demands at cross-token operations:
     - Token-local ops (Matmul(X, W), RMSNorm, SiLU, SwiGLU, Add, Mul, Scale) -> O(1) current-row
     - Causal Softmax Attention (Full & Sliding-Window `w`) -> Producer-keyed shared KV bank
     - Causal Linear Attention `(Q @ K^T * causal_mask) @ V` -> Algebraic factorization into O(1) summary M_t
     - Causal 1D Short Convolution (kernel `k`) -> O(k-1) trailing window ring buffer
     - Causal Prefix-Sum / Explicit Recurrence (`cumsum`) -> O(1) carry state
  3. Rejects non-causal / prefix-unstable graphs conservatively (`ReplayFallback`),
     NEVER emitting an unsound incremental program!
  4. Emits:
     - Executable `IncrementalStepProgram` with COW snapshot/restore & joint R(S) guard
     - Native Aether Step `Graph` exportable to `.aetherbc` -> Midend -> x86/RVV/CUDA/NPU
     - Explicit `StateContract` (`aether.state_contract.v1`) for pure-C99 `libaether_rt.a`!
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Callable

import numpy as np

from aether.dtype import DType, DeviceRef
from aether.graph import Graph, TensorType, Weight, ops as ae_ops
from aether.nn import CompiledModel
from aether.incremental.state_contract import (
    StateContract,
    StateDemand,
    StateEntry,
    build_state_contract,
)


@dataclass
class TrainOp:
    """Canonical operator node inside an unmodified full-sequence training trace."""
    op_id: str
    kind: str  # input, linear, rms_norm, silu, mul, add, scale, causal_attn, window_attn,
               # linear_attn, bidirectional_attn, causal_conv1d, cumsum, prefix_mean_norm
    inputs: list[str]
    attrs: dict[str, Any] = field(default_factory=dict)
    shape: tuple[int, ...] = ()  # (T, D) or (T, ...)


class TrainingGraphBuilder:
    """Lightweight declarative builder for unmodified full-sequence training models `Y = F(x_{1:T})`.
    Contains ZERO KV cache, ZERO state buffers, ZERO prefill/decode branching."""

    def __init__(self, name: str, hidden_dim: int, time_axis: int = 0) -> None:
        self.name = name
        self.hidden_dim = hidden_dim
        self.time_axis = time_axis
        self.ops: list[TrainOp] = []
        self.weights: dict[str, np.ndarray] = {}
        self.output_id: str = ""
        self._counter = 0
        self.input_id = self._add("input", [], shape=(-1, hidden_dim))

    def _add(self, kind: str, inputs: list[str], attrs: dict[str, Any] | None = None, shape: tuple[int, ...] = ()) -> str:
        oid = f"v{self._counter}_{kind}"
        self._counter += 1
        self.ops.append(TrainOp(oid, kind, inputs, attrs or {}, shape))
        return oid

    def linear(self, x: str, w_name: str, w: np.ndarray) -> str:
        self.weights[w_name] = np.asarray(w, dtype=np.float32)
        return self._add("linear", [x], {"weight": w_name}, shape=(-1, w.shape[1]))

    def rms_norm(self, x: str, w_name: str, w: np.ndarray, eps: float = 1e-6) -> str:
        self.weights[w_name] = np.asarray(w, dtype=np.float32)
        return self._add("rms_norm", [x], {"weight": w_name, "eps": eps}, shape=(-1, w.shape[0]))

    def silu(self, x: str) -> str:
        return self._add("silu", [x])

    def mul(self, a: str, b: str) -> str:
        return self._add("mul", [a, b])

    def add(self, a: str, b: str) -> str:
        return self._add("add", [a, b])

    def causal_attention(self, q: str, k: str, v: str, *, scale: float | None = None, window: int | None = None) -> str:
        kind = "window_attn" if window is not None else "causal_attn"
        return self._add(kind, [q, k, v], {"scale": scale, "window": window})

    def bidirectional_attention(self, q: str, k: str, v: str, *, scale: float | None = None) -> str:
        """Non-causal attention (violates prefix stability -> must trigger conservative ReplayFallback!)."""
        return self._add("bidirectional_attn", [q, k, v], {"scale": scale})

    def causal_linear_attention(self, q: str, k: str, v: str, *, feature_map: str = "elu_plus_1") -> str:
        """Separable causal linear attention `sum_{j<=t} phi(q_t)^T phi(k_j) v_j` (no softmax)."""
        return self._add("linear_attn", [q, k, v], {"feature_map": feature_map})

    def causal_conv1d(self, x: str, w_name: str, w: np.ndarray) -> str:
        """Causal depthwise 1D short convolution along time axis, w shape [kernel_size, D]."""
        w32 = np.asarray(w, dtype=np.float32)
        self.weights[w_name] = w32
        return self._add("causal_conv1d", [x], {"weight": w_name, "kernel_size": int(w32.shape[0])}, shape=(-1, w32.shape[1]))

    def cumsum(self, x: str) -> str:
        """Causal prefix sum along time axis: y[t] = sum_{j<=t} x[j]."""
        return self._add("cumsum", [x])

    def prefix_mean_norm(self, x: str) -> str:
        """Non-prefix-stable global normalization over full sequence (violates prefix stability!)."""
        return self._add("prefix_mean_norm", [x])

    def set_output(self, out_id: str) -> None:
        self.output_id = out_id

    def eval_full_sequence(self, x_seq: np.ndarray) -> np.ndarray:
        """Reference full-sequence training forward pass `Y = F(x_{1:T})`."""
        T = x_seq.shape[0]
        env: dict[str, np.ndarray] = {}
        for op in self.ops:
            if op.kind == "input":
                env[op.op_id] = x_seq.astype(np.float32)
            elif op.kind == "linear":
                env[op.op_id] = env[op.inputs[0]] @ self.weights[op.attrs["weight"]]
            elif op.kind == "rms_norm":
                a = env[op.inputs[0]]
                w = self.weights[op.attrs["weight"]]
                rms = np.sqrt(np.mean(a * a, axis=-1, keepdims=True) + float(op.attrs["eps"]))
                env[op.op_id] = (a / rms) * w
            elif op.kind == "silu":
                a = env[op.inputs[0]]
                env[op.op_id] = a / (1.0 + np.exp(-a))
            elif op.kind == "mul":
                env[op.op_id] = env[op.inputs[0]] * env[op.inputs[1]]
            elif op.kind == "add":
                env[op.op_id] = env[op.inputs[0]] + env[op.inputs[1]]
            elif op.kind in ("causal_attn", "window_attn", "bidirectional_attn"):
                Q, K, V = env[op.inputs[0]], env[op.inputs[1]], env[op.inputs[2]]
                D = Q.shape[-1]
                sc = op.attrs["scale"] if op.attrs.get("scale") is not None else (1.0 / math.sqrt(float(D)))
                scores = (Q @ K.T) * sc
                idx = np.arange(T)
                if op.kind == "causal_attn":
                    mask = np.where(idx[None, :] <= idx[:, None], 0.0, -1e9)
                    scores = scores + mask
                elif op.kind == "window_attn":
                    w = int(op.attrs["window"])
                    ok = (idx[None, :] <= idx[:, None]) & (idx[None, :] > idx[:, None] - w)
                    mask = np.where(ok, 0.0, -1e9)
                    scores = scores + mask
                scores = scores - np.max(scores, axis=-1, keepdims=True)
                probs = np.exp(scores)
                probs = probs / np.sum(probs, axis=-1, keepdims=True)
                env[op.op_id] = probs @ V
            elif op.kind == "linear_attn":
                Q, K, V = env[op.inputs[0]], env[op.inputs[1]], env[op.inputs[2]]
                pQ = _phi_feature(Q, op.attrs.get("feature_map", "elu_plus_1"))
                pK = _phi_feature(K, op.attrs.get("feature_map", "elu_plus_1"))
                idx = np.arange(T)
                cmask = (idx[None, :] <= idx[:, None]).astype(np.float32)
                # Separable causal contraction: o_t = sum_{j<=t} (phi(q_t)^T phi(k_j)) v_j
                w_mat = (pQ @ pK.T) * cmask
                env[op.op_id] = w_mat @ V
            elif op.kind == "causal_conv1d":
                a = env[op.inputs[0]]
                w = self.weights[op.attrs["weight"]]  # [K_len, D]
                klen = w.shape[0]
                out = np.zeros_like(a)
                for t in range(T):
                    acc = np.zeros(a.shape[1], dtype=np.float32)
                    for lag in range(klen):
                        if t - lag >= 0:
                            acc += a[t - lag] * w[lag]
                    out[t] = acc
                env[op.op_id] = out
            elif op.kind == "cumsum":
                env[op.op_id] = np.cumsum(env[op.inputs[0]], axis=0)
            elif op.kind == "prefix_mean_norm":
                a = env[op.inputs[0]]
                env[op.op_id] = a - np.mean(a, axis=0, keepdims=True)
            else:
                raise ValueError(f"Unsupported op kind: {op.kind}")
        return env[self.output_id]


def _phi_feature(x: np.ndarray, kind: str) -> np.ndarray:
    if kind == "elu_plus_1":
        return np.where(x > 0.0, x + 1.0, np.exp(np.clip(x, -20.0, 20.0))).astype(np.float32)
    return x.astype(np.float32)


@dataclass
class COWSnapshot:
    """Reference-counted Copy-on-Write snapshot at exact prefix length `seq_len`."""
    snapshot_id: int
    seq_len: int
    kv_lengths: dict[str, int]           # Logical truncation length per KV history bank
    kv_pages: dict[str, list[np.ndarray]]  # Immutable shared references (zero deep copy!)
    carries: dict[str, np.ndarray]       # Immutable copies of fixed-size carries / windows


class IncrementalStepProgram:
    """Synthesized incremental executor with Producer-Keyed Retention, COW Snapshots,
    and Joint Prefix Recoverability `R(S) = intersect_i R_i(S_i)`."""

    def __init__(
        self,
        source: TrainingGraphBuilder,
        contract: StateContract,
        op_state_binding: dict[str, str],
        state_producers: dict[str, tuple[str, ...]],
        dims: dict[str, int],
    ) -> None:
        self.source = source
        self.contract = contract
        self.op_state_binding = op_state_binding  # consumer op_id -> merged state_id
        self.state_producers = state_producers    # state_id -> (k_id, v_id) or (x_id,)
        self.dims = dims
        self._state_by_id: dict[str, StateEntry] = {s.state_id: s for s in contract.states}
        self._snapshots: dict[int, COWSnapshot] = {}
        self._next_snap_id = 1
        self.reset()

    def reset(self) -> None:
        self.seq_len = 0
        self.kv_banks: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
        self.window_rings: dict[str, list[np.ndarray]] = {}
        self.carries: dict[str, np.ndarray] = {}
        self.evicted_kv_rows = 0
        self.replay_history: list[np.ndarray] = []

        for st in self.contract.states:
            if st.kind in ("kv_full", "kv_window"):
                self.kv_banks[st.state_id] = []
            elif st.kind == "short_conv_window":
                self.window_rings[st.state_id] = []
            elif st.kind == "recurrent_carry":
                self.carries[st.state_id] = np.zeros(tuple(st.shape_per_token), dtype=np.float32)
            elif st.kind == "linear_attn_summary":
                # Fixed-size O(1) summary matrix M_t in R^{Dk x Dv}
                self.carries[st.state_id] = np.zeros(tuple(st.shape_per_token), dtype=np.float32)

    def snapshot(self) -> int:
        """Create an O(1) COW snapshot (shares immutable KV pages; copies only compact carries)."""
        sid = self._next_snap_id
        self._next_snap_id += 1
        kv_lens = {k: len(v) for k, v in self.kv_banks.items()}
        kv_refs = {k: list(v) for k, v in self.kv_banks.items()}  # shallow list of immutable row refs!
        carry_copies = {k: v.copy() for k, v in self.carries.items()}
        for k, ring in self.window_rings.items():
            carry_copies[f"__ring__{k}"] = np.stack(ring, axis=0).copy() if ring else np.zeros((0,), dtype=np.float32)
        self._snapshots[sid] = COWSnapshot(sid, self.seq_len, kv_lens, kv_refs, carry_copies)
        return sid

    def restore_prefix(self, target_len: int) -> tuple[bool, int]:
        """Recover consistent state at `target_len` obeying Joint Recoverability R(S).
        Returns `(recovered_directly, replay_suffix_len)`:
          - If `joint_recoverability == "arbitrary_truncate"` and `target_len <= self.seq_len`:
            truncates all KV banks directly with ZERO recompute (`replay_suffix_len = 0`).
          - If `joint_recoverability == "snapshot_only"`:
            refuses illegal direct truncation; restores latest COW snapshot `r <= target_len`
            and returns `replay_suffix_len = target_len - r`!
        """
        if target_len < 0 or target_len > self.seq_len:
            raise ValueError(f"Invalid target_len={target_len} for current seq_len={self.seq_len}")
        if self.contract.joint_recoverability == "arbitrary_truncate":
            for sid in self.kv_banks:
                self.kv_banks[sid] = self.kv_banks[sid][:target_len]
            self.seq_len = target_len
            return True, 0

        # Hybrid / carry / window model: MUST restore latest saved COW snapshot <= target_len
        best: COWSnapshot | None = None
        for snap in self._snapshots.values():
            if snap.seq_len <= target_len:
                if best is None or snap.seq_len > best.seq_len:
                    best = snap
        if best is None:
            self.reset()
            return False, target_len

        for k, refs in best.kv_pages.items():
            self.kv_banks[k] = list(refs[: best.kv_lengths[k]])
        for k, arr in best.carries.items():
            if k.startswith("__ring__"):
                rk = k[len("__ring__"):]
                self.window_rings[rk] = [arr[i].copy() for i in range(arr.shape[0])] if arr.ndim > 1 else []
            else:
                self.carries[k] = arr.copy()
        self.seq_len = best.seq_len
        return (best.seq_len == target_len), (target_len - best.seq_len)

    def append(self, x_tok: np.ndarray) -> np.ndarray:
        """Advance incremental program by ONE token `x_t` (shape `[D]` or `[1, D]`) in O(1)/O(t)."""
        xt = np.asarray(x_tok, dtype=np.float32).reshape(-1)
        if not self.contract.incremental_safe:
            # Sound conservative Replay fallback when prefix stability could not be proven!
            self.replay_history.append(xt)
            full_in = np.stack(self.replay_history, axis=0)
            self.seq_len = len(self.replay_history)
            return self.source.eval_full_sequence(full_in)[-1]

        cur: dict[str, np.ndarray] = {}
        updated_states: set[str] = set()

        for op in self.source.ops:
            if op.kind == "input":
                cur[op.op_id] = xt
            elif op.kind == "linear":
                cur[op.op_id] = cur[op.inputs[0]] @ self.source.weights[op.attrs["weight"]]
            elif op.kind == "rms_norm":
                a = cur[op.inputs[0]]
                w = self.source.weights[op.attrs["weight"]]
                rms = math.sqrt(float(np.mean(a * a)) + float(op.attrs["eps"]))
                cur[op.op_id] = (a / rms) * w
            elif op.kind == "silu":
                a = cur[op.inputs[0]]
                cur[op.op_id] = a / (1.0 + np.exp(-a))
            elif op.kind == "mul":
                cur[op.op_id] = cur[op.inputs[0]] * cur[op.inputs[1]]
            elif op.kind == "add":
                cur[op.op_id] = cur[op.inputs[0]] + cur[op.inputs[1]]
            elif op.kind in ("causal_attn", "window_attn"):
                sid = self.op_state_binding[op.op_id]
                st_entry = self._state_by_id[sid]
                q_row = cur[op.inputs[0]]
                if sid not in updated_states:
                    k_row = cur[op.inputs[1]].copy()
                    v_row = cur[op.inputs[2]].copy()
                    self.kv_banks[sid].append((k_row, v_row))
                    # Producer-keyed O(w) eviction if merged retention is bounded window!
                    if st_entry.retention == "window" and len(self.kv_banks[sid]) > st_entry.window_size:
                        excess = len(self.kv_banks[sid]) - st_entry.window_size
                        self.kv_banks[sid] = self.kv_banks[sid][excess:]
                        self.evicted_kv_rows += excess
                    updated_states.add(sid)

                bank = self.kv_banks[sid]
                if op.kind == "window_attn":
                    w = int(op.attrs["window"])
                    active = bank[-w:]
                else:
                    active = bank
                K_mat = np.stack([kv[0] for kv in active], axis=0)
                V_mat = np.stack([kv[1] for kv in active], axis=0)
                sc = op.attrs["scale"] if op.attrs.get("scale") is not None else (1.0 / math.sqrt(float(q_row.shape[0])))
                scores = (K_mat @ q_row) * sc
                scores = scores - np.max(scores)
                probs = np.exp(scores)
                probs = probs / np.sum(probs)
                cur[op.op_id] = probs @ V_mat
            elif op.kind == "linear_attn":
                # Synthesized O(1) algebraic factorization: M_t = M_{t-1} + phi(k_t) v_t^T; o_t = M_t^T phi(q_t)
                sid = self.op_state_binding[op.op_id]
                fm = op.attrs.get("feature_map", "elu_plus_1")
                pq = _phi_feature(cur[op.inputs[0]], fm)
                pk = _phi_feature(cur[op.inputs[1]], fm)
                v_row = cur[op.inputs[2]]
                if sid not in updated_states:
                    self.carries[sid] = self.carries[sid] + np.outer(pk, v_row)
                    updated_states.add(sid)
                cur[op.op_id] = pq @ self.carries[sid]
            elif op.kind == "causal_conv1d":
                sid = self.op_state_binding[op.op_id]
                st_entry = self._state_by_id[sid]
                w = self.source.weights[op.attrs["weight"]]  # [klen, D]
                klen = w.shape[0]
                if sid not in updated_states:
                    self.window_rings[sid].append(cur[op.inputs[0]].copy())
                    if len(self.window_rings[sid]) > max(st_entry.window_size, klen):
                        self.window_rings[sid].pop(0)
                    updated_states.add(sid)
                ring = self.window_rings[sid]
                acc = np.zeros_like(cur[op.inputs[0]])
                for lag in range(min(klen, len(ring))):
                    acc += ring[-1 - lag] * w[lag]
                cur[op.op_id] = acc
            elif op.kind == "cumsum":
                sid = self.op_state_binding[op.op_id]
                if sid not in updated_states:
                    self.carries[sid] = self.carries[sid] + cur[op.inputs[0]]
                    updated_states.add(sid)
                cur[op.op_id] = self.carries[sid].copy()
            else:
                raise ValueError(f"Unexpected op in incremental step: {op.kind}")

        self.seq_len += 1
        return cur[self.source.output_id]

    def export_token_local_step_aetherbc(self, out_bc_path: str | Any) -> dict:
        """Export the token-local projection + norm + activation frontier of the synthesized
        step graph to Contract #1 `.aetherbc` (ready for Midend -> x86/RVV/CUDA/NPU!)."""
        dev = DeviceRef.CPU(0)
        H = self.source.hidden_dim
        with Graph(f"{self.source.name}_inc_step", [TensorType(DType.f32, [1, H], device=dev)]) as g:
            val_map: dict[str, Any] = {self.source.input_id: g.inputs[0]}
            outputs = []
            for op in self.source.ops:
                if op.kind == "input":
                    continue
                if op.kind == "linear" and op.inputs[0] in val_map:
                    w = self.source.weights[op.attrs["weight"]]
                    wt = g.add_weight(Weight(op.attrs["weight"], DType.f32, list(w.shape), device=dev))
                    val_map[op.op_id] = ae_ops.matmul(val_map[op.inputs[0]], wt)
                elif op.kind == "rms_norm" and op.inputs[0] in val_map:
                    w = self.source.weights[op.attrs["weight"]]
                    wt = g.add_weight(Weight(op.attrs["weight"], DType.f32, list(w.shape), device=dev))
                    val_map[op.op_id] = ae_ops.rms_norm(val_map[op.inputs[0]], wt, eps=float(op.attrs["eps"]))
                elif op.kind == "silu" and op.inputs[0] in val_map:
                    val_map[op.op_id] = ae_ops.silu(val_map[op.inputs[0]])
                elif op.kind == "mul" and all(i in val_map for i in op.inputs):
                    val_map[op.op_id] = ae_ops.mul(val_map[op.inputs[0]], val_map[op.inputs[1]])
                elif op.kind == "add" and all(i in val_map for i in op.inputs):
                    val_map[op.op_id] = ae_ops.add(val_map[op.inputs[0]], val_map[op.inputs[1]])
                elif op.kind in ("causal_attn", "window_attn", "linear_attn", "causal_conv1d", "cumsum"):
                    # Boundary frontier: expose all available token-local projections feeding stateful ops
                    for inp in op.inputs:
                        if inp in val_map and val_map[inp] not in outputs:
                            outputs.append(val_map[inp])
            if not outputs:
                outputs.append(val_map[self.source.output_id])
            g.output(*outputs)

        CompiledModel(g.build_ir(run_pipeline=True)).export_aetherbc(out_bc_path, opt_pipeline=False)
        return {"bytecode_path": str(out_bc_path), "frontier_outputs": len(outputs)}


def synthesize_incremental(source: TrainingGraphBuilder) -> IncrementalStepProgram:
    """One-pass InferGen-style compositional incrementalizer (`BuildStep` + State Contract).

    Analyses:
      1. Forward conservative prefix-stability propagation.
      2. Backward read demand & algebraic factorization check at cross-token ops.
      3. Producer-keyed retention merging & joint prefix recoverability R(S).
    """
    # Step 1: Forward shape & conservative prefix-stability propagation
    stable: dict[str, bool] = {}
    dims: dict[str, int] = {}
    unstable_reason: str | None = None

    for op in source.ops:
        if op.kind == "input":
            stable[op.op_id] = True
            dims[op.op_id] = source.hidden_dim
        elif op.kind == "linear":
            stable[op.op_id] = stable[op.inputs[0]]
            dims[op.op_id] = int(source.weights[op.attrs["weight"]].shape[1])
        elif op.kind == "rms_norm":
            # Feature-axis norm preserves prefix stability!
            stable[op.op_id] = stable[op.inputs[0]]
            dims[op.op_id] = dims[op.inputs[0]]
        elif op.kind in ("silu", "mul", "add"):
            stable[op.op_id] = all(stable[i] for i in op.inputs)
            dims[op.op_id] = dims[op.inputs[0]]
        elif op.kind in ("causal_attn", "window_attn", "linear_attn"):
            # Causal mask absorbs future keys (-inf -> 0 weight); preserves stability if Q,K,V stable!
            stable[op.op_id] = all(stable[i] for i in op.inputs)
            dims[op.op_id] = dims[op.inputs[2]]
        elif op.kind == "causal_conv1d":
            stable[op.op_id] = stable[op.inputs[0]]
            dims[op.op_id] = dims[op.inputs[0]]
        elif op.kind == "cumsum":
            stable[op.op_id] = stable[op.inputs[0]]
            dims[op.op_id] = dims[op.inputs[0]]
        elif op.kind == "bidirectional_attn":
            stable[op.op_id] = False
            dims[op.op_id] = dims[op.inputs[2]]
            unstable_reason = f"non_causal_op:{op.op_id}(bidirectional_attn)"
        elif op.kind == "prefix_mean_norm":
            stable[op.op_id] = False
            dims[op.op_id] = dims[op.inputs[0]]
            unstable_reason = f"prefix_unstable_op:{op.op_id}(prefix_mean_norm)"
        else:
            stable[op.op_id] = False
            unstable_reason = f"unknown_op:{op.op_id}"

    if unstable_reason is not None or not stable.get(source.output_id, False):
        contract = build_state_contract(
            source.name,
            source.time_axis,
            [],
            incremental_safe=False,
            fallback_reason=unstable_reason or "output_not_prefix_stable",
        )
        return IncrementalStepProgram(source, contract, {}, {}, dims)

    # Step 2: Derive state demands keyed by `(producer_key, coord_system)`
    demands: list[StateDemand] = []
    op_to_pkey: dict[str, tuple[str, str]] = {}
    pkey_producers: dict[tuple[str, str], tuple[str, ...]] = {}

    for op in source.ops:
        if op.kind == "causal_attn":
            k_id, v_id = op.inputs[1], op.inputs[2]
            pkey = f"kv_{k_id}_{v_id}"
            csys = f"time_axis_{source.time_axis}"
            demands.append(StateDemand(
                producer_key=pkey,
                coord_system=csys,
                consumer_op=op.op_id,
                kind="kv_full",
                retention="full",
                window_size=0,
                shape_per_token=(dims[k_id],),
                dtype="f32",
                num_tensors=2,
            ))
            op_to_pkey[op.op_id] = (pkey, csys)
            pkey_producers[(pkey, csys)] = (k_id, v_id)

        elif op.kind == "window_attn":
            k_id, v_id = op.inputs[1], op.inputs[2]
            w = int(op.attrs["window"])
            pkey = f"kv_{k_id}_{v_id}"
            csys = f"time_axis_{source.time_axis}"
            demands.append(StateDemand(
                producer_key=pkey,
                coord_system=csys,
                consumer_op=op.op_id,
                kind="kv_window",
                retention="window",
                window_size=w,
                shape_per_token=(dims[k_id],),
                dtype="f32",
                num_tensors=2,
            ))
            op_to_pkey[op.op_id] = (pkey, csys)
            pkey_producers[(pkey, csys)] = (k_id, v_id)

        elif op.kind == "linear_attn":
            # Algebraic factorization into O(1) fixed-size summary M_t in R^{Dk x Dv}!
            k_id, v_id = op.inputs[1], op.inputs[2]
            pkey = f"lin_summary_{k_id}_{v_id}"
            csys = f"time_axis_{source.time_axis}"
            demands.append(StateDemand(
                producer_key=pkey,
                coord_system=csys,
                consumer_op=op.op_id,
                kind="linear_attn_summary",
                retention="latest_only",
                window_size=0,
                shape_per_token=(dims[k_id], dims[v_id]),
                dtype="f32",
                num_tensors=1,
            ))
            op_to_pkey[op.op_id] = (pkey, csys)
            pkey_producers[(pkey, csys)] = (k_id, v_id)

        elif op.kind == "causal_conv1d":
            x_id = op.inputs[0]
            klen = int(op.attrs["kernel_size"])
            pkey = f"conv_{x_id}"
            csys = f"time_axis_{source.time_axis}"
            demands.append(StateDemand(
                producer_key=pkey,
                coord_system=csys,
                consumer_op=op.op_id,
                kind="short_conv_window",
                retention="window",
                window_size=klen,
                shape_per_token=(dims[x_id],),
                dtype="f32",
                num_tensors=1,
            ))
            op_to_pkey[op.op_id] = (pkey, csys)
            pkey_producers[(pkey, csys)] = (x_id,)

        elif op.kind == "cumsum":
            x_id = op.inputs[0]
            pkey = f"carry_{x_id}"
            csys = f"time_axis_{source.time_axis}"
            demands.append(StateDemand(
                producer_key=pkey,
                coord_system=csys,
                consumer_op=op.op_id,
                kind="recurrent_carry",
                retention="latest_only",
                window_size=0,
                shape_per_token=(dims[x_id],),
                dtype="f32",
                num_tensors=1,
            ))
            op_to_pkey[op.op_id] = (pkey, csys)
            pkey_producers[(pkey, csys)] = (x_id,)

    contract = build_state_contract(source.name, source.time_axis, demands, incremental_safe=True)
    key_to_sid = {(st.producer_key, st.coord_system): st.state_id for st in contract.states}
    op_state_binding = {oid: key_to_sid[k] for oid, k in op_to_pkey.items()}
    state_producers = {key_to_sid[k]: prods for k, prods in pkey_producers.items() if k in key_to_sid}

    return IncrementalStepProgram(source, contract, op_state_binding, state_producers, dims)
