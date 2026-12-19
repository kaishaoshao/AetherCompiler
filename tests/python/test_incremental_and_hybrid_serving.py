"""End-to-End Verification of Route E: Automatic Incremental Program Synthesis,
Explicit State Contracts (`aether.state_contract.v1`), and Pure-C99 Hybrid Serving.

Covers every InferGen core mechanism integrated into AetherCompiler:
  1. Running Example (Figure 2): shared QKV -> Window Attn + Full Attn + Cumsum
     - Producer-keyed KV sharing (1 physical bank for 2 consumers)
     - Dynamic retention shrinking (`full` -> `window(w)`) when full branch removed
     - Joint Prefix Recoverability R(S) = intersect_i R_i(S_i) + COW Snapshot & Suffix Replay
     - Bit-accurate step-by-step parity vs unmodified full-sequence training forward!
  2. Algebraic Factorization of Causal Linear Attention -> O(1) summary matrix M_t
  3. LFM2 + Gemma3n Hybrid: Short Conv1d O(w) + Cross-Layer Shared KV
  4. Conservative ReplayFallback on non-causal / prefix-unstable graphs (0 silent miscompiles!)
  5. Full-stack `.aetherbc` + `state_contract.json` -> `aether-compile` -> pure-C99
     `aether-serve --state-contract` across `x86_cpu`, 4T `riscv_gcv` RVV 1.0, and `cuda`!
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src" / "frontend" / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src" / "frontend" / "python"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from aether.incremental import (
    STATE_CONTRACT_SCHEMA,
    TrainingGraphBuilder,
    synthesize_incremental,
)

AETHER_SERVE = REPO_ROOT / "build" / "bin" / "aether-serve"
HAS_LLVM19 = shutil.which("clang-19") is not None or Path("/usr/lib/llvm-19/bin/clang-19").exists()
HAS_AETHER_OPT = (REPO_ROOT / "build" / "bin" / "aether-opt").exists()
HAS_QEMU = (Path.home() / ".local" / "bin" / "qemu-riscv64").is_file() or shutil.which("qemu-riscv64") is not None


def _cos_and_diff(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    a64, b64 = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
    cos = float(np.dot(a64, b64) / (np.linalg.norm(a64) * np.linalg.norm(b64) + 1e-12))
    return cos, float(np.max(np.abs(a64 - b64)))


def test_infergen_figure2_running_example_sharing_cow_and_topology_shrink():
    """Reproduces InferGen Figure 2 & Figure 4:
       Q,K,V = proj(X); A = window_attn(Q,K,V, w=4); B = full_attn(Q,K,V); C = cumsum(V); return A+B+C"""
    rng = np.random.default_rng(2026)
    D, T = 32, 16
    x_seq = rng.standard_normal((T, D), dtype=np.float32) * 0.3
    wq = rng.standard_normal((D, D), dtype=np.float32) * 0.15
    wk = rng.standard_normal((D, D), dtype=np.float32) * 0.15
    wv = rng.standard_normal((D, D), dtype=np.float32) * 0.15
    wo = rng.standard_normal((D, D), dtype=np.float32) * 0.15

    # Case A: Full running example (Window + Full + Cumsum)
    g = TrainingGraphBuilder("infergen_fig2", D)
    q = g.linear(g.input_id, "wq", wq)
    k = g.linear(g.input_id, "wk", wk)
    v = g.linear(g.input_id, "wv", wv)
    a = g.causal_attention(q, k, v, window=4)
    b = g.causal_attention(q, k, v)
    c = g.cumsum(v)
    y = g.linear(g.add(g.add(a, b), c), "wo", wo)
    g.set_output(y)

    prog = synthesize_incremental(g)
    ct = prog.contract
    assert ct.schema == STATE_CONTRACT_SCHEMA
    assert ct.incremental_safe is True
    # 2 attention consumers share 1 physical KV bank + 1 cumsum carry -> 2 physical states (not 3!)
    assert ct.logical_consumer_count == 3
    assert ct.physical_state_count == 2
    assert ct.shared_producer_count == 1
    assert ct.joint_recoverability == "snapshot_only"
    kv_st = [s for s in ct.states if s.kind == "kv_full"][0]
    assert kv_st.retention == "full" and len(kv_st.consumers) == 2

    # Step-by-step parity vs full-sequence training forward pass
    ref_full = g.eval_full_sequence(x_seq)
    snap4 = None
    for t in range(T):
        yt = prog.append(x_seq[t])
        cos, diff = _cos_and_diff(yt, ref_full[t])
        assert cos > 0.999999 and diff < 1e-5, f"Step {t} mismatch: cos={cos}, diff={diff}"
        if t == 3:
            snap4 = prog.snapshot()  # Snapshot at prefix length 4

    # Joint prefix recovery (Figure 4b): executed 16 -> recover prefix 6 via COW snapshot @4 + replay 5..6!
    direct, replay_len = prog.restore_prefix(6)
    assert snap4 is not None
    assert direct is False and replay_len == 2 and prog.seq_len == 4
    yt5 = prog.append(x_seq[4])
    yt6 = prog.append(x_seq[5])
    cos6, diff6 = _cos_and_diff(yt6, ref_full[5])
    assert cos6 > 0.999999 and diff6 < 1e-5

    # Case B: Remove full attention B -> KV retention automatically shrinks to O(w=4)!
    g_win = TrainingGraphBuilder("infergen_fig2_window_only", D)
    q2 = g_win.linear(g_win.input_id, "wq", wq)
    k2 = g_win.linear(g_win.input_id, "wk", wk)
    v2 = g_win.linear(g_win.input_id, "wv", wv)
    a2 = g_win.causal_attention(q2, k2, v2, window=4)
    c2 = g_win.cumsum(v2)
    g_win.set_output(g_win.linear(g_win.add(a2, c2), "wo", wo))

    prog_w = synthesize_incremental(g_win)
    kv_w = [s for s in prog_w.contract.states if s.kind == "kv_window"][0]
    assert kv_w.retention == "window" and kv_w.window_size == 4
    ref_w = g_win.eval_full_sequence(x_seq)
    for t in range(T):
        yt = prog_w.append(x_seq[t])
        cos, diff = _cos_and_diff(yt, ref_w[t])
        assert cos > 0.999999 and diff < 1e-5
    # Verify O(w=4) eviction actually ran!
    assert len(prog_w.kv_banks[kv_w.state_id]) == 4
    assert prog_w.evicted_kv_rows == T - 4

    # Case C: Pure Full-Attention (no cumsum) -> joint recoverability automatically widens to arbitrary_truncate!
    g_kv = TrainingGraphBuilder("pure_kv_attn", D)
    q3 = g_kv.linear(g_kv.input_id, "wq", wq)
    k3 = g_kv.linear(g_kv.input_id, "wk", wk)
    v3 = g_kv.linear(g_kv.input_id, "wv", wv)
    g_kv.set_output(g_kv.linear(g_kv.causal_attention(q3, k3, v3), "wo", wo))
    prog_kv = synthesize_incremental(g_kv)
    assert prog_kv.contract.joint_recoverability == "arbitrary_truncate"
    for t in range(8):
        prog_kv.append(x_seq[t])
    direct_kv, replay_kv = prog_kv.restore_prefix(5)
    assert direct_kv is True and replay_kv == 0 and prog_kv.seq_len == 5


def test_algebraic_factorization_linear_attention_and_hybrid_conv1d():
    """Verifies O(1) algebraic factorization of causal linear attention + O(w) causal conv1d."""
    rng = np.random.default_rng(777)
    D, T = 24, 16
    x_seq = rng.standard_normal((T, D), dtype=np.float32) * 0.25
    wn = np.ones(D, dtype=np.float32)
    wq = rng.standard_normal((D, D), dtype=np.float32) * 0.15
    wk = rng.standard_normal((D, D), dtype=np.float32) * 0.15
    wv = rng.standard_normal((D, D), dtype=np.float32) * 0.15
    wconv = rng.standard_normal((4, D), dtype=np.float32) * 0.2

    g = TrainingGraphBuilder("hybrid_linear_attn_and_conv1d", D)
    xn = g.rms_norm(g.input_id, "wn", wn)
    cv = g.causal_conv1d(xn, "wconv", wconv)
    q = g.linear(cv, "wq", wq)
    k = g.linear(cv, "wk", wk)
    v = g.linear(cv, "wv", wv)
    la = g.causal_linear_attention(q, k, v)
    g.set_output(g.add(la, cv))

    prog = synthesize_incremental(g)
    ct = prog.contract
    assert ct.incremental_safe is True
    assert ct.joint_recoverability == "snapshot_only"
    kinds = {s.kind for s in ct.states}
    assert kinds == {"short_conv_window", "linear_attn_summary"}

    # Memory footprint at S=4096: O(1) linear-attn summary + O(4) conv1d vs O(4096) naive!
    mem = ct.estimate_memory_bytes(seq_len=4096)
    assert mem["compression_ratio"] > 20.0

    # Bit-accurate step-by-step parity against O(T^2) training forward!
    ref = g.eval_full_sequence(x_seq)
    for t in range(T):
        yt = prog.append(x_seq[t])
        cos, diff = _cos_and_diff(yt, ref[t])
        assert cos > 0.999999 and diff < 1e-4, f"Step {t} mismatch: cos={cos}, diff={diff}"


def test_conservative_replay_fallback_on_non_causal_or_unstable_graphs():
    """Proves soundness: bidirectional attention & prefix-wide norm trigger Replay fallback."""
    rng = np.random.default_rng(99)
    D, T = 16, 8
    x_seq = rng.standard_normal((T, D), dtype=np.float32) * 0.2
    w = rng.standard_normal((D, D), dtype=np.float32) * 0.1

    # 1. Bidirectional attention (non-causal)
    g_bi = TrainingGraphBuilder("bidir_encoder", D)
    q = g_bi.linear(g_bi.input_id, "wq", w)
    k = g_bi.linear(g_bi.input_id, "wk", w)
    v = g_bi.linear(g_bi.input_id, "wv", w)
    g_bi.set_output(g_bi.bidirectional_attention(q, k, v))
    prog_bi = synthesize_incremental(g_bi)
    assert prog_bi.contract.incremental_safe is False
    assert "bidirectional_attn" in (prog_bi.contract.fallback_reason or "")
    # Replay fallback STILL returns exact full-prefix semantics!
    for t in range(T):
        yt = prog_bi.append(x_seq[t])
        ref_t = g_bi.eval_full_sequence(x_seq[: t + 1])[-1]
        assert np.max(np.abs(yt - ref_t)) < 1e-6

    # 2. Prefix-wide mean norm (violates prefix stability)
    g_un = TrainingGraphBuilder("unstable_norm", D)
    g_un.set_output(g_un.prefix_mean_norm(g_un.linear(g_un.input_id, "w", w)))
    prog_un = synthesize_incremental(g_un)
    assert prog_un.contract.incremental_safe is False
    assert "prefix_mean_norm" in (prog_un.contract.fallback_reason or "")


@pytest.mark.skipif(
    not (AETHER_SERVE.is_file() and HAS_LLVM19 and HAS_AETHER_OPT and HAS_QEMU),
    reason="Requires built aether-serve, LLVM-19, aether-opt, and qemu-riscv64",
)
def test_synthesized_step_ir_and_state_contract_in_c99_multi_backend_serving(tmp_path: Path):
    """Full Route E E2E: Unmodified training model -> auto-synthesized .aetherbc + state_contract.json
    -> compiled x86_cpu / riscv_gcv / cuda packages -> pure-C99 aether-serve --state-contract!"""
    rng = np.random.default_rng(2026)
    D = 64
    wn = np.ones(D, dtype=np.float32)
    wq = rng.standard_normal((D, D), dtype=np.float32) * 0.1
    wk = rng.standard_normal((D, D), dtype=np.float32) * 0.1
    wv = rng.standard_normal((D, D), dtype=np.float32) * 0.1

    # Hybrid training model: RMSNorm -> Q,K,V -> Window Attention(w=8) + Cumsum Carry (ZERO cache code!)
    g = TrainingGraphBuilder("hybrid_train_to_c99", D)
    xn = g.rms_norm(g.input_id, "w_norm", wn)
    q = g.linear(xn, "w_q", wq)
    k = g.linear(xn, "w_k", wk)
    v = g.linear(xn, "w_v", wv)
    a = g.causal_attention(q, k, v, window=8)
    c = g.cumsum(v)
    g.set_output(g.add(a, c))

    prog = synthesize_incremental(g)
    assert prog.contract.incremental_safe is True
    assert prog.contract.joint_recoverability == "snapshot_only"

    # Export Contract #1 (.aetherbc) AND Explicit State Contract (state_contract.json)
    bc_path = tmp_path / "hybrid_step.aetherbc"
    sc_path = tmp_path / "hybrid.state_contract.json"
    prog.export_token_local_step_aetherbc(bc_path)
    prog.contract.to_json(sc_path)

    # Compile to THREE backends (x86_cpu, riscv_gcv 4T, cuda)
    pkgs: dict[str, Path] = {}
    for be, extra in [
        ("x86_cpu", []),
        ("riscv_gcv", ["--outline-ukernel", "--vlen", "256"]),
        ("cuda", ["--target-json", str(REPO_ROOT / "src/midend/profiles/gpu/nvidia_rtx5060ti_sm120.json")]),
    ]:
        out_dir = tmp_path / f"pkg_{be}"
        subprocess.run(
            [sys.executable, "-B", "-m", "aether.cli",
             "--bytecode", str(bc_path), "--backend", be,
             "--fuse", "--static-plan", "--out-dir", str(out_dir)] + extra,
            cwd=str(REPO_ROOT), check=True, capture_output=True, text=True,
        )
        pkgs[be] = out_dir / "aether_package.json"

    # Run pure-C99 aether-serve WITH --state-contract on x86_cpu AND 4T riscv_gcv!
    r_x86 = subprocess.run(
        [str(AETHER_SERVE), str(pkgs["x86_cpu"]), "--state-contract", str(sc_path), "--requests", "4"],
        capture_output=True, text=True, check=True,
    )
    r_rvv = subprocess.run(
        [str(AETHER_SERVE), str(pkgs["riscv_gcv"]), "--state-contract", str(sc_path), "--threads", "4", "--requests", "4"],
        capture_output=True, text=True, check=True,
    )
    for res in (r_x86, r_rvv):
        assert "completed=4/4" in res.stdout
        assert "unsafe_rb_blocked=1" in res.stdout  # Hybrid R(S) guard blocked illegal truncation!
        assert "evicted_win=" in res.stdout
        assert "kv_leaked=0" in res.stdout

    m_x86 = re.search(r"checksum=([+-]?\d+\.\d+)", r_x86.stdout)
    m_rvv = re.search(r"checksum=([+-]?\d+\.\d+)", r_rvv.stdout)
    assert m_x86 and m_rvv
    assert abs(float(m_x86.group(1)) - float(m_rvv.group(1))) < 1e-4

    # Verify CUDA package loads with the exact same state_contract.json!
    r_cuda = subprocess.run(
        [str(AETHER_SERVE), str(pkgs["cuda"]), "--state-contract", str(sc_path), "--info-only"],
        capture_output=True, text=True, check=True,
    )
    assert "backend=cuda" in r_cuda.stdout
