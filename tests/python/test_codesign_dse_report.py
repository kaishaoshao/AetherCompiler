"""Automated Verification of Hardware-Software Co-Design DSE Auto-Sweep & Architect Report Generator."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src" / "frontend" / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src" / "frontend" / "python"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

HAS_AETHER_OPT = (REPO_ROOT / "build" / "bin" / "aether-opt").exists()


@pytest.mark.skipif(not HAS_AETHER_OPT, reason="Requires built aether-opt")
def test_codesign_dse_quick_sweep_and_monotonicity(tmp_path: Path):
    from benchmarks.npu.codesign_dse_report import DSE_SCHEMA_VERSION, run_codesign_dse

    out_dir = tmp_path / "dse_report"
    res = run_codesign_dse(out_dir, quick=True)

    # 1. Deliverables exist & schema valid
    md_path = Path(res["report_md_path"])
    json_path = Path(res["results_json_path"])
    assert md_path.is_file()
    assert json_path.is_file()
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["schema"] == DSE_SCHEMA_VERSION

    md_text = md_path.read_text(encoding="utf-8")
    assert "## 1. Executive Tape-Out Recommendation" in md_text
    assert "## 2. Compiler-Hardware Co-Design Win: Midend FlashAttention" in md_text
    assert "## 3. Axis A — On-Chip SRAM Capacity Sweep" in md_text
    assert "## 4. Axis B — External DDR Bandwidth Sweep" in md_text
    assert "## 6. Axis D — Multi-Core Cluster & NoC Topology Scaling" in md_text

    # 2. FlashAttention reduces static workspace by >= 80% vs Naive O(S^2) at S=512
    fa = payload["flash_attention_impact"]
    assert fa["workspace_reduction_pct"] >= 80.0
    assert fa["flash_total_ws_kb"] < fa["naive_total_ws_kb"]

    # 3. Physical monotonicity: larger SRAM never increases DDR spill; higher DDR BW never increases latency
    for wl_id in {r["workload"] for r in payload["sweeps"]["sram"]}:
        rows = sorted([r for r in payload["sweeps"]["sram"] if r["workload"] == wl_id], key=lambda x: x["sram_kb"])
        for a, b in zip(rows, rows[1:]):
            assert b["ddr_spill_kb"] <= a["ddr_spill_kb"] + 1e-6

    for wl_id in {r["workload"] for r in payload["sweeps"]["ddr_bw"]}:
        rows = sorted([r for r in payload["sweeps"]["ddr_bw"] if r["workload"] == wl_id], key=lambda x: x["ddr_bw_gbs"])
        for a, b in zip(rows, rows[1:]):
            assert b["latency_ms"] <= a["latency_ms"] + 1e-6

    # 4. Perfetto Chrome Tracing JSON files exist and contain valid traceEvents
    assert len(payload["sweetspot_traces"]) >= 4
    for tr in payload["sweetspot_traces"]:
        tp = out_dir / tr["trace_file"]
        assert tp.is_file()
        tdata = json.loads(tp.read_text(encoding="utf-8"))
        assert "traceEvents" in tdata and len(tdata["traceEvents"]) > 0
