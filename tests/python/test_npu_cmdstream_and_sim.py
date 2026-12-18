"""End-to-end tests for hardware-agnostic NPU Command Stream codegen, cycle-accurate
multi-engine simulation, Ping-Pong double buffering, Chrome Tracing export, and 3-chip DSE."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
NPU_DIR = REPO_ROOT / "backends" / "npu_sim"
NPU_BENCH_DIR = REPO_ROOT / "benchmarks" / "npu_sim"
TARGETS_DIR = REPO_ROOT / "targets"


def _has_mlir_tools() -> bool:
    if not (Path("/usr/lib/llvm-19/bin/mlir-opt").is_file() or shutil.which("mlir-opt")):
        return False
    aether_opt = REPO_ROOT / "build" / "compiler" / "tools" / "aether-opt" / "aether-opt"
    return aether_opt.is_file() or shutil.which("aether-opt") is not None


@pytest.mark.skipif(not _has_mlir_tools(), reason="aether-opt or mlir-opt unavailable")
def test_npu_cmdstream_pingpong_speedup_and_chrome_trace_schema(tmp_path: Path):
    """Verify --aether-emit-npu-cmdstream + npu_sim.py Ping-Pong speedup & Chrome Tracing JSON."""
    from aether.dtype import DType, DeviceRef
    from aether.graph import Graph, TensorType, Weight, ops
    from aether.nn import CompiledModel

    if str(NPU_DIR) not in sys.path:
        sys.path.insert(0, str(NPU_DIR))
    from npu_sim import compile_aetherbc_to_npu_cmdstream, format_ascii_timeline, simulate_npu_cmdstream

    dev = DeviceRef.CPU(0)
    with Graph("npu_swiglu_test", [TensorType(DType.f32, [64, 256], device=dev)]) as g:
        x = g.inputs[0]
        w_gate = g.add_weight(Weight("w.gate", DType.f32, [256, 512], device=dev))
        w_up = g.add_weight(Weight("w.up", DType.f32, [256, 512], device=dev))
        w_down = g.add_weight(Weight("w.down", DType.f32, [512, 256], device=dev))
        gate = ops.silu(ops.matmul(x, w_gate))
        up = ops.matmul(x, w_up)
        g.output(ops.add(x, ops.matmul(ops.mul(gate, up), w_down)))

    bc_path = tmp_path / "swiglu.aetherbc"
    CompiledModel(g.build_ir(run_pipeline=True)).export_aetherbc(bc_path, opt_pipeline=True)

    mid_json = TARGETS_DIR / "npu" / "custom_npu_256k.json"
    cs_serial = compile_aetherbc_to_npu_cmdstream(bc_path, tmp_path / "serial", target_json=mid_json, enable_pingpong=False)
    cs_pp = compile_aetherbc_to_npu_cmdstream(bc_path, tmp_path / "pingpong", target_json=mid_json, enable_pingpong=True)

    assert cs_pp["schema_version"] == "aether.npu.cmdstream.v1"
    assert cs_pp["pingpong_enabled"] is True
    assert cs_serial["pingpong_enabled"] is False
    assert cs_pp["summary"]["cube_gemm_cmds"] > 0
    assert cs_pp["summary"]["dma_load_cmds"] == cs_pp["summary"]["cube_gemm_cmds"]
    assert cs_pp["summary"]["vpu_cmds"] > 0

    trace_path = tmp_path / "swiglu_pingpong_trace.json"
    sim_serial = simulate_npu_cmdstream(cs_serial)
    sim_pp = simulate_npu_cmdstream(cs_pp, trace_json_path=trace_path)

    assert sim_serial["dma_hidden_pct"] == 0.0
    assert sim_pp["dma_hidden_pct"] > 30.0
    assert sim_pp["total_cycles"] < sim_serial["total_cycles"]
    assert (sim_serial["total_cycles"] / sim_pp["total_cycles"]) >= 1.25

    # Validate Chrome Tracing / Perfetto JSON format
    trace_data = json.loads(trace_path.read_text(encoding="utf-8"))
    assert trace_data["displayTimeUnit"] == "ns"
    events = trace_data["traceEvents"]
    meta_names = {e["args"]["name"] for e in events if e.get("ph") == "M" and e.get("name") == "thread_name"}
    assert any("DMA_ENGINE" in n for n in meta_names)
    assert any("CUBE_ENGINE" in n for n in meta_names)
    assert any("VPU_ENGINE" in n for n in meta_names)
    x_events = [e for e in events if e.get("ph") == "X"]
    assert len(x_events) == len(cs_pp["commands"])
    assert all(e["ts"] >= 0 and e["dur"] > 0 for e in x_events)

    gantt = format_ascii_timeline(sim_pp)
    assert "DMA " in gantt and "CUBE" in gantt and "VPU " in gantt


@pytest.mark.skipif(not _has_mlir_tools(), reason="aether-opt or mlir-opt unavailable")
def test_npu_3chip_dse_scaling_and_bottleneck_shift(tmp_path: Path):
    """Run full 4-model x 3-chip DSE (Edge-128K vs Mid-256K vs DC-2MB) on frozen .aetherbc."""
    if str(NPU_DIR) not in sys.path:
        sys.path.insert(0, str(NPU_DIR))
    if str(NPU_BENCH_DIR) not in sys.path:
        sys.path.insert(0, str(NPU_BENCH_DIR))
    from benchmark_npu_dse import run_npu_dse_suite

    res = run_npu_dse_suite(trace_dir=tmp_path / "traces")
    pp = res["pingpong_ablation"]
    assert pp["speedup"] >= 1.35
    assert pp["serial_dma_hidden_pct"] == 0.0
    assert pp["pingpong_dma_hidden_pct"] > 50.0
    assert Path(pp["trace_pingpong"]).is_file()

    for mlabel, per_chip in res["dse"].items():
        e_cyc = per_chip["Edge-128K"]["total_cycles"]
        m_cyc = per_chip["Mid-256K"]["total_cycles"]
        d_cyc = per_chip["DC-2MB"]["total_cycles"]
        assert e_cyc > m_cyc > d_cyc, f"Expected monotonic speedup across chips for {mlabel}"
        assert per_chip["Edge-128K"]["bottleneck"] == "dma_bound"
        assert per_chip["DC-2MB"]["bottleneck"] == "cube_bound"

    # ViT-Tiny and Whisper-Tiny fit 100% in DC-2MB SRAM with zero DDR workspace spill
    assert res["dse"]["ViT-Tiny (seq=197)"]["DC-2MB"]["ddr_kb"] == 0.0
    assert res["dse"]["Whisper-Tiny (seq=64)"]["DC-2MB"]["ddr_kb"] == 0.0


@pytest.mark.skipif(not _has_mlir_tools(), reason="aether-opt or mlir-opt unavailable")
def test_npu_cluster_noc_collectives_and_8core_scaling(tmp_path: Path):
    """Verify explicit AllReduce/AllToAll -> NOC engine, 05_NOC_COLLECTIVE Chrome Trace, and 1C->8C scaling."""
    if str(NPU_DIR) not in sys.path:
        sys.path.insert(0, str(NPU_DIR))
    if str(NPU_BENCH_DIR) not in sys.path:
        sys.path.insert(0, str(NPU_BENCH_DIR))
    from benchmark_npu_cluster_noc import run_npu_cluster_noc_suite

    res = run_npu_cluster_noc_suite(trace_dir=tmp_path / "cluster_traces")
    coll = res["explicit_collectives"]
    assert coll["tp2"]["noc_busy_cycles"] > 0
    assert coll["ep4"]["noc_busy_cycles"] > 0

    trace = json.loads(Path(coll["tp_trace"]).read_text(encoding="utf-8"))
    meta_names = {e["args"]["name"] for e in trace["traceEvents"] if e.get("ph") == "M" and e.get("name") == "thread_name"}
    assert any("NOC_COLLECTIVE" in n for n in meta_names)
    assert any(e.get("cat") == "NOC" for e in trace["traceEvents"])

    sc = res["cluster_scaling"]
    assert sc["DC-2MB"]["8c_ring"]["speedup"] >= 3.0
    assert sc["Mid-256K"]["8c_ring"]["speedup"] >= 2.0
    # Latency vs Bandwidth crossover: Tree beats Ring on 512 GB/s DC NoC, Ring beats Tree on 128 GB/s Mid NoC!
    assert sc["DC-2MB"]["8c_tree"]["noc_busy_cycles"] < sc["DC-2MB"]["8c_ring"]["noc_busy_cycles"]
    assert sc["Mid-256K"]["8c_ring"]["noc_busy_cycles"] < sc["Mid-256K"]["8c_tree"]["noc_busy_cycles"]
