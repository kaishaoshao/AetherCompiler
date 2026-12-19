#!/usr/bin/env python3
"""Route 2 Flagship: Multi-Core NPU Cluster (1C/2C/4C/8C) + On-Chip NoC Collective
Simulation (`NOC_ALLREDUCE` / `NOC_ALLGATHER` / `NOC_ALLTOALL`, Ring vs Tree) &
Chrome Tracing (`05_NOC_COLLECTIVE`) Co-Design Suite!

Verifies BOTH:
  1. Explicit Ch10 Multi-Lane Collective `.aetherbc` graphs (`aether.collective.all_reduce`
     for 2-Core TP SwiGLU + `aether.collective.all_to_all` for 4-Core EP MoE) lowering
     directly into `NOC_ALLREDUCE` / `NOC_ALLTOALL` commands and Chrome Tracing JSON.
  2. Multi-Core Cluster Scaling DSE (1-Core vs 2-Core vs 4-Core vs 8-Core, Ring vs Tree NoC)
     on frozen `Qwen3-0.6B` Layer-0 `.aetherbc` across `Mid-256K` (128 GB/s NoC) & `DC-2MB` (512 GB/s NoC).
"""
from __future__ import annotations

from pathlib import Path
import sys
from pathlib import Path as _AetherBootPath
_AETHER_REPO = _AetherBootPath(__file__).resolve().parents[2]
for _p in (_AETHER_REPO, _AETHER_REPO / 'python', _AETHER_REPO / 'backends/npu_sim', _AETHER_REPO / 'examples' / 'riscv', _AETHER_REPO / 'benchmarks' / 'npu_sim', _AETHER_REPO / 'benchmarks' / 'riscv'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import tempfile

RV_DIR = Path(__file__).resolve().parent
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(RV_DIR) not in sys.path:
    sys.path.insert(0, str(RV_DIR))
if str(REPO_ROOT / "src" / "frontend" / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src" / "frontend" / "python"))

from aether.dtype import DType, DeviceRef
from aether.graph import Graph, TensorType, Weight, ops
from aether.nn import CompiledModel
from benchmark_npu_dse import _build_qwen_layer0_bc
from npu_sim import (
    compile_aetherbc_to_npu_cmdstream,
    format_ascii_timeline,
    simulate_npu_cmdstream,
)


def bench_explicit_collective_tp_and_ep(trace_dir: Path) -> dict:
    """Compile real multi-card TP (`all_reduce`) and EP (`all_to_all`) `.aetherbc` -> NPU NoC Sim!"""
    with tempfile.TemporaryDirectory(prefix="aether_noc_coll_") as td:
        wd = Path(td)
        dc_json = REPO_ROOT / "src" / "midend" / "profiles" / "npu" / "datacenter_npu_2m.json"

        # 1) 2-NPU Tensor-Parallel SwiGLU with explicit ops.all_reduce
        d0, d1 = DeviceRef.NPU(0), DeviceRef.NPU(1)
        seq, h, inter_half = 64, 1024, 1536
        with Graph(
            "tp2_swiglu_allreduce",
            [TensorType(DType.f32, [seq, h], device=d0), TensorType(DType.f32, [seq, h], device=d1)],
        ) as g_tp:
            x0, x1 = g_tp.inputs
            g0 = ops.silu(ops.matmul(x0, g_tp.add_weight(Weight("tp0.gate", DType.f32, [h, inter_half], device=d0))))
            u0 = ops.matmul(x0, g_tp.add_weight(Weight("tp0.up", DType.f32, [h, inter_half], device=d0)))
            y0 = ops.matmul(ops.mul(g0, u0), g_tp.add_weight(Weight("tp0.down", DType.f32, [inter_half, h], device=d0)))

            g1 = ops.silu(ops.matmul(x1, g_tp.add_weight(Weight("tp1.gate", DType.f32, [h, inter_half], device=d1))))
            u1 = ops.matmul(x1, g_tp.add_weight(Weight("tp1.up", DType.f32, [h, inter_half], device=d1)))
            y1 = ops.matmul(ops.mul(g1, u1), g_tp.add_weight(Weight("tp1.down", DType.f32, [inter_half, h], device=d1)))

            r0, r1 = ops.all_reduce([y0, y1], reduce_op="sum")
            g_tp.output(ops.add(x0, r0), ops.add(x1, r1))

        tp_bc = wd / "tp2_swiglu.aetherbc"
        CompiledModel(g_tp.build_ir(run_pipeline=True)).export_aetherbc(tp_bc, opt_pipeline=True)
        cs_tp = compile_aetherbc_to_npu_cmdstream(
            tp_bc, wd / "tp2_out", target_json=dc_json, enable_pingpong=True, noc_bw_gbs=512.0, noc_topology="ring"
        )
        tp_trace = trace_dir / "tp2_swiglu_noc_trace.json"
        sim_tp = simulate_npu_cmdstream(cs_tp, trace_json_path=tp_trace)

        # 2) 4-NPU Expert-Parallel MoE dispatch/combine with explicit ops.all_to_all
        devs = [DeviceRef.NPU(i) for i in range(4)]
        with Graph("ep4_moe_alltoall", [TensorType(DType.f32, [seq, h], device=d) for d in devs]) as g_ep:
            xs = list(g_ep.inputs)
            disp = ops.all_to_all(xs, split_axis=0, concat_axis=0)
            outs = []
            for idx, (xi, di) in enumerate(zip(disp, devs)):
                w1 = g_ep.add_weight(Weight(f"ep{idx}.w1", DType.f32, [h, 512], device=di))
                w2 = g_ep.add_weight(Weight(f"ep{idx}.w2", DType.f32, [512, h], device=di))
                outs.append(ops.matmul(ops.silu(ops.matmul(xi, w1)), w2))
            comb = ops.all_to_all(outs, split_axis=0, concat_axis=0)
            g_ep.output(*comb)

        ep_bc = wd / "ep4_moe.aetherbc"
        CompiledModel(g_ep.build_ir(run_pipeline=True)).export_aetherbc(ep_bc, opt_pipeline=True)
        cs_ep = compile_aetherbc_to_npu_cmdstream(
            ep_bc, wd / "ep4_out", target_json=dc_json, enable_pingpong=True, noc_bw_gbs=512.0, noc_topology="ring"
        )
        ep_trace = trace_dir / "ep4_moe_noc_trace.json"
        sim_ep = simulate_npu_cmdstream(cs_ep, trace_json_path=ep_trace)

    print("=== 1. Explicit Multi-Card Collective IR -> NPU NoC Command Stream (DC-2MB @ 512 GB/s NoC) ===")
    print(
        f"  [2-NPU TP SwiGLU w/ aether.collective.all_reduce]\n"
        f"    NoC Cmds={cs_tp['summary']['noc_cmds']} (NOC_ALLREDUCE), Total={sim_tp['total_cycles']:,} cyc "
        f"({sim_tp['latency_ms']:.3f} ms) | NOC={sim_tp['noc_busy_cycles']:,} cyc ({sim_tp['noc_util_pct']:.2f}%) | Trace={tp_trace}"
    )
    print(format_ascii_timeline(sim_tp))
    print(
        f"  [4-NPU EP MoE w/ 2x aether.collective.all_to_all]\n"
        f"    NoC Cmds={cs_ep['summary']['noc_cmds']} (2x NOC_ALLTOALL), Total={sim_ep['total_cycles']:,} cyc "
        f"({sim_ep['latency_ms']:.3f} ms) | NOC={sim_ep['noc_busy_cycles']:,} cyc ({sim_ep['noc_util_pct']:.2f}%) | Trace={ep_trace}"
    )
    assert cs_tp["summary"]["noc_cmds"] == 1 and sim_tp["noc_busy_cycles"] > 0
    assert cs_ep["summary"]["noc_cmds"] == 2 and sim_ep["noc_busy_cycles"] > 0
    return {"tp2": sim_tp, "ep4": sim_ep, "tp_trace": str(tp_trace), "ep_trace": str(ep_trace)}


def bench_cluster_scaling_dse(trace_dir: Path) -> dict:
    """Sweep 1C / 2C / 4C / 8C NPU Cluster + Ring vs Tree NoC on frozen Qwen3-0.6B Layer-0."""
    scaling = {}
    with tempfile.TemporaryDirectory(prefix="aether_cluster_dse_") as td:
        wd = Path(td)
        q3_bc = _build_qwen_layer0_bc(
            wd / "qwen3_l0_s64.aetherbc", name="qwen3_cluster_l0", seq_len=64, h=1024, inter=3072, n_q=16, n_kv=8, hd=128
        )
        print("\n=== 2. Multi-Core NPU Cluster Scaling DSE (Qwen3-0.6B Layer-0 seq=64, 1C -> 2C -> 4C -> 8C) ===")
        print(f"{'Chip':<10} | {'Cores':>5} | {'Topo':<5} | {'Cycles':>10} | {'Lat(ms)':>7} | {'Speedup':>7} | {'Eff%':>5} | {'NOC%':>5} | {'CUBE%':>5} | {'DMA%':>5}")
        print("-" * 88)

        for chip_name, tjson, noc_bw in (
            ("Mid-256K", REPO_ROOT / "src/midend/profiles/npu/custom_npu_256k.json", 128.0),
            ("DC-2MB", REPO_ROOT / "src/midend/profiles/npu/datacenter_npu_2m.json", 512.0),
        ):
            scaling[chip_name] = {}
            base_cycles = None
            for cores, topo in ((1, "ring"), (2, "ring"), (4, "ring"), (8, "ring"), (8, "tree")):
                slug = f"{chip_name.lower().replace('-', '_')}_{cores}c_{topo}"
                cs = compile_aetherbc_to_npu_cmdstream(
                    q3_bc,
                    wd / slug,
                    target_json=tjson,
                    enable_pingpong=True,
                    num_cores=cores,
                    noc_bw_gbs=noc_bw,
                    noc_latency_cycles=40,
                    noc_topology=topo,
                )
                tr_p = trace_dir / f"qwen3_{slug}_trace.json" if (cores == 8 and topo == "ring") else None
                sim = simulate_npu_cmdstream(cs, trace_json_path=tr_p)
                if cores == 1:
                    base_cycles = sim["total_cycles"]
                sp = base_cycles / max(1, sim["total_cycles"])
                eff = 100.0 * sp / cores
                print(
                    f"{chip_name:<10} | {cores:>4}C | {topo:<5} | {sim['total_cycles']:>10,} | "
                    f"{sim['latency_ms']:>7.3f} | {sp:>6.2f}x | {eff:>5.1f} | {sim['noc_util_pct']:>5.2f} | "
                    f"{sim['cube_util_pct']:>5.1f} | {sim['dma_util_pct']:>5.1f}"
                )
                scaling[chip_name][f"{cores}c_{topo}"] = {
                    "cycles": sim["total_cycles"],
                    "latency_ms": sim["latency_ms"],
                    "speedup": sp,
                    "efficiency_pct": eff,
                    "noc_util_pct": sim["noc_util_pct"],
                    "noc_busy_cycles": sim["noc_busy_cycles"],
                }
            # Monotonic scaling check: 1C > 2C > 4C > 8C
            assert scaling[chip_name]["1c_ring"]["cycles"] > scaling[chip_name]["2c_ring"]["cycles"]
            assert scaling[chip_name]["2c_ring"]["cycles"] > scaling[chip_name]["4c_ring"]["cycles"]
            assert scaling[chip_name]["4c_ring"]["cycles"] > scaling[chip_name]["8c_ring"]["cycles"]
    return scaling


def run_npu_cluster_noc_suite(trace_dir: str | Path | None = None) -> dict:
    tr = Path(trace_dir) if trace_dir else Path(tempfile.gettempdir()) / "aether_npu_cluster_traces"
    tr.mkdir(parents=True, exist_ok=True)
    r_coll = bench_explicit_collective_tp_and_ep(tr)
    r_scale = bench_cluster_scaling_dse(tr)
    return {"explicit_collectives": r_coll, "cluster_scaling": r_scale}


if __name__ == "__main__":
    run_npu_cluster_noc_suite()
