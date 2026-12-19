#!/usr/bin/env python3
"""AetherCompiler Pluggable NPU Command Stream & Cycle-Accurate Simulator Backend.

Strictly separated from the Frontend and Midend:
  - Primary Backend API `compile_midend_to_npu_cmdstream(midend_manifest_path, out_dir, ...)`:
    Consumes ONLY Contract #2 (`<stem>.mid.mlir` + `<stem>.midend_manifest.json`),
    runs `--aether-emit-npu-cmdstream` (`libAetherBackendNPU.a`), and produces the
    canonical multi-engine NPU Command Stream JSON.
  - Convenience 2-Stage Facade `compile_aetherbc_to_npu_cmdstream(bc_path, out_dir, ...)`:
    Stage 1 -> `midend.run_midend.compile_aetherbc_to_midend()` (Contract #1 -> Contract #2)
    Stage 2 -> `compile_midend_to_npu_cmdstream()` (Contract #2 -> NPU Command Stream)
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

NPU_DIR = Path(__file__).resolve().parent
REPO_ROOT = Path(__file__).resolve().parents[4]
for _p in (str(REPO_ROOT / "src"), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from midend.run_midend import (  # noqa: E402
    compile_aetherbc_to_midend,
    find_aether_opt,
    validate_midend_contract,
)


def compile_midend_to_npu_cmdstream(
    midend_manifest_path: str | Path,
    out_dir: str | Path,
    *,
    target_profile: str | None = None,
    target_json: str | Path | None = None,
    enable_pingpong: bool = True,
    max_unrolled_tiles: int = 4096,
    num_cores: int = 1,
    noc_bw_gbs: float = 256.0,
    noc_latency_cycles: int = 40,
    noc_topology: str = "ring",
    aether_opt: str | None = None,
) -> dict:
    """Pure NPU Backend: consume Contract #2 (`.mid.mlir` + `.midend_manifest.json`) -> NPU Command Stream."""
    manifest = validate_midend_contract(midend_manifest_path)
    mid_mlir_path = Path(manifest["mid_mlir_path"]).resolve()
    out_root = Path(out_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    stem = Path(manifest["bytecode_source"]).stem

    aether_opt_bin = find_aether_opt(aether_opt)
    eff_target_json = target_json or manifest.get("target_json")
    eff_target_profile = target_profile or manifest.get("target_profile") or "generic-npu-sram256k"
    if eff_target_json:
        tgt_opt = f"target-json={Path(eff_target_json).resolve()}"
    else:
        tgt_opt = f"target={eff_target_profile}"

    cmd_json_path = out_root / f"{stem}.npu_cmdstream.json"
    npu_mlir_path = out_root / f"{stem}.npu_planned.mlir"
    pp_str = "true" if enable_pingpong else "false"
    subprocess.run(
        [
            aether_opt_bin,
            str(mid_mlir_path),
            (
                f"--aether-emit-npu-cmdstream={tgt_opt} enable-pingpong={pp_str} "
                f"max-unrolled-tiles={int(max_unrolled_tiles)} num-cores={int(num_cores)} "
                f"noc-bw-gbs={float(noc_bw_gbs)} noc-latency-cycles={int(noc_latency_cycles)} "
                f"noc-topology={noc_topology} output-json={cmd_json_path}"
            ),
            "-o",
            str(npu_mlir_path),
        ],
        check=True,
    )

    data = json.loads(cmd_json_path.read_text(encoding="utf-8"))
    data["cmdstream_path"] = str(cmd_json_path)
    data["planned_mlir_path"] = str(npu_mlir_path)
    data["midend_manifest_path"] = str(Path(midend_manifest_path).resolve())
    return data


def compile_aetherbc_to_npu_cmdstream(
    bc_path: str | Path,
    out_dir: str | Path,
    *,
    target_profile: str | None = None,
    target_json: str | Path | None = None,
    enable_pingpong: bool = True,
    fuse: bool = True,
    schedule_min_peak: bool = True,
    enable_microkernel: bool = False,
    enable_tier_spill: bool = True,
    max_unrolled_tiles: int = 4096,
    num_cores: int = 1,
    noc_bw_gbs: float = 256.0,
    noc_latency_cycles: int = 40,
    noc_topology: str = "ring",
) -> dict:
    """2-Stage Facade: Stage 1 Midend (Contract #2) -> Stage 2 NPU Command Stream Backend."""
    manifest = compile_aetherbc_to_midend(
        bc_path,
        out_dir,
        fuse=fuse,
        schedule_min_peak=schedule_min_peak,
        enable_microkernel=enable_microkernel,
        target_profile=None if target_json else (target_profile or "generic-npu-sram256k"),
        target_json=target_json,
        static_plan=True,
        enable_tier_spill=enable_tier_spill,
        dma_staging=True,
        dma_materialize_copies=False,
    )
    return compile_midend_to_npu_cmdstream(
        manifest["midend_manifest_path"],
        out_dir,
        target_profile=target_profile,
        target_json=target_json,
        enable_pingpong=enable_pingpong,
        max_unrolled_tiles=max_unrolled_tiles,
        num_cores=num_cores,
        noc_bw_gbs=noc_bw_gbs,
        noc_latency_cycles=noc_latency_cycles,
        noc_topology=noc_topology,
    )


def _merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not intervals:
        return []
    ordered = sorted(intervals)
    merged = [ordered[0]]
    for s, e in ordered[1:]:
        ps, pe = merged[-1]
        if s <= pe:
            merged[-1] = (ps, max(pe, e))
        else:
            merged.append((s, e))
    return merged


def _interval_overlap_cycles(a: list[tuple[int, int]], b: list[tuple[int, int]]) -> int:
    ma = _merge_intervals(a)
    mb = _merge_intervals(b)
    i = j = overlap = 0
    while i < len(ma) and j < len(mb):
        lo = max(ma[i][0], mb[j][0])
        hi = min(ma[i][1], mb[j][1])
        if hi > lo:
            overlap += hi - lo
        if ma[i][1] < mb[j][1]:
            i += 1
        else:
            j += 1
    return overlap


def _cmd_duration_cycles(cmd: dict, target: dict, clock_ghz: float, ddr_ws_bytes: int) -> int:
    opcode = cmd["opcode"]
    sram_tier = target.get("sram_tier", "onchip_sram")
    sram_rbw = max(8.0, float(target.get("sram_read_bw_gbs", 512.0))) / clock_ghz
    sram_wbw = max(8.0, float(target.get("sram_write_bw_gbs", 512.0))) / clock_ghz
    ddr_rbw = max(4.0, float(target.get("ddr_read_bw_gbs", 64.0))) / clock_ghz
    ddr_wbw = max(4.0, float(target.get("ddr_write_bw_gbs", 64.0))) / clock_ghz
    sram_lat = int(target.get("sram_latency_cycles", 2))
    ddr_lat = int(target.get("ddr_latency_cycles", 90))

    if opcode in ("DMA_LOAD_2D", "DMA_STORE_2D", "DMA_COPY"):
        nbytes = int(cmd.get("bytes", 0))
        src = cmd.get("src_tier", "")
        dst = cmd.get("dst_tier", "")
        if src != sram_tier and dst == sram_tier:
            bw, lat = ddr_rbw, ddr_lat
        elif src == sram_tier and dst != sram_tier:
            bw, lat = ddr_wbw, ddr_lat
        else:
            bw, lat = min(sram_rbw, sram_wbw), sram_lat
        return max(1, lat + math.ceil(nbytes / bw))

    if opcode == "GEMM_TILE":
        flops = int(cmd.get("flops", 0))
        mac_m = max(1, int(target.get("mac_m", 16)))
        mac_n = max(1, int(target.get("mac_n", 16)))
        cube_cnt = max(1, int(target.get("cube_count", 1)))
        # Consistent with AetherDMAStaging roofline: 2 * mac_m * mac_n * cube_count FLOPs/cycle
        peak_fpc = 2.0 * mac_m * mac_n * cube_cnt
        startup = mac_m + mac_n
        return max(1, startup + math.ceil(flops / peak_fpc))

    if opcode == "VPU_OP":
        vpu_ops = int(cmd.get("vpu_ops", 0))
        rbytes = int(cmd.get("read_bytes", 0))
        wbytes = int(cmd.get("write_bytes", 0))
        vec_bits = max(64, int(target.get("vpu_vector_bits", 256)))
        vpu_cnt = max(1, int(target.get("vpu_count", 1)))
        lanes = max(1, (vec_bits // 32) * vpu_cnt)
        comp_cyc = math.ceil(vpu_ops / lanes)
        # If static workspace spilled buffers to DDR, VPU pays blended DDR+SRAM bandwidth
        eff_bw = min(sram_rbw, ddr_rbw * 2.0) if ddr_ws_bytes > 0 else sram_rbw
        mem_cyc = math.ceil((rbytes + wbytes) / max(4.0, eff_bw))
        return max(1, sram_lat + max(comp_cyc, mem_cyc))

    if opcode in ("NOC_ALLREDUCE", "NOC_ALLGATHER", "NOC_ALLTOALL"):
        p = max(2, int(cmd.get("lanes", target.get("cluster_cores", 2))))
        nbytes = int(cmd.get("bytes", 0))
        topo = cmd.get("topology", target.get("noc_topology", "ring"))
        noc_bw = max(8.0, float(target.get("noc_bw_gbs", 256.0))) / clock_ghz
        alpha = max(1, int(target.get("noc_latency_cycles", 40)))
        if opcode == "NOC_ALLREDUCE":
            if topo == "tree":
                steps = max(1, int(math.ceil(math.log2(p))))
                return max(1, 2 * steps * alpha + math.ceil(2.0 * steps * nbytes / noc_bw))
            # Optimal Ring AllReduce (Reduce-Scatter + AllGather)
            return max(1, 2 * (p - 1) * alpha + math.ceil((2.0 * (p - 1) / p) * nbytes / noc_bw))
        # Ring AllGather / AllToAll
        return max(1, (p - 1) * alpha + math.ceil(((p - 1) / p) * nbytes / noc_bw))

    if opcode == "SYNC_BARRIER":
        return 1

    return 1


def simulate_npu_cmdstream(
    cmdstream: dict | str | Path,
    *,
    clock_ghz: float = 1.0,
    trace_json_path: str | Path | None = None,
    max_trace_events: int = 25000,
) -> dict:
    """Run exact discrete-event cycle-accurate multi-engine NPU simulation.

    Models independent asynchronous engine queues (`DMA`, `CUBE`, `VPU`, `CTRL`)
    with strict event-dependency resolution (`wait_events` -> `signal_event`),
    measuring real Ping-Pong DMA/CUBE overlap cycles and exporting Chrome Tracing JSON.
    """
    if isinstance(cmdstream, (str, Path)):
        data = json.loads(Path(cmdstream).read_text(encoding="utf-8"))
    else:
        data = cmdstream

    target = data["target"]
    mem_plan = data.get("memory_plan", {})
    ddr_ws_bytes = int(mem_plan.get("ddr_workspace_bytes", 0))
    commands = data.get("commands", [])

    engine_free: dict[str, int] = {"DMA": 0, "CUBE": 0, "VPU": 0, "NOC": 0, "CTRL": 0}
    event_done: dict[int, int] = {0: 0}

    intervals: dict[str, list[tuple[int, int]]] = {"DMA": [], "CUBE": [], "VPU": [], "NOC": [], "CTRL": []}
    records: list[dict] = []

    for cmd in commands:
        eng = cmd["engine"]
        waits = cmd.get("wait_events", [])
        dep_ready = 0
        for ev in waits:
            if ev not in event_done:
                raise RuntimeError(f"Deadlock / unresolved event {ev} in command id={cmd['id']} ({cmd['opcode']})")
            if event_done[ev] > dep_ready:
                dep_ready = event_done[ev]

        rep = max(1, int(cmd.get("repeat_count", 1)))
        dur = _cmd_duration_cycles(cmd, target, clock_ghz, ddr_ws_bytes) * rep
        start = max(engine_free.get(eng, 0), dep_ready)
        end = start + dur
        engine_free[eng] = end

        sig = int(cmd.get("signal_event", 0))
        if sig > 0:
            event_done[sig] = end

        intervals.setdefault(eng, []).append((start, end))
        if len(records) < max_trace_events:
            records.append(
                {
                    "id": cmd["id"],
                    "opcode": cmd["opcode"],
                    "kernel": cmd.get("kernel", ""),
                    "engine": eng,
                    "start": start,
                    "end": end,
                    "dur": dur,
                    "slot": cmd.get("slot", -1),
                    "op_index": cmd.get("op_index", -1),
                    "bytes": cmd.get("bytes", 0),
                    "flops": cmd.get("flops", 0),
                    "vpu_ops": cmd.get("vpu_ops", 0),
                    "tile_coord": cmd.get("tile_coord", []),
                    "wait_events": waits,
                    "signal_event": sig,
                }
            )

    total_cycles = max(1, max(engine_free.values()))
    dma_busy = sum(e - s for s, e in _merge_intervals(intervals["DMA"]))
    cube_busy = sum(e - s for s, e in _merge_intervals(intervals["CUBE"]))
    vpu_busy = sum(e - s for s, e in _merge_intervals(intervals["VPU"]))
    noc_busy = sum(e - s for s, e in _merge_intervals(intervals["NOC"]))
    compute_merged = _merge_intervals(intervals["CUBE"] + intervals["VPU"])
    overlap_cycles = _interval_overlap_cycles(intervals["DMA"], compute_merged)

    total_flops = int(data["summary"].get("total_cube_flops", 0)) + int(data["summary"].get("total_vpu_ops", 0))
    total_dma_bytes = int(data["summary"].get("total_dma_bytes", 0))
    latency_ms = total_cycles / (clock_ghz * 1e6)  # cycles / (GHz * 1e9) * 1e3
    achieved_tflops = (total_flops / max(1, total_cycles)) * clock_ghz / 1e3
    effective_bw_gbs = (total_dma_bytes / max(1, total_cycles)) * clock_ghz

    dma_util = 100.0 * dma_busy / total_cycles
    cube_util = 100.0 * cube_busy / total_cycles
    vpu_util = 100.0 * vpu_busy / total_cycles
    noc_util = 100.0 * noc_busy / total_cycles
    dma_hidden_pct = 100.0 * overlap_cycles / max(1, dma_busy) if dma_busy > 0 else 0.0

    if dma_busy >= cube_busy and dma_busy >= vpu_busy:
        bottleneck = "dma_bound"
    elif cube_busy >= vpu_busy:
        bottleneck = "cube_bound"
    else:
        bottleneck = "vpu_bound"

    if trace_json_path is not None:
        export_chrome_trace(data, records, trace_json_path, clock_ghz=clock_ghz)

    return {
        "func_name": data.get("func_name", "unknown"),
        "target_id": target.get("target_id", "unknown"),
        "pingpong_enabled": bool(data.get("pingpong_enabled", False)),
        "clock_ghz": clock_ghz,
        "total_cycles": total_cycles,
        "latency_ms": latency_ms,
        "dma_busy_cycles": dma_busy,
        "cube_busy_cycles": cube_busy,
        "vpu_busy_cycles": vpu_busy,
        "noc_busy_cycles": noc_busy,
        "overlap_cycles": overlap_cycles,
        "dma_util_pct": dma_util,
        "cube_util_pct": cube_util,
        "vpu_util_pct": vpu_util,
        "noc_util_pct": noc_util,
        "cluster_cores": int(target.get("cluster_cores", 1)),
        "noc_topology": target.get("noc_topology", "ring"),
        "dma_hidden_pct": dma_hidden_pct,
        "achieved_tflops": achieved_tflops,
        "effective_bw_gbs": effective_bw_gbs,
        "bottleneck": bottleneck,
        "sram_workspace_bytes": int(mem_plan.get("sram_workspace_bytes", 0)),
        "ddr_workspace_bytes": ddr_ws_bytes,
        "spilled_buffers": int(mem_plan.get("spilled_buffers", 0)),
        "total_cmds": int(data["summary"].get("total_cmds", len(commands))),
        "trace_json_path": str(trace_json_path) if trace_json_path is not None else None,
        "records": records,
    }


def export_chrome_trace(
    cmdstream: dict,
    records: list[dict],
    out_path: str | Path,
    *,
    clock_ghz: float = 1.0,
) -> Path:
    """Export standard Chrome Tracing / Perfetto (`chrome://tracing` / `ui.perfetto.dev`) JSON."""
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    tid_map = {"DMA": 1, "CUBE": 2, "VPU": 3, "CTRL": 4, "NOC": 5}
    cname_map = {
        "DMA_LOAD_2D": "thread_state_iowait",
        "DMA_STORE_2D": "rail_load",
        "DMA_COPY": "generic_work",
        "GEMM_TILE": "good",
        "VPU_OP": "rail_animation",
        "SYNC_BARRIER": "terrible",
        "NOC_ALLREDUCE": "bad",
        "NOC_ALLGATHER": "olive",
        "NOC_ALLTOALL": "yellow",
    }

    events: list[dict] = [
        {"name": "process_name", "ph": "M", "pid": 1, "args": {"name": f"AetherNPU ({cmdstream['target']['target_id']})"}},
        {"name": "thread_name", "ph": "M", "pid": 1, "tid": 1, "args": {"name": "01_DMA_ENGINE (Async 2D DMA)"}},
        {"name": "thread_name", "ph": "M", "pid": 1, "tid": 2, "args": {"name": f"02_CUBE_ENGINE ({cmdstream['target'].get('cube_engine_id', 'CUBE')})"}},
        {"name": "thread_name", "ph": "M", "pid": 1, "tid": 3, "args": {"name": f"03_VPU_ENGINE ({cmdstream['target'].get('vpu_engine_id', 'VPU')})"}},
        {"name": "thread_name", "ph": "M", "pid": 1, "tid": 4, "args": {"name": "04_CTRL_SYNC (Barriers)"}},
        {"name": "thread_name", "ph": "M", "pid": 1, "tid": 5, "args": {"name": "05_NOC_COLLECTIVE (On-Chip Ring/Tree NoC)"}},
    ]

    us_per_cycle = 1.0 / (clock_ghz * 1000.0)  # 1 cycle @ 1 GHz = 0.001 us (1 ns)
    for r in records:
        label = r["opcode"]
        if r["kernel"]:
            label = f"{label}({r['kernel']})"
        elif r["slot"] >= 0:
            label = f"{label}[S{r['slot']}]"
        events.append(
            {
                "name": label,
                "cat": r["engine"],
                "ph": "X",
                "pid": 1,
                "tid": tid_map.get(r["engine"], 4),
                "ts": round(r["start"] * us_per_cycle, 4),
                "dur": round(max(1, r["dur"]) * us_per_cycle, 4),
                "cname": cname_map.get(r["opcode"], "generic_work"),
                "args": {
                    "cmd_id": r["id"],
                    "op_index": r["op_index"],
                    "slot": r["slot"],
                    "tile_coord": r["tile_coord"],
                    "bytes": r["bytes"],
                    "flops": r["flops"],
                    "vpu_ops": r["vpu_ops"],
                    "start_cycle": r["start"],
                    "end_cycle": r["end"],
                    "wait_events": r["wait_events"],
                    "signal_event": r["signal_event"],
                },
            }
        )

    payload = {"displayTimeUnit": "ns", "traceEvents": events}
    out_p.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    return out_p


def format_ascii_timeline(sim_result: dict, width: int = 64) -> str:
    """Render a compact multi-engine ASCII Gantt chart for quick terminal inspection."""
    total = max(1, int(sim_result["total_cycles"]))
    recs = sim_result.get("records", [])
    rows = []
    for eng, ch in (("DMA", "="), ("CUBE", "#"), ("VPU", "+"), ("NOC", "*")):
        buf = ["."] * width
        for r in recs:
            if r["engine"] != eng:
                continue
            c0 = min(width - 1, int(r["start"] * width / total))
            c1 = min(width, max(c0 + 1, int(math.ceil(r["end"] * width / total))))
            mark = "0" if (eng == "DMA" and r["slot"] == 0) else ("1" if (eng == "DMA" and r["slot"] == 1) else ch)
            for idx in range(c0, c1):
                buf[idx] = mark
        rows.append(f"  {eng:4s} |{''.join(buf)}|")
    return "\n".join(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description="Compile .aetherbc -> NPU CmdStream -> Cycle-Accurate Multi-Engine Sim")
    ap.add_argument("bc_path", type=Path, help="Input frozen .aetherbc path")
    ap.add_argument("--target-json", type=Path, default=RV_DIR / "src/midend/profiles/npu/custom_npu_256k.json")
    ap.add_argument("--no-pingpong", action="store_true")
    ap.add_argument("--clock-ghz", type=float, default=1.0)
    ap.add_argument("--trace-out", type=Path, default=None)
    args = ap.parse_args()

    with tempfile.TemporaryDirectory(prefix="aether_npu_sim_") as td:
        cs = compile_aetherbc_to_npu_cmdstream(
            args.bc_path,
            td,
            target_json=args.target_json,
            enable_pingpong=not args.no_pingpong,
        )
        res = simulate_npu_cmdstream(cs, clock_ghz=args.clock_ghz, trace_json_path=args.trace_out)
        print(
            f"[{res['func_name']} @ {res['target_id']} | pingpong={res['pingpong_enabled']}]\n"
            f"  Cycles={res['total_cycles']:,} ({res['latency_ms']:.3f} ms @ {args.clock_ghz:.1f} GHz) | "
            f"Achieved={res['achieved_tflops']:.2f} TFLOPS | EffBW={res['effective_bw_gbs']:.1f} GB/s\n"
            f"  Util: DMA={res['dma_util_pct']:.1f}%, CUBE={res['cube_util_pct']:.1f}%, VPU={res['vpu_util_pct']:.1f}% | "
            f"Overlap={res['dma_hidden_pct']:.1f}% ({res['bottleneck']})"
        )
        print(format_ascii_timeline(res))


if __name__ == "__main__":
    main()
