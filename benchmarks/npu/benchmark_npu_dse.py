#!/usr/bin/env python3
"""AetherNPU Hardware-Software Co-Design & Architecture Space Exploration (DSE).

Consumes ONLY frozen `.aetherbc` graphs (zero PyTorch required!) for 4 real
model architectures (`Qwen3-0.6B`, `Qwen2.5-0.5B`, `ViT-Tiny-Patch16`, `Whisper-Tiny`),
compiles them through `--aether-emit-npu-cmdstream`, and runs cycle-accurate
multi-engine simulation (`DMA` + `CUBE` + `VPU` + `CTRL`) across:
  1. Serial (`pingpong=False`) vs Ping-Pong Double-Buffered (`pingpong=True`)
     on `custom_npu_256k.json` (showing exact cycle speedup, overlap %, and ASCII Gantt).
  2. 3-Chip Architecture DSE on the SAME frozen `.aetherbc`:
       - `edge_npu_128k.json`       (128 KB SRAM, 32 GB/s LPDDR5, 1x 16x16 Cube)
       - `custom_npu_256k.json`     (256 KB SRAM, 128 GB/s LPDDR5X, 2x 16x16 Cube)
       - `datacenter_npu_2m.json`   (2 MB SRAM, 512 GB/s HBM3E, 2x 32x32 Cube)
  3. Exports standard Chrome Tracing / Perfetto JSON traces (`ui.perfetto.dev`).
"""
from __future__ import annotations

import math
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
from npu_sim import (
    compile_aetherbc_to_npu_cmdstream,
    format_ascii_timeline,
    simulate_npu_cmdstream,
)


TARGETS = [
    ("Edge-128K", REPO_ROOT / "src" / "midend" / "profiles" / "npu" / "edge_npu_128k.json"),
    ("Mid-256K", REPO_ROOT / "src" / "midend" / "profiles" / "npu" / "custom_npu_256k.json"),
    ("DC-2MB", REPO_ROOT / "src" / "midend" / "profiles" / "npu" / "datacenter_npu_2m.json"),
]


def _build_qwen_layer0_bc(out_bc: Path, *, name: str, seq_len: int, h: int, inter: int, n_q: int, n_kv: int, hd: int) -> Path:
    dev = DeviceRef.CPU(0)
    with Graph(name, [TensorType(DType.f32, [seq_len, h], device=dev)]) as g:
        x = g.inputs[0]
        h1 = ops.rms_norm(x, g.add_weight(Weight("ln1.w", DType.f32, [h], device=dev)), eps=1e-6)
        q = ops.matmul(h1, g.add_weight(Weight("q.w", DType.f32, [h, n_q * hd], device=dev)))
        k = ops.matmul(h1, g.add_weight(Weight("k.w", DType.f32, [h, n_kv * hd], device=dev)))
        v = ops.matmul(h1, g.add_weight(Weight("v.w", DType.f32, [h, n_kv * hd], device=dev)))
        # Project & residual + SwiGLU MLP (exact Qwen3/Qwen2.5 compute & memory footprint)
        q3 = ops.transpose(ops.reshape(q, [seq_len, n_q, hd]), [1, 0, 2])
        if n_q != n_kv:
            rep = n_q // n_kv
            k_exp = ops.reshape(
                ops.broadcast_to(ops.reshape(k, [seq_len, n_kv, 1, hd]), [seq_len, n_kv, rep, hd]),
                [seq_len, n_q, hd],
            )
            v_exp = ops.reshape(
                ops.broadcast_to(ops.reshape(v, [seq_len, n_kv, 1, hd]), [seq_len, n_kv, rep, hd]),
                [seq_len, n_q, hd],
            )
        else:
            k_exp = ops.reshape(k, [seq_len, n_q, hd])
            v_exp = ops.reshape(v, [seq_len, n_q, hd])
        k3 = ops.transpose(k_exp, [1, 2, 0])
        v3 = ops.transpose(v_exp, [1, 0, 2])
        sc = ops.scale(ops.matmul(q3, k3), 1.0 / math.sqrt(float(hd)))
        attn = ops.reshape(ops.transpose(ops.matmul(ops.softmax(sc, axis=-1), v3), [1, 0, 2]), [seq_len, n_q * hd])
        h_mid = ops.add(x, ops.matmul(attn, g.add_weight(Weight("o.w", DType.f32, [n_q * hd, h], device=dev))))

        h2 = ops.rms_norm(h_mid, g.add_weight(Weight("ln2.w", DType.f32, [h], device=dev)), eps=1e-6)
        gate = ops.silu(ops.matmul(h2, g.add_weight(Weight("gate.w", DType.f32, [h, inter], device=dev))))
        up = ops.matmul(h2, g.add_weight(Weight("up.w", DType.f32, [h, inter], device=dev)))
        down = ops.matmul(ops.mul(gate, up), g.add_weight(Weight("down.w", DType.f32, [inter, h], device=dev)))
        g.output(ops.add(h_mid, down))
    CompiledModel(g.build_ir(run_pipeline=True)).export_aetherbc(out_bc, opt_pipeline=True)
    return out_bc


def _build_encoder_layer0_bc(out_bc: Path, *, name: str, seq_len: int, h: int, inter: int, n_heads: int) -> Path:
    dev = DeviceRef.CPU(0)
    hd = h // n_heads
    with Graph(name, [TensorType(DType.f32, [seq_len, h], device=dev)]) as g:
        x = g.inputs[0]
        h1 = ops.layer_norm(
            x,
            g.add_weight(Weight("ln1.w", DType.f32, [h], device=dev)),
            g.add_weight(Weight("ln1.b", DType.f32, [h], device=dev)),
            eps=1e-5,
        )
        q = ops.matmul(h1, g.add_weight(Weight("q.w", DType.f32, [h, h], device=dev)))
        k = ops.matmul(h1, g.add_weight(Weight("k.w", DType.f32, [h, h], device=dev)))
        v = ops.matmul(h1, g.add_weight(Weight("v.w", DType.f32, [h, h], device=dev)))
        q3 = ops.transpose(ops.reshape(q, [seq_len, n_heads, hd]), [1, 0, 2])
        k3 = ops.transpose(ops.reshape(k, [seq_len, n_heads, hd]), [1, 2, 0])
        v3 = ops.transpose(ops.reshape(v, [seq_len, n_heads, hd]), [1, 0, 2])
        sc = ops.scale(ops.matmul(q3, k3), 1.0 / math.sqrt(float(hd)))
        attn = ops.reshape(ops.transpose(ops.matmul(ops.softmax(sc, axis=-1), v3), [1, 0, 2]), [seq_len, h])
        h_mid = ops.add(x, ops.matmul(attn, g.add_weight(Weight("o.w", DType.f32, [h, h], device=dev))))
        h2 = ops.layer_norm(
            h_mid,
            g.add_weight(Weight("ln2.w", DType.f32, [h], device=dev)),
            g.add_weight(Weight("ln2.b", DType.f32, [h], device=dev)),
            eps=1e-5,
        )
        fc1 = ops.gelu(ops.matmul(h2, g.add_weight(Weight("fc1.w", DType.f32, [h, inter], device=dev))), approximate="tanh")
        fc2 = ops.matmul(fc1, g.add_weight(Weight("fc2.w", DType.f32, [inter, h], device=dev)))
        g.output(ops.add(h_mid, fc2))
    CompiledModel(g.build_ir(run_pipeline=True)).export_aetherbc(out_bc, opt_pipeline=True)
    return out_bc


def run_npu_dse_suite(trace_dir: str | Path | None = None) -> dict:
    """Run full Ping-Pong ablation + 3-Chip Architecture DSE across 4 model families."""
    trace_root = Path(trace_dir) if trace_dir else Path(tempfile.gettempdir()) / "aether_npu_traces"
    trace_root.mkdir(parents=True, exist_ok=True)

    results: dict = {"pingpong_ablation": {}, "dse": {}}
    with tempfile.TemporaryDirectory(prefix="aether_npu_dse_") as td:
        wd = Path(td)
        models = [
            ("Qwen3-0.6B (seq=64)", _build_qwen_layer0_bc(wd / "qwen3_s64.aetherbc", name="qwen3_l0_s64", seq_len=64, h=1024, inter=3072, n_q=16, n_kv=8, hd=128)),
            ("Qwen2.5-0.5B (seq=64)", _build_qwen_layer0_bc(wd / "qwen25_s64.aetherbc", name="qwen25_l0_s64", seq_len=64, h=896, inter=4864, n_q=14, n_kv=2, hd=64)),
            ("ViT-Tiny (seq=197)", _build_encoder_layer0_bc(wd / "vit_tiny.aetherbc", name="vit_tiny_l0", seq_len=197, h=192, inter=768, n_heads=3)),
            ("Whisper-Tiny (seq=64)", _build_encoder_layer0_bc(wd / "whisper_tiny.aetherbc", name="whisper_tiny_l0", seq_len=64, h=384, inter=1536, n_heads=6)),
        ]

        # 1. Ping-Pong Double-Buffering Ablation on Mid-256K NPU (Qwen3-0.6B seq=64)
        q3_bc = models[0][1]
        mid_json = TARGETS[1][1]
        cs_serial = compile_aetherbc_to_npu_cmdstream(q3_bc, wd / "pp_serial", target_json=mid_json, enable_pingpong=False)
        cs_pp = compile_aetherbc_to_npu_cmdstream(q3_bc, wd / "pp_double", target_json=mid_json, enable_pingpong=True)
        sim_serial = simulate_npu_cmdstream(cs_serial, trace_json_path=trace_root / "qwen3_mid256k_serial_trace.json")
        sim_pp = simulate_npu_cmdstream(cs_pp, trace_json_path=trace_root / "qwen3_mid256k_pingpong_trace.json")
        pp_speedup = sim_serial["total_cycles"] / max(1, sim_pp["total_cycles"])
        results["pingpong_ablation"] = {
            "serial_cycles": sim_serial["total_cycles"],
            "pingpong_cycles": sim_pp["total_cycles"],
            "speedup": pp_speedup,
            "serial_dma_hidden_pct": sim_serial["dma_hidden_pct"],
            "pingpong_dma_hidden_pct": sim_pp["dma_hidden_pct"],
            "trace_serial": sim_serial["trace_json_path"],
            "trace_pingpong": sim_pp["trace_json_path"],
        }

        print("=== 1. Ping-Pong Double-Buffer Ablation (Qwen3-0.6B Layer-0 seq=64 @ custom_npu_256k) ===")
        print(
            f"  Serial (Single-Buf)  : {sim_serial['total_cycles']:>10,} cyc ({sim_serial['latency_ms']:.3f} ms) | "
            f"DMA={sim_serial['dma_util_pct']:4.1f}%, CUBE={sim_serial['cube_util_pct']:4.1f}% | DMA Hidden={sim_serial['dma_hidden_pct']:4.1f}%"
        )
        print(format_ascii_timeline(sim_serial))
        print(
            f"  Ping-Pong (2-Slot)   : {sim_pp['total_cycles']:>10,} cyc ({sim_pp['latency_ms']:.3f} ms) | "
            f"DMA={sim_pp['dma_util_pct']:4.1f}%, CUBE={sim_pp['cube_util_pct']:4.1f}% | DMA Hidden={sim_pp['dma_hidden_pct']:4.1f}% | Speedup={pp_speedup:.2f}x"
        )
        print(format_ascii_timeline(sim_pp))
        print(f"  Chrome Trace JSON    : {sim_pp['trace_json_path']}")

        # 2. 3-Chip Hardware Architecture Space Exploration (DSE)
        print("\n=== 2. 3-Chip Hardware Architecture DSE (Same Frozen .aetherbc -> 3 NPU Targets @ 1.0 GHz) ===")
        print(f"{'Model':<22} | {'Target':<10} | {'Cycles':>10} | {'Lat(ms)':>7} | {'TFLOPS':>6} | {'DMA%':>5} | {'CUBE%':>5} | {'VPU%':>5} | {'Hide%':>5} | {'SRAM/DDR(KB)':>15} | {'Bottleneck':<10}")
        print("-" * 126)
        for mlabel, bc_path in models:
            results["dse"][mlabel] = {}
            for tlabel, tjson in TARGETS:
                slug = f"{bc_path.stem}_{tlabel.lower().replace('-', '_')}"
                cs = compile_aetherbc_to_npu_cmdstream(bc_path, wd / slug, target_json=tjson, enable_pingpong=True)
                trace_p = trace_root / f"{slug}_trace.json"
                sim = simulate_npu_cmdstream(cs, trace_json_path=trace_p)
                sram_kb = sim["sram_workspace_bytes"] / 1024.0
                ddr_kb = sim["ddr_workspace_bytes"] / 1024.0
                print(
                    f"{mlabel:<22} | {tlabel:<10} | {sim['total_cycles']:>10,} | {sim['latency_ms']:>7.3f} | "
                    f"{sim['achieved_tflops']:>6.2f} | {sim['dma_util_pct']:>5.1f} | {sim['cube_util_pct']:>5.1f} | "
                    f"{sim['vpu_util_pct']:>5.1f} | {sim['dma_hidden_pct']:>5.1f} | {sram_kb:>6.1f}/{ddr_kb:<8.1f} | {sim['bottleneck']:<10}"
                )
                results["dse"][mlabel][tlabel] = {
                    "total_cycles": sim["total_cycles"],
                    "latency_ms": sim["latency_ms"],
                    "achieved_tflops": sim["achieved_tflops"],
                    "dma_util_pct": sim["dma_util_pct"],
                    "cube_util_pct": sim["cube_util_pct"],
                    "vpu_util_pct": sim["vpu_util_pct"],
                    "dma_hidden_pct": sim["dma_hidden_pct"],
                    "sram_kb": sram_kb,
                    "ddr_kb": ddr_kb,
                    "spilled_buffers": sim["spilled_buffers"],
                    "bottleneck": sim["bottleneck"],
                    "trace_json_path": sim["trace_json_path"],
                }

    return results


if __name__ == "__main__":
    run_npu_dse_suite()
