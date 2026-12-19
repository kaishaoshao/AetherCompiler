#!/usr/bin/env python3
"""Benchmark Persistent Freestanding `clone()` Multi-Core Thread Pool (1T / 2T / 4T)
Integrated Directly into MLIR Outlined RVV 1.0 UKernels (`rvv_microkernel.c`).

Tests ONE single compiled RV64GCV ELF per workload switched solely via `AETHER_RV_THREADS=1|2|4`
on QEMU 8.2.2 (`-cpu rv64,v=true,vlen=256`, zero glibc / zero libpthread / 0 model mallocs):
  1. Outlined FP32 SwiGLU MLP (`64x512 -> 1024 -> 512`, M-dimension row-block parallelism)
  2. Outlined FP8 E4M3FN Block-128 Decode GEMV (`1x1024x3072`, N-block-128 column parallelism)
  3. Outlined FP8 E4M3FN Block-128 Prefill GEMM (`32x1024x3072`, M-row + 4x FP8 decode reuse)
"""
from __future__ import annotations

import os
from pathlib import Path
import sys
from pathlib import Path as _AetherBootPath
_AETHER_REPO = _AetherBootPath(__file__).resolve().parents[2]
for _p in (_AETHER_REPO, _AETHER_REPO / 'python', _AETHER_REPO / 'backends/riscv', _AETHER_REPO / 'examples' / 'riscv', _AETHER_REPO / 'benchmarks' / 'npu_sim', _AETHER_REPO / 'benchmarks' / 'riscv'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import tempfile
import time

import numpy as np

RV_DIR = Path(__file__).resolve().parent
REPO_ROOT = Path(__file__).resolve().parents[2]
for p in (str(REPO_ROOT), str(REPO_ROOT / "src" / "frontend" / "python"), str(RV_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from aether.dtype import DType, DeviceRef
from aether.graph import Graph, TensorType, Weight, ops
from aether.nn import CompiledModel
from compile_riscv import compile_aetherbc_to_riscv
from run_riscv_qemu import run_riscv_elf


def _decode_fp8_e4m3_np(qw_u8: np.ndarray, sc: np.ndarray) -> np.ndarray:
    u = qw_u8.astype(np.uint32)
    sign = (u & 0x80) << 24
    exp4 = (u >> 3) & 0x0F
    man3 = u & 0x07
    norm = (sign | ((exp4 + 120) << 23) | (man3 << 20)).view(np.float32)
    sub = ((-1.0) ** ((u >> 7).astype(np.float32))) * man3.astype(np.float32) * (2.0 ** -9)
    w = np.where(exp4 == 0, sub, norm).astype(np.float32)
    return w * np.repeat(np.repeat(sc, 128, axis=0), 128, axis=1)


def _cos_and_diff(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    a64, b64 = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
    cos = float(np.dot(a64, b64) / (np.linalg.norm(a64) * np.linalg.norm(b64) + 1e-12))
    return cos, float(np.max(np.abs(a64 - b64)))


def run_multicore_ukernel_benchmark() -> dict:
    dev = DeviceRef.CPU(0)
    rng = np.random.default_rng(2026)
    results: dict = {}

    with tempfile.TemporaryDirectory(prefix="aether_mc_uk_") as td:
        wd = Path(td)

        # 1. FP32 SwiGLU MLP (64x512 -> 1024 -> 512) — M-split 1T/2T/4T
        M, H, INTER = 128, 512, 1024
        with Graph("mc_fp32_swiglu", [TensorType(DType.f32, [M, H], device=dev)]) as g1:
            x = g1.inputs[0]
            wg = g1.add_weight(Weight("wg", DType.f32, [H, INTER], device=dev))
            wu = g1.add_weight(Weight("wu", DType.f32, [H, INTER], device=dev))
            wdn = g1.add_weight(Weight("wd", DType.f32, [INTER, H], device=dev))
            g1.output(ops.matmul(ops.mul(ops.silu(ops.matmul(x, wg)), ops.matmul(x, wu)), wdn))
        bc1 = wd / "mc_fp32_swiglu.aetherbc"
        CompiledModel(g1.build_ir(run_pipeline=True)).export_aetherbc(bc1, opt_pipeline=False)

        abi1 = compile_aetherbc_to_riscv(
            bc1, wd / "fp32_rvv", arch="rv64gcv", vlen_bits=256, fuse=True,
            static_plan=True, outline_ukernel=True
        )
        x1 = rng.standard_normal((M, H), dtype=np.float32) * 0.2
        w1 = {
            "wg": rng.standard_normal((H, INTER), dtype=np.float32) * 0.05,
            "wu": rng.standard_normal((H, INTER), dtype=np.float32) * 0.05,
            "wd": rng.standard_normal((INTER, H), dtype=np.float32) * 0.05,
        }
        g_ref = x1 @ w1["wg"]
        ref1 = ((g_ref / (1.0 + np.exp(-g_ref))) * (x1 @ w1["wu"])) @ w1["wd"]

        fp32_t = {}
        for nt in (1, 2, 4):
            tel: dict[str, int] = {}
            t0 = time.perf_counter()
            (out1,) = run_riscv_elf(abi1["runtime_abi_path"], [x1], w1, [(M, H)], telemetry_out=tel, num_threads=nt)
            ms = (time.perf_counter() - t0) * 1000.0
            cos, diff = _cos_and_diff(out1, ref1)
            assert tel["model_alloc_count"] == 0 and tel.get("threads") == nt and cos > 0.999999 and diff < 1e-4
            fp32_t[f"{nt}T"] = {"ms": ms, "cos": cos, "diff": diff}
        results["fp32_swiglu"] = {
            "outlined_calls": abi1["outlined_ukernel_calls"],
            "rvv_insns": abi1["rvv_vector_insn_count"],
            "timings": fp32_t,
            "speedup_4t": fp32_t["1T"]["ms"] / fp32_t["4T"]["ms"],
        }

        # 2. FP8 E4M3FN Block-128 Decode GEMV (1x1024x3072) — N-block-128 split 1T/2T/4T
        K2, N2 = 1024, 3072
        with Graph("mc_fp8_decode", [TensorType(DType.f32, [1, K2], device=dev)]) as g2:
            x = g2.inputs[0]
            qw = g2.add_weight(Weight("qw", DType.fp8_e4m3fn, [K2, N2], device=dev))
            sc = g2.add_weight(Weight("sc", DType.f32, [K2 // 128, N2 // 128], device=dev))
            w = ops.quant_dequantize(qw, sc, scheme="fp8_block", bits=8, group_shape=[128, 128], out_dtype=DType.f32, out_shape=[K2, N2])
            g2.output(ops.matmul(x, w))
        bc2 = wd / "mc_fp8_decode.aetherbc"
        CompiledModel(g2.build_ir(run_pipeline=True)).export_aetherbc(bc2, opt_pipeline=False)

        abi2 = compile_aetherbc_to_riscv(
            bc2, wd / "fp8_dec_rvv", arch="rv64gcv", vlen_bits=256, fuse=True, fuse_dequant_matmul=True,
            target_profile="rv64gcv-v256", static_plan=True, outline_ukernel=True
        )
        x2 = rng.standard_normal((1, K2), dtype=np.float32) * 0.2
        qw2 = rng.integers(0, 120, size=(K2, N2), dtype=np.uint8)
        sc2 = rng.uniform(0.005, 0.02, size=(K2 // 128, N2 // 128)).astype(np.float32)
        ref2 = x2 @ _decode_fp8_e4m3_np(qw2, sc2)

        fp8_dec_t = {}
        for nt in (1, 2, 4):
            tel = {}
            t0 = time.perf_counter()
            (out2,) = run_riscv_elf(
                abi2["runtime_abi_path"], [x2], {"qw": qw2.view(np.int8), "sc": sc2}, [(1, N2)],
                telemetry_out=tel, num_threads=nt
            )
            ms = (time.perf_counter() - t0) * 1000.0
            cos, diff = _cos_and_diff(out2, ref2)
            assert tel["model_alloc_count"] == 0 and tel.get("threads") == nt and cos > 0.999999 and diff < 1e-4
            fp8_dec_t[f"{nt}T"] = {"ms": ms, "cos": cos, "diff": diff}
        results["fp8_decode_gemv"] = {
            "outlined_fp8_calls": abi2["outlined_fp8_ukernel_calls"],
            "rvv_insns": abi2["rvv_vector_insn_count"],
            "timings": fp8_dec_t,
            "speedup_4t": fp8_dec_t["1T"]["ms"] / fp8_dec_t["4T"]["ms"],
        }

        # 3. FP8 E4M3FN Block-128 Prefill GEMM (32x1024x3072) — M-row split + Mr=4 FP8 reuse 1T/2T/4T
        M3 = 32
        with Graph("mc_fp8_prefill", [TensorType(DType.f32, [M3, K2], device=dev)]) as g3:
            x = g3.inputs[0]
            qw = g3.add_weight(Weight("qw", DType.fp8_e4m3fn, [K2, N2], device=dev))
            sc = g3.add_weight(Weight("sc", DType.f32, [K2 // 128, N2 // 128], device=dev))
            w = ops.quant_dequantize(qw, sc, scheme="fp8_block", bits=8, group_shape=[128, 128], out_dtype=DType.f32, out_shape=[K2, N2])
            g3.output(ops.matmul(x, w))
        bc3 = wd / "mc_fp8_prefill.aetherbc"
        CompiledModel(g3.build_ir(run_pipeline=True)).export_aetherbc(bc3, opt_pipeline=False)

        abi3 = compile_aetherbc_to_riscv(
            bc3, wd / "fp8_pre_rvv", arch="rv64gcv", vlen_bits=256, fuse=True, fuse_dequant_matmul=True,
            target_profile="rv64gcv-v256", static_plan=True, outline_ukernel=True
        )
        x3 = rng.standard_normal((M3, K2), dtype=np.float32) * 0.2
        ref3 = x3 @ _decode_fp8_e4m3_np(qw2, sc2)

        fp8_pre_t = {}
        for nt in (1, 2, 4):
            tel = {}
            t0 = time.perf_counter()
            (out3,) = run_riscv_elf(
                abi3["runtime_abi_path"], [x3], {"qw": qw2.view(np.int8), "sc": sc2}, [(M3, N2)],
                telemetry_out=tel, num_threads=nt
            )
            ms = (time.perf_counter() - t0) * 1000.0
            cos, diff = _cos_and_diff(out3, ref3)
            assert tel["model_alloc_count"] == 0 and tel.get("threads") == nt and cos > 0.999999 and diff < 1e-4
            fp8_pre_t[f"{nt}T"] = {"ms": ms, "cos": cos, "diff": diff}
        results["fp8_prefill_gemm"] = {
            "outlined_fp8_calls": abi3["outlined_fp8_ukernel_calls"],
            "rvv_insns": abi3["rvv_vector_insn_count"],
            "timings": fp8_pre_t,
            "speedup_4t": fp8_pre_t["1T"]["ms"] / fp8_pre_t["4T"]["ms"],
        }

    print("=== Persistent clone() Multi-Core RVV 1.0 UKernel Scaling (QEMU 8.2.2 VLEN=256, 0 malloc) ===")
    for k, label in [
        ("fp32_swiglu", "FP32 SwiGLU (128x512->1024->512, M-split)"),
        ("fp8_decode_gemv", "FP8 E4M3 Decode GEMV (1x1024x3072, N-b128)"),
        ("fp8_prefill_gemm", "FP8 E4M3 Prefill GEMM (32x1024x3072, M-split)"),
    ]:
        r = results[k]
        t = r["timings"]
        print(
            f"  {label:<46s} | 1T={t['1T']['ms']:6.1f} ms | 2T={t['2T']['ms']:6.1f} ms | "
            f"4T={t['4T']['ms']:6.1f} ms | 4T/1T={r['speedup_4t']:.2f}x | Cos={t['4T']['cos']:.6f} | Diff={t['4T']['diff']:.2e}"
        )
    return results


if __name__ == "__main__":
    run_multicore_ukernel_benchmark()
