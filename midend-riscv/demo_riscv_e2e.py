#!/usr/bin/env python3
"""End-to-End RISC-V 64-bit (`RV64GC` execution on QEMU + `RV64GCV` RVV 1.0 Vector Codegen) Demo!

Consumes ONLY frozen `.aetherbc` + `weights_plan.json` across 3 complete commercial workloads:
  1. Full Mini-Transformer LLM (`input_ids -> Embedding -> RMSNorm + Self-Attention + SwiGLU -> RMSNorm -> lm_head -> logits`)
  2. RMSNorm + 3D Fused-Expert `GroupedExpertSwiGLU` MoE (4 experts incl. empty expert #1 + `#transpose_0_2_1`)
  3. RMSNorm + Quant-Transpose-Folded `UE8M0` Linear (IEEE-754 `bitcast(zext(e)<<23)` on RISC-V!)
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import tempfile
import time

import numpy as np

RV_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(RV_DIR))

from compile_bc_to_riscv import compile_aetherbc_to_riscv
from run_riscv_qemu import run_riscv_elf


def _cos_and_diff(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    cos = float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-12))
    return cos, float(np.max(np.abs(af - bf)))


def run_mini_transformer_riscv(work_dir: Path) -> tuple[float, float, int]:
    """Workload 1: Complete end-to-end Mini-Transformer LLM compiled from `.aetherbc` -> RISC-V 64-bit ELF!"""
    from aether.dtype import DType, DeviceRef
    from aether.graph import Graph, TensorType, Weight, ops
    from aether.interpreter import AetherInterpreter, RefTensor
    from aether.nn import CompiledModel, Embedding, Linear, Module, RMSNorm, SwiGLUMLP

    class MiniTransformerRV(Module):
        def __init__(self, vocab: int, h: int, inter: int, dev: DeviceRef):
            self.h = h
            self.embed = Embedding(vocab, h, "embed.weight", dtype=DType.f32, device=dev)
            self.n1 = RMSNorm(h, "l0.n1.weight", eps=1e-6, dtype=DType.f32, device=dev)
            self.wq = Linear(h, h, "l0.wq.weight", None, dtype=DType.f32, device=dev)
            self.wk = Linear(h, h, "l0.wk.weight", None, dtype=DType.f32, device=dev)
            self.wv = Linear(h, h, "l0.wv.weight", None, dtype=DType.f32, device=dev)
            self.wo = Linear(h, h, "l0.wo.weight", None, dtype=DType.f32, device=dev)
            self.n2 = RMSNorm(h, "l0.n2.weight", eps=1e-6, dtype=DType.f32, device=dev)
            self.mlp = SwiGLUMLP(
                Linear(h, inter, "l0.gate.weight", None, dtype=DType.f32, device=dev),
                Linear(h, inter, "l0.up.weight", None, dtype=DType.f32, device=dev),
                Linear(inter, h, "l0.down.weight", None, dtype=DType.f32, device=dev),
            )
            self.nf = RMSNorm(h, "nf.weight", eps=1e-6, dtype=DType.f32, device=dev)
            self.lm_head = Linear(h, vocab, "lm_head.weight", None, dtype=DType.f32, device=dev)

        def forward(self, input_ids):
            x = self.embed(input_ids)  # [S, H]
            h1 = self.n1(x)
            q, k, v = self.wq(h1), self.wk(h1), self.wv(h1)
            scores = ops.scale(ops.matmul(q, ops.transpose(k, [1, 0])), 1.0 / math.sqrt(self.h))
            probs = ops.softmax(scores, axis=1)
            attn_out = self.wo(ops.matmul(probs, v))
            x = ops.add(x, attn_out)
            x = ops.add(x, self.mlp(self.n2(x)))
            return self.lm_head(self.nf(x))

    dev = DeviceRef.NPU(0)
    vocab, h, inter, seq_len = 64, 32, 48, 6
    cm = MiniTransformerRV(vocab, h, inter, dev).compile(
        TensorType(DType.i64, ["S"], device=dev),
        name="mini_transformer_rv",
    )

    # Phase 1: Frontend L3 opt fuses QKV (3->1 GEMM) & Gate+Up (2->1 GEMM) into weight_plan!
    bc_path = work_dir / "mini_transformer_rv.aetherbc"
    art = cm.export_aetherbc(bc_path, opt_pipeline=True)
    wp_path = work_dir / "mini_transformer_rv.weights_plan.json"
    wp_path.write_text(json.dumps(list(art.weight_plan), indent=2), encoding="utf-8")

    # Phase 2A: Compile `.aetherbc` -> static RV64GC ELF (for QEMU 6.2 execution)
    t0 = time.perf_counter()
    abi_gc = compile_aetherbc_to_riscv(bc_path, work_dir / "rv_llm", arch="rv64gc")
    t_gc = (time.perf_counter() - t0) * 1000.0

    # Phase 2B: Compile `.aetherbc` -> static RV64GCV ELF (RVV 1.0 auto-vectorization!)
    abi_gcv = compile_aetherbc_to_riscv(bc_path, work_dir / "rv_llm", arch="rv64gcv", vlen_bits=256)

    rng = np.random.default_rng(123)
    raw_weights = {}
    for wname, ty in cm.ir.external_weights.items():
        shp = tuple(int(d.value) for d in ty.shape)
        if "n1" in wname or "n2" in wname or "nf" in wname:
            raw_weights[wname] = (rng.standard_normal(shp) * 0.2 + 1.0).astype(np.float32)
        else:
            raw_weights[wname] = (rng.standard_normal(shp) * 0.15).astype(np.float32)
    toks = np.array([3, 11, 25, 7, 42, 19], dtype=np.int64)

    # Phase 3: Execute real RISC-V 64-bit ELF inside qemu-riscv64!
    t1 = time.perf_counter()
    (logits_rv,) = run_riscv_elf(
        abi_gc["runtime_abi_path"], [toks], raw_weights, [(seq_len, vocab)], weights_plan_path=wp_path
    )
    t_qemu = (time.perf_counter() - t1) * 1000.0

    # Compare against Frontend reference interpreter on ORIGINAL unoptimized IR
    (logits_ref,) = AetherInterpreter(
        cm.ir,
        weights={k: RefTensor(v.reshape(-1).tolist(), v.shape) for k, v in raw_weights.items()},
    ).execute(RefTensor(toks.astype(np.float32).tolist(), toks.shape))
    logits_ref_np = np.array(logits_ref.data, dtype=np.float32).reshape(seq_len, vocab)
    cos, diff = _cos_and_diff(logits_rv, logits_ref_np)

    print(
        f"[RISC-V #1: Full Mini-Transformer LLM (Embedding + RMSNorm + Self-Attn + SwiGLU + LMHead)]\n"
        f"  L3 weight_plan={len(art.weight_plan)} fused entries | RV64GC compile={t_gc:.1f}ms ({abi_gc['elf_bytes']/1024:.1f}KB ELF) | "
        f"qemu-riscv64 exec={t_qemu:.1f}ms\n"
        f"  Parity vs Frontend: CosSim={cos:.6f}, MaxAbsDiff={diff:.2e} | argmax match={bool(np.array_equal(logits_rv.argmax(-1), logits_ref_np.argmax(-1)))}\n"
        f"  RV64GCV (RVV 1.0) Vector Codegen: {abi_gcv['rvv_vector_insn_count']} RVV instructions emitted! Sample: {abi_gcv['rvv_sample_insns'][:3]}"
    )
    assert cos > 0.999999 and diff < 1e-4
    assert np.array_equal(logits_rv.argmax(-1), logits_ref_np.argmax(-1))
    assert abi_gcv["rvv_vector_insn_count"] > 0
    return cos, diff, abi_gcv["rvv_vector_insn_count"]


def run_grouped_moe_riscv(work_dir: Path) -> tuple[float, float, int]:
    """Workload 2: RMSNorm + 3D GroupedExpertSwiGLU MoE executed on RISC-V 64-bit QEMU!"""
    from aether.dtype import DType, DeviceRef
    from aether.graph import TensorType
    from aether.interpreter import AetherInterpreter, RefTensor
    from aether.nn import GroupedExpertSwiGLU, Module, RMSNorm

    class RMSNormMoE(Module):
        def __init__(self, num_e: int, h: int, inter: int, dev: DeviceRef):
            self.norm = RMSNorm(h, "moe.norm.w", eps=1e-6, dtype=DType.f32, device=dev)
            self.experts = GroupedExpertSwiGLU(
                num_e, h, inter, "moe.gate_up", "moe.down", dtype=DType.f32, transposed_weights=True, device=dev
            )

        def forward(self, x, offs):
            return self.experts(self.norm(x), offs)

    dev = DeviceRef.NPU(0)
    num_e, h, inter, m_tot = 4, 32, 24, 10
    cm = RMSNormMoE(num_e, h, inter, dev).compile(
        TensorType(DType.f32, ["M", h], device=dev),
        TensorType(DType.i32, [num_e + 1], device=dev),
        name="grouped_moe_rv",
    )
    bc_path = work_dir / "grouped_moe_rv.aetherbc"
    art = cm.export_aetherbc(bc_path, opt_pipeline=True)
    wp_path = work_dir / "grouped_moe_rv.weights_plan.json"
    wp_path.write_text(json.dumps(list(art.weight_plan), indent=2), encoding="utf-8")

    abi_gc = compile_aetherbc_to_riscv(bc_path, work_dir / "rv_moe", arch="rv64gc")
    abi_gcv = compile_aetherbc_to_riscv(bc_path, work_dir / "rv_moe", arch="rv64gcv", vlen_bits=256)

    rng = np.random.default_rng(2026)
    raw_weights = {
        "moe.norm.w": (rng.standard_normal((h,)) * 0.5 + 1.0).astype(np.float32),
        "moe.gate_up": (rng.standard_normal((num_e, 2 * inter, h)) * 0.2).astype(np.float32),
        "moe.down": (rng.standard_normal((num_e, h, inter)) * 0.2).astype(np.float32),
    }
    x_np = rng.standard_normal((m_tot, h)).astype(np.float32)
    offs_np = np.array([0, 3, 3, 7, 10], dtype=np.int32)

    (y_rv,) = run_riscv_elf(
        abi_gc["runtime_abi_path"], [x_np, offs_np], raw_weights, [(m_tot, h)], weights_plan_path=wp_path
    )
    (y_ref,) = AetherInterpreter(
        cm.ir, weights={k: RefTensor(v.reshape(-1).tolist(), v.shape) for k, v in raw_weights.items()}
    ).execute(
        RefTensor(x_np.reshape(-1).tolist(), x_np.shape),
        RefTensor(offs_np.astype(np.float32).tolist(), offs_np.shape),
    )
    cos, diff = _cos_and_diff(y_rv, np.array(y_ref.data, dtype=np.float32).reshape(m_tot, h))
    print(
        f"[RISC-V #2: RMSNorm + 3D GroupedExpertSwiGLU MoE (empty expert #1)]\n"
        f"  Parity on qemu-riscv64: CosSim={cos:.6f}, MaxAbsDiff={diff:.2e} | RV64GCV RVV insns={abi_gcv['rvv_vector_insn_count']}"
    )
    assert cos > 0.999999 and diff < 1e-4 and abi_gcv["rvv_vector_insn_count"] > 0
    return cos, diff, abi_gcv["rvv_vector_insn_count"]


def run_ue8m0_quant_riscv(work_dir: Path) -> tuple[float, float, int]:
    """Workload 3: RMSNorm + Quant-Transpose-Folded UE8M0 Linear executed on RISC-V 64-bit QEMU!"""
    from aether.dtype import DType, DeviceRef
    from aether.graph import Graph, TensorType, Weight, ops
    from aether.interpreter import AetherInterpreter, RefTensor
    from aether.nn import CompiledModel

    dev = DeviceRef.NPU(0)
    m_tot, in_f, out_f = 6, 32, 24
    with Graph("ue8m0_quant_rv", [TensorType(DType.f32, ["M", in_f], device=dev)]) as g:
        ops.assume_ge("M", 1)
        x = ops.rms_norm(g.inputs[0], ops.constant_external(Weight("norm.w", DType.f32, (in_f,), device=dev)), eps=1e-6)
        qw = ops.constant_external(Weight("proj.qw", DType.i8, (out_f, in_f), device=dev))
        sc = ops.constant_external(Weight("proj.sc", DType.fp8_e8m0fnu, (out_f // 8, in_f // 16), device=dev))
        w_deq = ops.quant_dequantize(qw, sc, None, scheme="fp8_ue8m0", bits=8, group_shape=[8, 16], out_shape=(out_f, in_f), out_dtype=DType.f32)
        g.output(ops.matmul(x, ops.transpose(w_deq, [1, 0])))
    cm = CompiledModel(g.build_ir(run_pipeline=True))

    bc_path = work_dir / "ue8m0_quant_rv.aetherbc"
    art = cm.export_aetherbc(bc_path, opt_pipeline=True)
    wp_path = work_dir / "ue8m0_quant_rv.weights_plan.json"
    wp_path.write_text(json.dumps(list(art.weight_plan), indent=2), encoding="utf-8")

    abi_gc = compile_aetherbc_to_riscv(bc_path, work_dir / "rv_ue8m0", arch="rv64gc")
    abi_gcv = compile_aetherbc_to_riscv(bc_path, work_dir / "rv_ue8m0", arch="rv64gcv", vlen_bits=256)

    rng = np.random.default_rng(7)
    raw_weights = {
        "norm.w": (rng.standard_normal((in_f,)) * 0.5 + 1.0).astype(np.float32),
        "proj.qw": rng.integers(-60, 60, size=(out_f, in_f), dtype=np.int8),
        "proj.sc": rng.integers(123, 128, size=(out_f // 8, in_f // 16), dtype=np.uint8),
    }
    x_np = rng.standard_normal((m_tot, in_f)).astype(np.float32)

    (y_rv,) = run_riscv_elf(
        abi_gc["runtime_abi_path"], [x_np], raw_weights, [(m_tot, out_f)], weights_plan_path=wp_path
    )
    (y_ref,) = AetherInterpreter(
        cm.ir, weights={k: RefTensor(v.astype(np.float32).reshape(-1).tolist(), v.shape) for k, v in raw_weights.items()}
    ).execute(RefTensor(x_np.reshape(-1).tolist(), x_np.shape))
    cos, diff = _cos_and_diff(y_rv, np.array(y_ref.data, dtype=np.float32).reshape(m_tot, out_f))
    print(
        f"[RISC-V #3: RMSNorm + Quant-Transpose-Folded UE8M0 Linear (IEEE-754 bitcast on RV64)]\n"
        f"  Parity on qemu-riscv64: CosSim={cos:.6f}, MaxAbsDiff={diff:.2e} | RV64GCV RVV insns={abi_gcv['rvv_vector_insn_count']}"
    )
    assert cos > 0.999999 and diff < 1e-4 and abi_gcv["rvv_vector_insn_count"] > 0
    return cos, diff, abi_gcv["rvv_vector_insn_count"]




def run_tiled_matmul_riscv(work_dir: Path) -> tuple[float, float, int, int]:
    """RISC-V #4: 2-Layer MLP with --aether-linalg-tile=tile-sizes=16,16,16 (L1/SRAM blocking)."""
    from aether.dtype import DType, DeviceRef
    from aether.graph import Graph, TensorType, Weight, ops
    from aether.nn import CompiledModel
    dev = DeviceRef.CPU(0)
    with Graph("tiled_mlp_rv64", [TensorType(DType.f32, [24, 48], device=dev)]) as g:
        x = g.inputs[0]
        w1 = g.add_weight(Weight("w1", DType.f32, [48, 40], device=dev))
        w2 = g.add_weight(Weight("w2", DType.f32, [40, 20], device=dev))
        y = ops.matmul(ops.silu(ops.matmul(x, w1)), w2)
        g.output(y)
    cm = CompiledModel(g.build_ir(run_pipeline=True))
    bc_path = work_dir / "tiled_mlp_rv.aetherbc"
    cm.export_aetherbc(bc_path, opt_pipeline=True)

    abi_untiled = compile_aetherbc_to_riscv(bc_path, work_dir / "rv_untiled", arch="rv64gc")
    abi_tiled_gc = compile_aetherbc_to_riscv(bc_path, work_dir / "rv_tiled_gc", arch="rv64gc", tile_sizes=(16, 16, 16))
    abi_tiled_gcv = compile_aetherbc_to_riscv(bc_path, work_dir / "rv_tiled_gcv", arch="rv64gcv", vlen_bits=256, tile_sizes=(16, 16, 16))

    rng = np.random.default_rng(11)
    x_np = (rng.standard_normal((24, 48)) * 0.5).astype(np.float32)
    w1_np = (rng.standard_normal((48, 40)) * 0.2).astype(np.float32)
    w2_np = (rng.standard_normal((40, 20)) * 0.2).astype(np.float32)

    (y_untiled,) = run_riscv_elf(abi_untiled["runtime_abi_path"], [x_np], {"w1": w1_np, "w2": w2_np}, [(24, 20)])
    (y_tiled,) = run_riscv_elf(abi_tiled_gc["runtime_abi_path"], [x_np], {"w1": w1_np, "w2": w2_np}, [(24, 20)])
    h = x_np @ w1_np
    y_ref = (h / (1.0 + np.exp(-h))) @ w2_np
    cos, diff = _cos_and_diff(y_tiled, y_ref)
    diff_vs_untiled = float(np.max(np.abs(y_tiled - y_untiled)))
    print(
        f"[RISC-V #4: Linalg-Tiled MLP (--aether-linalg-tile=16,16,16 -> {abi_tiled_gc['scf_for_loop_count']} scf.for loops)]\n"
        f"  ELF={abi_tiled_gc['elf_bytes'] / 1024:.1f} KB | Parity on qemu-riscv64: CosSim={cos:.6f}, "
        f"MaxAbsDiff={diff:.2e} (vs untiled={diff_vs_untiled:.2e}) | RV64GCV RVV insns={abi_tiled_gcv['rvv_vector_insn_count']}"
    )
    assert cos > 0.999999 and diff < 1e-4 and abi_tiled_gc["scf_for_loop_count"] == 6
    return cos, diff, abi_tiled_gc["scf_for_loop_count"], abi_tiled_gcv["rvv_vector_insn_count"]


def run_control_flow_riscv(work_dir: Path) -> tuple[float, float, int]:
    """RISC-V #5: Structured Control Flow (aether.cond -> scf.if & aether.while -> scf.while)."""
    from aether.dtype import DType, DeviceRef
    from aether.graph import Graph, TensorType, Weight, ops
    from aether.nn import CompiledModel
    dev = DeviceRef.CPU(0)
    with Graph(
        "rv64_cond_demo",
        [TensorType(DType.bool, [], device=dev), TensorType(DType.f32, [2, 8], device=dev)],
    ) as gc:
        pred, x = gc.inputs[0], gc.inputs[1]
        (y,) = ops.cond(pred, then_fn=lambda: ops.silu(x), else_fn=lambda: ops.relu(x))
        gc.output(y)
    cm_c = CompiledModel(gc.build_ir(run_pipeline=True))
    bc_c = work_dir / "cf_cond_rv.aetherbc"
    cm_c.export_aetherbc(bc_c, opt_pipeline=True)
    abi_c_gc = compile_aetherbc_to_riscv(bc_c, work_dir / "rv_cond_gc", arch="rv64gc")
    abi_c_gcv = compile_aetherbc_to_riscv(bc_c, work_dir / "rv_cond_gcv", arch="rv64gcv", vlen_bits=256)

    x_np = np.linspace(-2.0, 2.0, 16, dtype=np.float32).reshape(2, 8)
    (y_t,) = run_riscv_elf(abi_c_gc["runtime_abi_path"], [np.array(1, dtype=np.uint8), x_np], {}, [(2, 8)])
    (y_f,) = run_riscv_elf(abi_c_gc["runtime_abi_path"], [np.array(0, dtype=np.uint8), x_np], {}, [(2, 8)])
    diff_cond = max(
        float(np.max(np.abs(y_t - (x_np / (1.0 + np.exp(-x_np)))))),
        float(np.max(np.abs(y_f - np.maximum(x_np, 0.0)))),
    )

    with Graph(
        "rv64_while_demo",
        [
            TensorType(DType.f32, [2, 8], device=dev),
            TensorType(DType.f32, [2, 8], device=dev),
            TensorType(DType.i32, [], device=dev),
            TensorType(DType.i32, [], device=dev),
        ],
    ) as gw:
        init_acc, delta, steps, one = gw.inputs[0], gw.inputs[1], gw.inputs[2], gw.inputs[3]
        final_acc, final_steps = ops.while_loop(
            [init_acc, steps],
            cond_fn=lambda a, s: ops.cast(s, DType.bool),
            body_fn=lambda a, s: (ops.add(a, delta), ops.sub(s, one)),
        )
        gw.output(final_acc, final_steps)
    cm_w = CompiledModel(gw.build_ir(run_pipeline=True))
    bc_w = work_dir / "cf_while_rv.aetherbc"
    cm_w.export_aetherbc(bc_w, opt_pipeline=True)
    abi_w_gc = compile_aetherbc_to_riscv(bc_w, work_dir / "rv_while_gc", arch="rv64gc")
    abi_w_gcv = compile_aetherbc_to_riscv(bc_w, work_dir / "rv_while_gcv", arch="rv64gcv", vlen_bits=256)

    acc0 = np.ones((2, 8), dtype=np.float32) * 1.5
    delta_np = np.linspace(0.1, 1.6, 16, dtype=np.float32).reshape(2, 8)
    (acc_rv, rem_rv) = run_riscv_elf(
        abi_w_gc["runtime_abi_path"],
        [acc0, delta_np, np.array(5, dtype=np.int32), np.array(1, dtype=np.int32)],
        {},
        [(2, 8), ()],
    )
    diff_while = float(np.max(np.abs(acc_rv - (acc0 + 5 * delta_np))))
    total_rvv = abi_c_gcv["rvv_vector_insn_count"] + abi_w_gcv["rvv_vector_insn_count"]
    print(
        f"[RISC-V #5: Structured Control Flow (aether.cond -> scf.if & aether.while -> scf.while, 5 iters)]\n"
        f"  Cond MaxDiff={diff_cond:.2e} | While(5x) MaxDiff={diff_while:.2e} (rem={int(rem_rv)}) | "
        f"RV64GCV RVV insns={total_rvv} (cond={abi_c_gcv['rvv_vector_insn_count']}, while={abi_w_gcv['rvv_vector_insn_count']})"
    )
    assert diff_cond < 1e-5 and diff_while < 1e-5 and int(rem_rv) == 0 and total_rvv > 0
    return diff_cond, diff_while, total_rvv


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="aether_riscv_e2e_") as td:
        wd = Path(td)
        run_mini_transformer_riscv(wd)
        run_grouped_moe_riscv(wd)
        run_ue8m0_quant_riscv(wd)
        run_tiled_matmul_riscv(wd)
        run_control_flow_riscv(wd)
        print("\n=== ALL 5 RISC-V 64-BIT (RV64GC QEMU + RV64GCV RVV 1.0) E2E DEMOS PASSED ===")


if __name__ == "__main__":
    main()
