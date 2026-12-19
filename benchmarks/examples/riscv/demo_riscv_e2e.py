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
from pathlib import Path as _AetherBootPath
_AETHER_REPO = _AetherBootPath(__file__).resolve().parents[3]
for _p in (_AETHER_REPO, _AETHER_REPO / 'src/frontend/python', _AETHER_REPO / 'src/backends/riscv', _AETHER_REPO / 'benchmarks' / 'examples' / 'riscv', _AETHER_REPO / 'benchmarks' / 'npu', _AETHER_REPO / 'benchmarks' / 'riscv'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import tempfile
import time

import numpy as np

RV_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(RV_DIR))

from compile_riscv import compile_aetherbc_to_riscv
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




def _dense_causal_gqa_numpy(x, wq, wk, wv, wo, n_heads, n_kv, hd):
    t = x.shape[0]
    q = (x @ wq).reshape(t, n_heads, hd)
    k = (x @ wk).reshape(t, n_kv, hd)
    v = (x @ wv).reshape(t, n_kv, hd)
    rep = n_heads // n_kv
    k_rep = np.repeat(k, rep, axis=1)
    v_rep = np.repeat(v, rep, axis=1)
    scale = 1.0 / np.sqrt(float(hd))
    scores = np.einsum("thd,shd->hts", q, k_rep) * scale
    mask = np.triu(np.ones((t, t), dtype=bool), k=1)
    scores = np.where(mask[None, :, :], -1e30, scores)
    scores -= scores.max(axis=-1, keepdims=True)
    probs = np.exp(scores)
    probs /= probs.sum(axis=-1, keepdims=True)
    out = np.einsum("hts,shd->thd", probs, v_rep).reshape(t, n_heads * hd)
    return (out @ wo).astype(np.float32)


def run_paged_attention_continuous_batch_riscv(work_dir: Path) -> tuple[float, float, int]:
    """RISC-V #6: Multi-Step Continuous Batching + Speculative Rollback PagedGQAAttention on qemu-riscv64!"""
    from aether.dtype import DType, DeviceRef
    from aether.graph import BufferType, TensorType
    from aether.nn import PagedGQAAttention, PagedKVCacheBlockManager

    dev = DeviceRef.CPU(0)
    h, n_heads, n_kv, hd = 32, 4, 2, 8
    num_blocks, block_size, max_blks = 16, 4, 4

    attn = PagedGQAAttention(h, n_heads, n_kv, hd, "layer0.attn", dtype=DType.f32, device=dev)
    cm = attn.compile(
        TensorType(DType.f32, ["num_tokens", h], device=dev),
        BufferType(DType.f32, [num_blocks, block_size, n_kv, hd], device=dev),
        BufferType(DType.f32, [num_blocks, block_size, n_kv, hd], device=dev),
        TensorType(DType.i32, ["num_tokens"], device=dev),
        TensorType(DType.i32, ["num_seqs", max_blks], device=dev),
        TensorType(DType.i32, ["num_seqs"], device=dev),
        TensorType(DType.i32, ["num_seqs_p1"], device=dev),
        name="paged_gqa_rv64",
    )
    bc_path = work_dir / "paged_gqa_rv64.aetherbc"
    art = cm.export_aetherbc(bc_path, opt_pipeline=True)
    wp_path = work_dir / "paged_gqa_rv64.weights_plan.json"
    wp_path.write_text(json.dumps(list(art.weight_plan), indent=2), encoding="utf-8")

    abi_gc = compile_aetherbc_to_riscv(bc_path, work_dir / "rv_paged_gc", arch="rv64gc", fuse=True, dealloc_buffers=True)
    abi_gcv = compile_aetherbc_to_riscv(bc_path, work_dir / "rv_paged_gcv", arch="rv64gcv", vlen_bits=256, fuse=True, dealloc_buffers=True)

    rng = np.random.default_rng(123)
    wq = (rng.standard_normal((h, n_heads * hd)) * 0.25).astype(np.float32)
    wk = (rng.standard_normal((h, n_kv * hd)) * 0.25).astype(np.float32)
    wv = (rng.standard_normal((h, n_kv * hd)) * 0.25).astype(np.float32)
    wo = (rng.standard_normal((n_heads * hd, h)) * 0.25).astype(np.float32)
    raw_weights = {
        "layer0.attn.q_proj.weight": wq,
        "layer0.attn.k_proj.weight": wk,
        "layer0.attn.v_proj.weight": wv,
        "layer0.attn.o_proj.weight": wo,
    }

    seq0 = rng.standard_normal((7, h)).astype(np.float32)
    seq1 = rng.standard_normal((6, h)).astype(np.float32)
    ref0 = _dense_causal_gqa_numpy(seq0, wq, wk, wv, wo, n_heads, n_kv, hd)
    ref1 = _dense_causal_gqa_numpy(seq1, wq, wk, wv, wo, n_heads, n_kv, hd)

    mgr = PagedKVCacheBlockManager(num_blocks=num_blocks, block_size=block_size)
    k_pool = np.zeros((num_blocks, block_size, n_kv, hd), dtype=np.float32)
    v_pool = np.zeros((num_blocks, block_size, n_kv, hd), dtype=np.float32)

    def _rv_step(x_in: np.ndarray, spec: list[tuple[int, int]]) -> np.ndarray:
        meta = mgr.build_batch_metadata(spec, max_blocks_per_seq=max_blks)
        (out,) = run_riscv_elf(
            abi_gc["runtime_abi_path"],
            [
                x_in,
                k_pool,  # Mutated IN-PLACE across QEMU invocations!
                v_pool,  # Mutated IN-PLACE across QEMU invocations!
                np.array(meta["slot_mapping"], dtype=np.int32),
                np.array(meta["block_tables"], dtype=np.int32),
                np.array(meta["context_lens"], dtype=np.int32),
                np.array(meta["cu_seqlens_q"], dtype=np.int32),
            ],
            raw_weights,
            [(x_in.shape[0], h)],
            weights_plan_path=wp_path,
        )
        return out

    # Step 1: Seq 0 Prefill (5 tokens)
    out1 = _rv_step(seq0[:5], [(0, 5)])
    # Step 2: Mixed Continuous Batch: Seq 0 Speculative Verify (2 draft toks, 2nd bogus) + Seq 1 Prefill (6 toks)
    bogus = rng.standard_normal((1, h)).astype(np.float32)
    out2 = _rv_step(np.concatenate([seq0[5:6], bogus, seq1], axis=0), [(0, 2), (1, 6)])
    # Step 3: Reject Seq 0's bogus 2nd draft token -> zero-copy rollback ctx_len 7 -> 6 & recycle block
    mgr.rollback(seq_id=0, new_context_len=6)
    # Step 4: Decode final token for Seq 0 after rollback!
    out3 = _rv_step(seq0[6:7], [(0, 1)])

    actual_all = np.concatenate([out1, out2[:1], out3, out2[2:]], axis=0)
    gold_all = np.concatenate([ref0, ref1], axis=0)
    cos, diff = _cos_and_diff(actual_all, gold_all)
    print(
        f"[RISC-V #6: Multi-Step Continuous-Batch + Speculative Rollback PagedGQAAttention]\n"
        f"  ELF={abi_gc['elf_bytes'] / 1024:.1f} KB (mutable memref KV pools={abi_gc['buffer_arg_indices']}) | "
        f"Parity on qemu-riscv64: CosSim={cos:.6f}, MaxAbsDiff={diff:.2e} | RV64GCV RVV insns={abi_gcv['rvv_vector_insn_count']}"
    )
    assert cos > 0.999999 and diff < 1e-4 and abi_gcv["rvv_vector_insn_count"] > 20
    return cos, diff, abi_gcv["rvv_vector_insn_count"]


def run_fusion_tiling_dealloc_benchmark_riscv(work_dir: Path) -> dict:
    """RISC-V #7: Baseline vs Fused + Tiled(16,16,16) + Buffer-Dealloc Arena Peak Memory Benchmark on qemu-riscv64!"""
    from aether.dtype import DType, DeviceRef
    from aether.graph import Graph, TensorType, Weight, ops
    from aether.nn import CompiledModel

    dev = DeviceRef.CPU(0)
    m, h, inter = 32, 64, 128
    with Graph("swiglu_ffn_bench", [TensorType(DType.f32, [m, h], device=dev)]) as g:
        x = g.inputs[0]
        w_gate = g.add_weight(Weight("w_gate", DType.f32, [h, inter], device=dev))
        w_up = g.add_weight(Weight("w_up", DType.f32, [h, inter], device=dev))
        w_down = g.add_weight(Weight("w_down", DType.f32, [inter, h], device=dev))
        # Multi-stage elementwise chain (silu -> scale -> mul) + residual add after down_proj!
        gate = ops.scale(ops.silu(ops.matmul(x, w_gate)), 0.5)
        up = ops.matmul(x, w_up)
        fused_act = ops.mul(gate, up)
        y = ops.add(ops.matmul(fused_act, w_down), x)
        g.output(y)

    cm = CompiledModel(g.build_ir(run_pipeline=True))
    bc_path = work_dir / "swiglu_ffn_bench.aetherbc"
    art = cm.export_aetherbc(bc_path, opt_pipeline=True)
    wp_path = work_dir / "swiglu_ffn_bench.weights_plan.json"
    wp_path.write_text(json.dumps(list(art.weight_plan), indent=2), encoding="utf-8")

    abi_base = compile_aetherbc_to_riscv(
        bc_path, work_dir / "bench_base_gc", arch="rv64gc", fuse=False, tile_sizes=None, dealloc_buffers=False
    )
    abi_opt = compile_aetherbc_to_riscv(
        bc_path, work_dir / "bench_opt_gc", arch="rv64gc", fuse=True, tile_sizes=(16, 16, 16), dealloc_buffers=True
    )
    abi_opt_rvv = compile_aetherbc_to_riscv(
        bc_path, work_dir / "bench_opt_gcv", arch="rv64gcv", vlen_bits=256, fuse=True, tile_sizes=(16, 16, 16), dealloc_buffers=True
    )

    rng = np.random.default_rng(99)
    x_np = (rng.standard_normal((m, h)) * 0.4).astype(np.float32)
    weights = {
        "w_gate": (rng.standard_normal((h, inter)) * 0.2).astype(np.float32),
        "w_up": (rng.standard_normal((h, inter)) * 0.2).astype(np.float32),
        "w_down": (rng.standard_normal((inter, h)) * 0.2).astype(np.float32),
    }

    tel_base: dict[str, int] = {}
    tel_opt: dict[str, int] = {}
    (y_base,) = run_riscv_elf(abi_base["runtime_abi_path"], [x_np], weights, [(m, h)], weights_plan_path=wp_path, telemetry_out=tel_base)
    (y_opt,) = run_riscv_elf(abi_opt["runtime_abi_path"], [x_np], weights, [(m, h)], weights_plan_path=wp_path, telemetry_out=tel_opt)

    g_ref = x_np @ weights["w_gate"]
    g_ref = 0.5 * (g_ref / (1.0 + np.exp(-g_ref)))
    y_ref = (g_ref * (x_np @ weights["w_up"])) @ weights["w_down"] + x_np
    cos, diff = _cos_and_diff(y_opt, y_ref)
    diff_base_opt = float(np.max(np.abs(y_opt - y_base)))

    peak_saved_pct = 100.0 * (1.0 - tel_opt["peak_bytes"] / max(1, tel_base["peak_bytes"]))
    arena_saved_pct = 100.0 * (1.0 - tel_opt["arena_hwm_bytes"] / max(1, tel_base["arena_hwm_bytes"]))
    print(
        f"[RISC-V #7: Fusion + Tiling(16x16x16) + Buffer-Dealloc Peak Memory Benchmark]\n"
        f"  Linalg Generic Kernels: {abi_base['linalg_generic_count']} -> {abi_opt['linalg_generic_count']} | "
        f"scf.for Tiling Loops: {abi_base['scf_for_loop_count']} -> {abi_opt['scf_for_loop_count']}\n"
        f"  QEMU Peak Live Heap: {tel_base['peak_bytes'] / 1024:.1f} KB -> {tel_opt['peak_bytes'] / 1024:.1f} KB (-{peak_saved_pct:.1f}%) | "
        f"Arena HWM: {tel_base['arena_hwm_bytes'] / 1024:.1f} KB -> {tel_opt['arena_hwm_bytes'] / 1024:.1f} KB (-{arena_saved_pct:.1f}%) | "
        f"frees={tel_opt['free_count']}\n"
        f"  Parity: CosSim={cos:.6f}, MaxAbsDiff={diff:.2e} (vs base={diff_base_opt:.2e}) | RV64GCV RVV insns={abi_opt_rvv['rvv_vector_insn_count']}"
    )
    assert cos > 0.999999 and diff < 1e-4
    assert abi_opt["linalg_generic_count"] < abi_base["linalg_generic_count"]
    assert abi_opt["scf_for_loop_count"] == 6  # L3 fused 3->2 matmuls * 3 loops
    assert tel_opt["free_count"] > 0
    assert tel_opt["peak_bytes"] < tel_base["peak_bytes"]
    assert tel_opt["arena_hwm_bytes"] < tel_base["arena_hwm_bytes"]
    return {
        "cos": cos,
        "diff": diff,
        "base_generics": abi_base["linalg_generic_count"],
        "opt_generics": abi_opt["linalg_generic_count"],
        "base_peak": tel_base["peak_bytes"],
        "opt_peak": tel_opt["peak_bytes"],
        "base_hwm": tel_base["arena_hwm_bytes"],
        "opt_hwm": tel_opt["arena_hwm_bytes"],
        "opt_frees": tel_opt["free_count"],
        "rvv_insns": abi_opt_rvv["rvv_vector_insn_count"],
    }




def run_static_workspace_zero_malloc_riscv(work_dir: Path) -> dict:
    """RISC-V #8: Hardware-Agnostic TargetProfile + Static Memory Plan (0 model malloc/free on qemu-riscv64)
    + Same `.aetherbc` compiled for future `generic-npu-sram256k` SRAM target!"""
    import re
    import subprocess
    from aether.dtype import DType, DeviceRef
    from aether.graph import Graph, TensorType, Weight, ops
    from aether.nn import CompiledModel
    from compile_riscv import _find_aether_opt, _find_tool

    dev = DeviceRef.CPU(0)
    m, d = 32, 64
    with Graph("deep_mlp_static_plan", [TensorType(DType.f32, [m, d], device=dev)]) as g:
        h = g.inputs[0]
        for layer in range(4):
            w = g.add_weight(Weight(f"l{layer}.w", DType.f32, [d, d], device=dev))
            h = ops.silu(ops.matmul(h, w))
        g.output(h)

    cm = CompiledModel(g.build_ir(run_pipeline=True))
    bc_path = work_dir / "deep_mlp_static.aetherbc"
    cm.export_aetherbc(bc_path, opt_pipeline=True)

    # A) Dynamic baseline (no static workspace plan)
    abi_dyn = compile_aetherbc_to_riscv(
        bc_path, work_dir / "ws_dyn_gc", arch="rv64gc", fuse=True, tile_sizes=None, static_plan=False
    )
    # B) Static Memory Plan + TargetProfile("rv64gcv-v256") -> ZERO model malloc/free!
    abi_stat = compile_aetherbc_to_riscv(
        bc_path, work_dir / "ws_stat_gc", arch="rv64gc", fuse=True, target_profile="rv64gcv-v256", static_plan=True
    )
    abi_stat_rvv = compile_aetherbc_to_riscv(
        bc_path, work_dir / "ws_stat_gcv", arch="rv64gcv", vlen_bits=256, fuse=True, target_profile="rv64gcv-v256", static_plan=True
    )

    # C) Future Unknown NPU Dry-Run: EXACT SAME `.aetherbc` scheduled for `generic-npu-sram256k`!
    aether_opt = _find_aether_opt()
    mlir_opt = _find_tool("mlir-opt")
    npu_linalg = subprocess.check_output(
        [aether_opt, str(bc_path), "--aether-to-linalg", "--aether-linalg-fuse", "--aether-linalg-tile=target=generic-npu-sram256k"],
        text=True,
    )
    npu_buf_path = work_dir / "npu_buf.mlir"
    npu_linalg_path = work_dir / "npu_linalg.mlir"
    npu_linalg_path.write_text(npu_linalg, encoding="utf-8")
    subprocess.run(
        [
            mlir_opt,
            str(npu_linalg_path),
            "--one-shot-bufferize=bufferize-function-boundaries function-boundary-type-conversion=identity-layout-map allow-return-allocs-from-loops=true",
            "--buffer-results-to-out-params=hoist-static-allocs=false",
            "-o",
            str(npu_buf_path),
        ],
        check=True,
    )
    npu_planned = subprocess.check_output(
        [aether_opt, str(npu_buf_path), "--aether-static-memory-plan=target=generic-npu-sram256k"],
        text=True,
    )
    npu_tile_m = re.search(r"aether\.tile_sizes\s*=\s*array<i64:\s*([^>]+)>", npu_linalg)
    npu_ws_m = re.search(r"aether\.workspace_bytes\s*=\s*(\d+)", npu_planned)
    npu_unp_m = re.search(r"aether\.workspace_unplanned_bytes\s*=\s*(\d+)", npu_planned)
    npu_align_m = re.search(r"aether\.workspace_alignment\s*=\s*(\d+)", npu_planned)
    npu_fits_m = re.search(r"aether\.workspace_fits_sram\s*=\s*(true|false)", npu_planned)

    rng = np.random.default_rng(2026)
    x_np = (rng.standard_normal((m, d)) * 0.4).astype(np.float32)
    weights = {f"l{i}.w": (rng.standard_normal((d, d)) * 0.2).astype(np.float32) for i in range(4)}

    tel_dyn: dict[str, int] = {}
    tel_stat: dict[str, int] = {}
    (y_dyn,) = run_riscv_elf(abi_dyn["runtime_abi_path"], [x_np], weights, [(m, d)], telemetry_out=tel_dyn)
    (y_stat,) = run_riscv_elf(abi_stat["runtime_abi_path"], [x_np], weights, [(m, d)], telemetry_out=tel_stat)

    h_ref = x_np.copy()
    for i in range(4):
        h_ref = h_ref @ weights[f"l{i}.w"]
        h_ref = h_ref / (1.0 + np.exp(-h_ref))
    cos, diff = _cos_and_diff(y_stat, h_ref)
    diff_vs_dyn = float(np.max(np.abs(y_stat - y_dyn)))

    reuse_pct = 100.0 * (1.0 - abi_stat["workspace_bytes"] / max(1, abi_stat["workspace_unplanned_bytes"]))
    print(
        f"[RISC-V #8: TargetProfile + Static Memory Plan (0 Model malloc/free on qemu-riscv64)]\n"
        f"  Dynamic Baseline: model_allocs={tel_dyn['model_alloc_count']}, model_peak={tel_dyn['model_peak_bytes'] / 1024:.1f} KB\n"
        f"  Static Plan (rv64gcv-v256): model_allocs={tel_stat['model_alloc_count']}, model_peak={tel_stat['model_peak_bytes']} B | "
        f".bss workspace={abi_stat['workspace_bytes'] / 1024:.1f} KB vs unplanned={abi_stat['workspace_unplanned_bytes'] / 1024:.1f} KB (-{reuse_pct:.1f}% reuse, {abi_stat['workspace_num_buffers']} bufs, 0 dynamic allocs)\n"
        f"  Future NPU Target (generic-npu-sram256k): derived tiles=[{npu_tile_m.group(1) if npu_tile_m else '?'}], "
        f"align={npu_align_m.group(1) if npu_align_m else '?'}B, SRAM workspace={int(npu_ws_m.group(1)) / 1024:.1f} KB / 256 KB (fits_sram={npu_fits_m.group(1) if npu_fits_m else '?'}, 0 dynamic allocs)\n"
        f"  Parity on qemu-riscv64: CosSim={cos:.6f}, MaxAbsDiff={diff:.2e} (vs dyn={diff_vs_dyn:.2e}) | RV64GCV RVV insns={abi_stat_rvv['rvv_vector_insn_count']}"
    )

    assert cos > 0.999999 and diff < 1e-4
    assert tel_dyn["model_alloc_count"] > 0
    assert tel_stat["model_alloc_count"] == 0 and tel_stat["model_peak_bytes"] == 0
    assert abi_stat["remaining_dynamic_allocs"] == 0
    assert abi_stat["workspace_bytes"] < abi_stat["workspace_unplanned_bytes"]
    assert npu_planned.count("memref.alloc") == 0
    assert npu_fits_m and npu_fits_m.group(1) == "true"
    assert int(npu_align_m.group(1)) == 128
    assert int(npu_ws_m.group(1)) < int(npu_unp_m.group(1))
    assert abi_stat_rvv["rvv_vector_insn_count"] >= 30
    return {
        "cos": cos,
        "diff": diff,
        "dyn_model_allocs": tel_dyn["model_alloc_count"],
        "stat_model_allocs": tel_stat["model_alloc_count"],
        "ws_bytes": abi_stat["workspace_bytes"],
        "unplanned_bytes": abi_stat["workspace_unplanned_bytes"],
        "npu_ws_bytes": int(npu_ws_m.group(1)),
        "npu_tiles": npu_tile_m.group(1),
        "rvv_insns": abi_stat_rvv["rvv_vector_insn_count"],
    }


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="aether_riscv_e2e_") as td:
        wd = Path(td)
        run_mini_transformer_riscv(wd)
        run_grouped_moe_riscv(wd)
        run_ue8m0_quant_riscv(wd)
        run_tiled_matmul_riscv(wd)
        run_control_flow_riscv(wd)
        run_paged_attention_continuous_batch_riscv(wd)
        run_fusion_tiling_dealloc_benchmark_riscv(wd)
        run_static_workspace_zero_malloc_riscv(wd)
        print("\n=== ALL 8 RISC-V 64-BIT (RV64GC QEMU + RV64GCV RVV 1.0) E2E DEMOS PASSED ===")


if __name__ == "__main__":
    main()
