#!/usr/bin/env python3
"""End-to-End Decoupled Handoff Demo:
  Phase 1 (Frontend) : Build models -> `--aether-opt-pipeline` -> export `.aetherbc` + `weights_plan.json`
  Phase 2 (Midend)   : Consume ONLY `.aetherbc` -> `AetherToLinalg` -> MLIR-19 LLVM -> `lib*.so` (x86_64 machine code)
  Phase 3 (Runtime)  : Pure `ctypes + numpy` loads `lib*.so` + `weights_plan.json` -> verify bit-level parity vs Frontend!
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
from pathlib import Path as _AetherBootPath
_AETHER_REPO = _AetherBootPath(__file__).resolve().parents[3]
for _p in (_AETHER_REPO, _AETHER_REPO / 'src/frontend/python', _AETHER_REPO / 'src/backends/x86', _AETHER_REPO / 'benchmarks' / 'examples' / 'riscv', _AETHER_REPO / 'benchmarks' / 'npu', _AETHER_REPO / 'benchmarks' / 'riscv'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import tempfile
import time

import numpy as np

DEMO_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(DEMO_DIR))

from compile_x86 import compile_aetherbc_to_so
from run_so_runtime import StandaloneAetherSoRuntime


def _cos_and_maxdiff(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    cos = float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-12))
    return cos, float(np.max(np.abs(af - bf)))


def run_grouped_moe_handoff(work_dir: Path) -> tuple[float, float]:
    """Workload A: RMSNorm + 3D Fused-Expert `GroupedExpertSwiGLU` (`aether.grouped_matmul` + 3D `#transpose_0_2_1`)."""
    from aether.dtype import DType, DeviceRef
    from aether.graph import TensorType
    from aether.interpreter import AetherInterpreter, RefTensor
    from aether.nn import GroupedExpertSwiGLU, Module, RMSNorm

    class RMSNormGroupedMoE(Module):
        def __init__(self, num_e: int, h: int, inter: int, dev: DeviceRef):
            self.norm = RMSNorm(h, "moe.norm.weight", eps=1e-6, dtype=DType.f32, device=dev)
            self.experts = GroupedExpertSwiGLU(
                num_e, h, inter,
                "moe.experts.gate_up_proj",
                "moe.experts.down_proj",
                dtype=DType.f32,
                transposed_weights=True,
                device=dev,
            )

        def forward(self, routed_x, expert_offsets):
            return self.experts(self.norm(routed_x), expert_offsets)

    dev = DeviceRef.NPU(0)
    num_e, h, inter, m_tot = 4, 32, 24, 10
    cm = RMSNormGroupedMoE(num_e, h, inter, dev).compile(
        TensorType(DType.f32, ["M", h], device=dev),
        TensorType(DType.i32, [num_e + 1], device=dev),
        name="qwen4_grouped_moe_block",
    )

    # Phase 1: Frontend emits frozen `.aetherbc` + `weights_plan.json` (L3 folds 3D transposes!)
    bc_path = work_dir / "qwen4_grouped_moe_block.aetherbc"
    art = cm.export_aetherbc(bc_path, opt_pipeline=True)
    wp_path = work_dir / "qwen4_grouped_moe_block.weights_plan.json"
    wp_path.write_text(json.dumps(list(art.weight_plan), indent=2), encoding="utf-8")

    # Phase 2: Standalone Midend compiles ONLY `.aetherbc` -> native x86_64 `.so`
    t0 = time.perf_counter()
    abi = compile_aetherbc_to_so(bc_path, work_dir / "midend_moe")
    t_compile = (time.perf_counter() - t0) * 1000.0

    # Raw HuggingFace-layout [E, out, in] weights + skewed routing with EMPTY expert #1!
    rng = np.random.default_rng(2026)
    raw_weights = {
        "moe.norm.weight": rng.standard_normal((h,)).astype(np.float32) * 0.5 + 1.0,
        "moe.experts.gate_up_proj": rng.standard_normal((num_e, 2 * inter, h)).astype(np.float32) * 0.2,
        "moe.experts.down_proj": rng.standard_normal((num_e, h, inter)).astype(np.float32) * 0.2,
    }
    x_np = rng.standard_normal((m_tot, h)).astype(np.float32)
    offs_np = np.array([0, 3, 3, 7, 10], dtype=np.int32)  # expert 1 is empty!

    # Phase 3: Standalone ctypes+numpy Runtime executes native `.so` with offline-packed weights!
    rt = StandaloneAetherSoRuntime(
        Path(work_dir / "midend_moe" / "qwen4_grouped_moe_block.runtime_abi.json"),
        raw_weights,
        weights_plan_path=wp_path,
    )
    t1 = time.perf_counter()
    (y_native,) = rt.execute([x_np, offs_np], [(m_tot, h)])
    t_exec = (time.perf_counter() - t1) * 1000.0

    # Compare against Frontend reference interpreter on ORIGINAL unoptimized IR + raw weights
    (y_ref,) = AetherInterpreter(
        cm.ir,
        weights={k: RefTensor(v.reshape(-1).tolist(), v.shape) for k, v in raw_weights.items()},
    ).execute(
        RefTensor(x_np.reshape(-1).tolist(), x_np.shape),
        RefTensor(offs_np.astype(np.float32).tolist(), offs_np.shape),
    )
    y_ref_np = np.array(y_ref.data, dtype=np.float32).reshape(m_tot, h)
    cos, diff = _cos_and_maxdiff(y_native, y_ref_np)
    print(
        f"[HANDOFF-A: RMSNorm + 3D GroupedExpertSwiGLU (.aetherbc -> LLVM x86_64 .so)]\n"
        f"  weight_plan={len(art.weight_plan)} entries | compile_to_so={t_compile:.1f} ms | "
        f"native_exec={t_exec:.3f} ms | CosSim={cos:.6f}, MaxAbsDiff={diff:.2e} | so={Path(abi['shared_library']).name}"
    )
    assert cos > 0.999999 and diff < 1e-4
    return cos, diff


def run_ue8m0_quant_handoff(work_dir: Path) -> tuple[float, float]:
    """Workload B: RMSNorm + Quantized 2D Block UE8M0 Linear (`fp8_ue8m0` IEEE-754 `bitcast(zext(e)<<23)` + quant-transpose fold!)."""
    from aether.dtype import DType, DeviceRef
    from aether.graph import Graph, TensorType, Weight, ops
    from aether.interpreter import AetherInterpreter, RefTensor

    dev = DeviceRef.NPU(0)
    m_tot, in_f, out_f = 6, 32, 24
    # Uses i8 qweight + !aether.fp8_e8m0fnu scale so standard LLVM CPU lowers with zero FP8 hardware ISA!
    with Graph("ds4_ue8m0_block", [TensorType(DType.f32, ["M", in_f], device=dev)]) as g:
        ops.assume_ge("M", 1)
        x = ops.rms_norm(
            g.inputs[0],
            ops.constant_external(Weight("norm.weight", DType.f32, (in_f,), device=dev)),
            eps=1e-6,
        )
        qw = ops.constant_external(Weight("proj.qweight", DType.i8, (out_f, in_f), device=dev))
        sc = ops.constant_external(Weight("proj.scale", DType.fp8_e8m0fnu, (out_f // 8, in_f // 16), device=dev))
        w_deq = ops.quant_dequantize(
            qw, sc, None,
            scheme="fp8_ue8m0", bits=8, group_shape=[8, 16],
            out_shape=(out_f, in_f), out_dtype=DType.f32,
        )
        y = ops.matmul(x, ops.transpose(w_deq, [1, 0]))
        g.output(y)

    from aether.nn import CompiledModel
    cm = CompiledModel(g.build_ir(run_pipeline=True))

    # Phase 1: L3 FoldQuantDequantizeTransposePattern folds transpose through quant.dequantize!
    bc_path = work_dir / "ds4_ue8m0_block.aetherbc"
    art = cm.export_aetherbc(bc_path, opt_pipeline=True)
    assert "aether.transpose" not in art.mlir_text
    assert len(art.weight_plan) == 2
    wp_path = work_dir / "ds4_ue8m0_block.weights_plan.json"
    wp_path.write_text(json.dumps(list(art.weight_plan), indent=2), encoding="utf-8")

    # Phase 2: Standalone Midend compiles ONLY `.aetherbc` -> native x86_64 `.so`
    t0 = time.perf_counter()
    abi = compile_aetherbc_to_so(bc_path, work_dir / "midend_ue8m0")
    t_compile = (time.perf_counter() - t0) * 1000.0

    rng = np.random.default_rng(7)
    raw_weights = {
        "norm.weight": rng.standard_normal((in_f,)).astype(np.float32) * 0.5 + 1.0,
        "proj.qweight": rng.integers(-60, 60, size=(out_f, in_f), dtype=np.int8),
        "proj.scale": rng.integers(123, 128, size=(out_f // 8, in_f // 16), dtype=np.uint8),
    }
    x_np = rng.standard_normal((m_tot, in_f)).astype(np.float32)

    # Phase 3: Execute native x86_64 `.so` with offline-packed weights (both qweight & UE8M0 scale transposed!)
    rt = StandaloneAetherSoRuntime(
        Path(work_dir / "midend_ue8m0" / "ds4_ue8m0_block.runtime_abi.json"),
        raw_weights,
        weights_plan_path=wp_path,
    )
    t1 = time.perf_counter()
    (y_native,) = rt.execute([x_np], [(m_tot, out_f)])
    t_exec = (time.perf_counter() - t1) * 1000.0

    (y_ref,) = AetherInterpreter(
        cm.ir,
        weights={k: RefTensor(v.astype(np.float32).reshape(-1).tolist(), v.shape) for k, v in raw_weights.items()},
    ).execute(RefTensor(x_np.reshape(-1).tolist(), x_np.shape))
    y_ref_np = np.array(y_ref.data, dtype=np.float32).reshape(m_tot, out_f)
    cos, diff = _cos_and_maxdiff(y_native, y_ref_np)
    print(
        f"[HANDOFF-B: RMSNorm + Quant-Transpose-Folded UE8M0 Linear (.aetherbc -> LLVM x86_64 .so)]\n"
        f"  weight_plan={len(art.weight_plan)} entries | compile_to_so={t_compile:.1f} ms | "
        f"native_exec={t_exec:.3f} ms | CosSim={cos:.6f}, MaxAbsDiff={diff:.2e} | so={Path(abi['shared_library']).name}"
    )
    assert cos > 0.999999 and diff < 1e-4
    return cos, diff


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="aether_midend_handoff_") as td:
        wd = Path(td)
        run_grouped_moe_handoff(wd)
        run_ue8m0_quant_handoff(wd)
        print("\n=== ALL STANDALONE MIDEND HANDOFF (.aetherbc -> LLVM x86_64 .so) DEMOS PASSED ===")


if __name__ == "__main__":
    main()
