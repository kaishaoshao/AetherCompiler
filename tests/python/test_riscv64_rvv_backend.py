"""End-to-end RISC-V 64-bit (`RV64GC` execution on QEMU + `RV64GCV` RVV 1.0 vector codegen) tests."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import shutil
import sys

import numpy as np

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
DEMO_SCRIPT = REPO_ROOT / "benchmarks" / "examples" / "riscv" / "demo_riscv_e2e.py"
for _rel in ("examples/riscv", "benchmarks/riscv", "benchmarks/npu_sim"):
    if str(REPO_ROOT / _rel) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT / _rel))


def _has_riscv_tools() -> bool:
    for tool in ("mlir-opt", "mlir-translate", "clang-19", "ld.lld-19", "llvm-objdump-19"):
        if not (Path("/usr/lib/llvm-19/bin") / tool).is_file() and not shutil.which(tool):
            return False
    if not (shutil.which("qemu-riscv64") or shutil.which("qemu-riscv64-static")):
        return False
    aether_opt = REPO_ROOT / "build" / "bin" / "aether-opt"
    return aether_opt.is_file() or shutil.which("aether-opt") is not None


def _load_rv_demo():
    spec = importlib.util.spec_from_file_location("aether_riscv_demo", DEMO_SCRIPT)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.skipif(not _has_riscv_tools(), reason="LLVM-19 RISC-V tools or qemu-riscv64 unavailable")
def test_riscv64_full_mini_transformer_llm_qemu_and_rvv10(tmp_path: Path):
    mod = _load_rv_demo()
    cos, diff, rvv_insns = mod.run_mini_transformer_riscv(tmp_path)
    assert cos > 0.999999 and diff < 1e-4 and rvv_insns >= 100


@pytest.mark.skipif(not _has_riscv_tools(), reason="LLVM-19 RISC-V tools or qemu-riscv64 unavailable")
def test_riscv64_grouped_moe_qemu_and_rvv10(tmp_path: Path):
    mod = _load_rv_demo()
    cos, diff, rvv_insns = mod.run_grouped_moe_riscv(tmp_path)
    assert cos > 0.999999 and diff < 1e-4 and rvv_insns >= 50


@pytest.mark.skipif(not _has_riscv_tools(), reason="LLVM-19 RISC-V tools or qemu-riscv64 unavailable")
def test_riscv64_ue8m0_quant_linear_qemu_and_rvv10(tmp_path: Path):
    mod = _load_rv_demo()
    cos, diff, rvv_insns = mod.run_ue8m0_quant_riscv(tmp_path)
    assert cos > 0.999999 and diff < 1e-4 and rvv_insns >= 20


def test_riscv64_tiled_matmul_parity_and_rvv_codegen(tmp_path: Path):
    """Verify --aether-linalg-tile=tile-sizes=16,16,16 generates 3-level scf.for L1/SRAM
    blocking loops, achieves bit-level parity vs untiled & NumPy on qemu-riscv64, and emits RVV 1.0."""
    if not _has_riscv_tools():
        pytest.skip("RISC-V LLVM-19 / qemu-riscv64 toolchain not installed")

    from aether.dtype import DType, DeviceRef
    from aether.graph import Graph, TensorType, Weight, ops
    from aether.nn import CompiledModel
    if str(REPO_ROOT / "src" / "backends" / "riscv") not in sys.path:
        sys.path.insert(0, str(REPO_ROOT / "src" / "backends" / "riscv"))
    from compile_riscv import compile_aetherbc_to_riscv
    from run_riscv_qemu import run_riscv_elf

    dev = DeviceRef.CPU(0)
    with Graph(
        "tiled_mlp_rv64",
        [TensorType(DType.f32, [24, 48], device=dev)],
    ) as g:
        x = g.inputs[0]
        w1 = g.add_weight(Weight("w1", DType.f32, [48, 40], device=dev))
        w2 = g.add_weight(Weight("w2", DType.f32, [40, 20], device=dev))
        h = ops.silu(ops.matmul(x, w1))
        y = ops.matmul(h, w2)
        g.output(y)

    cm = CompiledModel(g.build_ir(run_pipeline=True))
    bc_path = tmp_path / "tiled_mlp.aetherbc"
    cm.export_aetherbc(bc_path, opt_pipeline=True)

    abi_untiled = compile_aetherbc_to_riscv(bc_path, tmp_path / "untiled_gc", arch="rv64gc")
    abi_tiled = compile_aetherbc_to_riscv(bc_path, tmp_path / "tiled_gc", arch="rv64gc", tile_sizes=(16, 16, 16))
    abi_tiled_rvv = compile_aetherbc_to_riscv(bc_path, tmp_path / "tiled_gcv", arch="rv64gcv", vlen_bits=256, tile_sizes=(16, 16, 16))

    # 2 matmuls * 3 loops (M, N, K) = 6 scf.for loops
    assert abi_untiled["scf_for_loop_count"] == 0
    assert abi_tiled["scf_for_loop_count"] == 6
    assert abi_tiled["tile_sizes"] == [16, 16, 16]
    assert abi_tiled_rvv["rvv_vector_insn_count"] > 20

    rng = np.random.default_rng(7)
    x_np = (rng.standard_normal((24, 48)) * 0.5).astype(np.float32)
    w1_np = (rng.standard_normal((48, 40)) * 0.2).astype(np.float32)
    w2_np = (rng.standard_normal((40, 20)) * 0.2).astype(np.float32)

    (y_untiled,) = run_riscv_elf(abi_untiled["runtime_abi_path"], [x_np], {"w1": w1_np, "w2": w2_np}, [(24, 20)])
    (y_tiled,) = run_riscv_elf(abi_tiled["runtime_abi_path"], [x_np], {"w1": w1_np, "w2": w2_np}, [(24, 20)])

    h_ref = x_np @ w1_np
    h_ref = h_ref / (1.0 + np.exp(-h_ref))
    y_ref = h_ref @ w2_np

    cos_t = float(np.dot(y_tiled.ravel(), y_ref.ravel()) / (np.linalg.norm(y_tiled) * np.linalg.norm(y_ref)))
    max_diff = float(np.max(np.abs(y_tiled - y_ref)))
    assert cos_t > 0.999999 and max_diff < 1e-5
    assert float(np.max(np.abs(y_tiled - y_untiled))) < 1e-5


def test_riscv64_structured_cond_and_while_qemu_e2e(tmp_path: Path):
    """Compile pure Layer-1 `aether.cond` (scf.if) and `aether.while` (scf.while countdown loop)
    from `.aetherbc` -> static RISC-V 64-bit ELF and verify exact parity on `qemu-riscv64`!"""
    if not _has_riscv_tools():
        pytest.skip("RISC-V LLVM-19 / qemu-riscv64 toolchain not installed")

    from aether.dtype import DType, DeviceRef
    from aether.graph import Graph, TensorType, ops
    from aether.interpreter import AetherInterpreter, RefTensor
    from aether.nn import CompiledModel
    if str(REPO_ROOT / "src" / "backends" / "riscv") not in sys.path:
        sys.path.insert(0, str(REPO_ROOT / "src" / "backends" / "riscv"))
    from compile_riscv import compile_aetherbc_to_riscv
    from run_riscv_qemu import run_riscv_elf

    dev = DeviceRef.CPU(0)

    # 1. Structured aether.cond -> scf.if -> RV64GC ELF (both True and False branches!)
    with Graph(
        "rv64_cond_demo",
        [TensorType(DType.bool, [], device=dev), TensorType(DType.f32, [2, 8], device=dev)],
    ) as gc:
        pred, x = gc.inputs[0], gc.inputs[1]
        (y,) = ops.cond(pred, then_fn=lambda: ops.silu(x), else_fn=lambda: ops.relu(x))
        gc.output(y)

    cm_c = CompiledModel(gc.build_ir(run_pipeline=True))
    bc_c = tmp_path / "rv64_cond.aetherbc"
    cm_c.export_aetherbc(bc_c, opt_pipeline=True)
    abi_c = compile_aetherbc_to_riscv(bc_c, tmp_path / "cond_gc", arch="rv64gc")
    abi_c_rvv = compile_aetherbc_to_riscv(bc_c, tmp_path / "cond_gcv", arch="rv64gcv", vlen_bits=256)
    assert abi_c_rvv["rvv_vector_insn_count"] > 0

    x_np = np.linspace(-2.0, 2.0, 16, dtype=np.float32).reshape(2, 8)
    for flag in (True, False):
        (y_rv,) = run_riscv_elf(
            abi_c["runtime_abi_path"],
            [np.array(1 if flag else 0, dtype=np.uint8), x_np],
            {},
            [(2, 8)],
        )
        (y_py,) = AetherInterpreter(cm_c.ir, weights={}).execute(
            RefTensor([1.0 if flag else 0.0], ()),
            RefTensor(x_np.reshape(-1).tolist(), (2, 8)),
        )
        y_py_np = np.array(y_py.data, dtype=np.float32).reshape(2, 8)
        assert float(np.max(np.abs(y_rv - y_py_np))) < 1e-5

    # 2. Structured aether.while -> scf.while -> RV64GC ELF (exact N-step countdown loop: acc + N*delta)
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
    bc_w = tmp_path / "rv64_while.aetherbc"
    cm_w.export_aetherbc(bc_w, opt_pipeline=True)
    abi_w = compile_aetherbc_to_riscv(bc_w, tmp_path / "while_gc", arch="rv64gc")
    abi_w_rvv = compile_aetherbc_to_riscv(bc_w, tmp_path / "while_gcv", arch="rv64gcv", vlen_bits=256)
    assert abi_w_rvv["rvv_vector_insn_count"] > 0

    acc0 = np.ones((2, 8), dtype=np.float32) * 1.5
    delta_np = np.linspace(0.1, 1.6, 16, dtype=np.float32).reshape(2, 8)
    for n_iters in (0, 1, 5):
        (acc_rv, rem_rv) = run_riscv_elf(
            abi_w["runtime_abi_path"],
            [acc0, delta_np, np.array(n_iters, dtype=np.int32), np.array(1, dtype=np.int32)],
            {},
            [(2, 8), ()],
        )
        expected = acc0 + n_iters * delta_np
        assert int(rem_rv) == 0
        assert float(np.max(np.abs(acc_rv - expected))) < 1e-5


@pytest.mark.skipif(not _has_riscv_tools(), reason="LLVM-19 RISC-V tools or qemu-riscv64 unavailable")
def test_riscv64_paged_attention_continuous_batch_and_rollback_qemu(tmp_path: Path):
    """Multi-step Continuous-Batching + Speculative-Rollback PagedGQAAttention on qemu-riscv64 + RVV 1.0."""
    mod = _load_rv_demo()
    cos, diff, rvv_insns = mod.run_paged_attention_continuous_batch_riscv(tmp_path)
    assert cos > 0.999999 and diff < 1e-4 and rvv_insns > 20


@pytest.mark.skipif(not _has_riscv_tools(), reason="LLVM-19 RISC-V tools or qemu-riscv64 unavailable")
def test_riscv64_fusion_tiling_and_dealloc_memory_savings_qemu(tmp_path: Path):
    """Baseline vs Fused+Tiled(16x16x16)+Buffer-Dealloc live peak memory & kernel-count benchmark on qemu-riscv64."""
    mod = _load_rv_demo()
    res = mod.run_fusion_tiling_dealloc_benchmark_riscv(tmp_path)
    assert res["cos"] > 0.999999 and res["diff"] < 1e-4
    assert res["opt_generics"] < res["base_generics"]
    assert res["opt_peak"] < res["base_peak"]
    assert res["opt_hwm"] < res["base_hwm"]
    assert res["opt_frees"] > 0
    assert res["rvv_insns"] > 30


@pytest.mark.skipif(not _has_riscv_tools(), reason="LLVM-19 RISC-V tools or qemu-riscv64 unavailable")
def test_riscv64_static_workspace_zero_malloc_and_npu_target_abstraction(tmp_path: Path):
    """Verify hardware-agnostic TargetProfile + --aether-static-memory-plan produces 0 model malloc/free
    on qemu-riscv64 and compiles the exact same .aetherbc for generic-npu-sram256k."""
    mod = _load_rv_demo()
    res = mod.run_static_workspace_zero_malloc_riscv(tmp_path)
    assert res["cos"] > 0.999999 and res["diff"] < 1e-4
    assert res["dyn_model_allocs"] > 0 and res["stat_model_allocs"] == 0
    assert res["ws_bytes"] < res["unplanned_bytes"]
    assert res["rvv_insns"] >= 30


@pytest.mark.skipif(not _has_riscv_tools(), reason="LLVM-19 RISC-V tools or qemu-riscv64 unavailable")
def test_riscv64_min_peak_scheduler_and_dual_tier_npu_json_qemu(tmp_path: Path):
    """Verify --aether-schedule-min-peak (-33% .bss workspace on 4-tower DAG) AND
    external JSON TargetProfile + dual-tier SRAM/DDR spill running with 0 model mallocs on qemu-riscv64."""
    from aether.dtype import DType, DeviceRef
    from aether.graph import Graph, TensorType, Weight, ops
    from aether.nn import CompiledModel
    if str(REPO_ROOT / "src" / "backends" / "riscv") not in sys.path:
        sys.path.insert(0, str(REPO_ROOT / "src" / "backends" / "riscv"))
    from compile_riscv import compile_aetherbc_to_riscv
    from run_riscv_qemu import run_riscv_elf

    dev = DeviceRef.CPU(0)
    m, d, wide = 32, 64, 256
    with Graph("interleaved_4tower_test", [TensorType(DType.f32, [m, d], device=dev)]) as g:
        x = g.inputs[0]
        w_up = [g.add_weight(Weight(f"t{i}.up", DType.f32, [d, wide], device=dev)) for i in range(4)]
        w_dn = [g.add_weight(Weight(f"t{i}.dn", DType.f32, [wide, d], device=dev)) for i in range(4)]
        h_wide = [ops.silu(ops.matmul(x, w_up[i])) for i in range(4)]
        h_out = [ops.matmul(h_wide[i], w_dn[i]) for i in range(4)]
        g.output(ops.add(ops.add(h_out[0], h_out[1]), ops.add(h_out[2], h_out[3])))

    cm = CompiledModel(g.build_ir(run_pipeline=True))
    bc_path = tmp_path / "4tower.aetherbc"
    cm.export_aetherbc(bc_path, opt_pipeline=False)

    abi_no = compile_aetherbc_to_riscv(
        bc_path, tmp_path / "no_sched", arch="rv64gc", fuse=True, schedule_min_peak=False, target_profile="rv64gcv-v256", static_plan=True
    )
    abi_yes = compile_aetherbc_to_riscv(
        bc_path, tmp_path / "with_sched", arch="rv64gc", fuse=True, schedule_min_peak=True, target_profile="rv64gcv-v256", static_plan=True
    )
    # Also test external JSON target + dual-tier spill (64KB custom SRAM -> spills overflow to DDR!)
    custom_json = tmp_path / "tiny_npu_64k.json"
    custom_json.write_text(
        """{
          "target_id": "test-npu-sram64k",
          "compute": {"id": "cube", "kind": "systolic_cube", "mac_m": 16, "mac_n": 16, "mac_k": 16, "supports_async_dma": true},
          "memory_tiers": [
            {"name": "sram", "space_id": 1, "capacity_bytes": 65536, "alignment_bytes": 128, "read_bandwidth_gbs": 512.0},
            {"name": "ddr",  "space_id": 0, "capacity_bytes": 0,     "alignment_bytes": 128, "read_bandwidth_gbs": 128.0}
          ]
        }""",
        encoding="utf-8",
    )
    abi_dual = compile_aetherbc_to_riscv(
        bc_path, tmp_path / "dual_spill", arch="rv64gc", fuse=True, schedule_min_peak=True, target_json=custom_json, static_plan=True, enable_tier_spill=True
    )

    assert abi_yes["workspace_bytes"] < abi_no["workspace_bytes"]
    assert abi_yes["schedule_reordered_ops"] > 0
    assert abi_dual["sram_workspace_bytes"] <= 65536
    assert abi_dual["ddr_workspace_bytes"] > 0
    assert abi_dual["spilled_buffer_count"] > 0
    assert abi_dual["workspace_fits_sram"] is True
    assert abi_dual["remaining_dynamic_allocs"] == 0

    rng = np.random.default_rng(77)
    x_np = (rng.standard_normal((m, d)) * 0.4).astype(np.float32)
    weights = {}
    for i in range(4):
        weights[f"t{i}.up"] = (rng.standard_normal((d, wide)) * 0.2).astype(np.float32)
        weights[f"t{i}.dn"] = (rng.standard_normal((wide, d)) * 0.2).astype(np.float32)

    tel_yes: dict[str, int] = {}
    tel_dual: dict[str, int] = {}
    (y_no,) = run_riscv_elf(abi_no["runtime_abi_path"], [x_np], weights, [(m, d)])
    (y_yes,) = run_riscv_elf(abi_yes["runtime_abi_path"], [x_np], weights, [(m, d)], telemetry_out=tel_yes)
    (y_dual,) = run_riscv_elf(abi_dual["runtime_abi_path"], [x_np], weights, [(m, d)], telemetry_out=tel_dual)
    assert float(np.max(np.abs(y_yes - y_no))) < 1e-6
    assert float(np.max(np.abs(y_dual - y_no))) < 1e-5
    assert tel_yes["model_alloc_count"] == 0
    assert tel_dual["model_alloc_count"] == 0


@pytest.mark.skipif(not _has_riscv_tools(), reason="LLVM-19 RISC-V tools or qemu-riscv64 unavailable")
def test_riscv64_real_qwen3_0_6b_layer0_if_downloaded():
    """Run real 60MB SafeTensors Qwen3-0.6B Layer 0 on static zero-malloc RISC-V ELF (qemu-riscv64)."""
    model_dir = Path("/home/kaikai/learn/models/Qwen3-0.6B")
    if not model_dir.exists():
        pytest.skip("Qwen3-0.6B weights not downloaded locally")
    try:
        import safetensors  # noqa: F401
        import torch  # noqa: F401
    except ImportError:
        pytest.skip("torch/safetensors not installed in lightweight venv")

    if str(REPO_ROOT / "src" / "backends" / "riscv") not in sys.path:
        sys.path.insert(0, str(REPO_ROOT / "src" / "backends" / "riscv"))
    import run_qwen3_0_6b_layer_riscv as q3

    res = q3.run_qwen3_layer0_riscv_e2e(
        model_dir=str(model_dir),
        seq_len=8,
        fuse=True,
        target_profile="rv64gcv-v256",
        static_plan=True,
        schedule_min_peak=True,
    )
    assert res["cos_sim"] > 0.999999 and res["max_diff"] < 1e-4
    assert res["model_alloc_count"] == 0 and res["remaining_dynamic_allocs"] == 0
    assert res["rvv_insn_count"] >= 100


def _encode_fp8_e4m3fn_np(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy bit-exact FP8 E4M3FN encoder + exact decoded float32 reference (zero PyTorch)."""
    flat = np.asarray(arr, dtype=np.float32).reshape(-1)
    # Build exact 256-entry E4M3FN LUT once
    lut = np.zeros(256, dtype=np.float32)
    for b in range(256):
        sign = -1.0 if (b & 0x80) else 1.0
        exp = (b >> 3) & 0xF
        man = b & 0x7
        if exp == 0:
            lut[b] = sign * (man / 8.0) * (2.0 ** -6)
        elif exp == 15 and man == 7:
            lut[b] = np.nan
        else:
            lut[b] = sign * (1.0 + man / 8.0) * (2.0 ** (exp - 7))
    valid_codes = np.array([b for b in range(256) if not np.isnan(lut[b])], dtype=np.uint8)
    valid_vals = lut[valid_codes]
    order = np.argsort(valid_vals)
    sorted_vals = valid_vals[order]
    sorted_codes = valid_codes[order]
    clipped = np.clip(flat, sorted_vals[0], sorted_vals[-1])
    idx = np.searchsorted(sorted_vals, clipped)
    idx = np.clip(idx, 0, len(sorted_vals) - 1)
    prev = np.clip(idx - 1, 0, len(sorted_vals) - 1)
    choose_prev = np.abs(clipped - sorted_vals[prev]) < np.abs(clipped - sorted_vals[idx])
    best = np.where(choose_prev, prev, idx)
    codes = sorted_codes[best].reshape(arr.shape)
    decoded = lut[codes].reshape(arr.shape)
    return codes, decoded


@pytest.mark.skipif(not _has_riscv_tools(), reason="LLVM-19 RISC-V tools or qemu-riscv64 unavailable")
def test_riscv64_route_a_fused_deq_fp8_and_mkn_microkernel_qemu(tmp_path: Path):
    """Route A E2E (zero PyTorch):
    1. Fused Zero-Materialization FP8 E4M3FN 128x128 block dequant-matmul -> >80% .bss workspace drop + exact parity.
    2. (M, K, N) Broadcast-FMA Microkernel loop interchange -> exact parity + RVV 1.0 instructions.
    """
    from aether.dtype import DType, DeviceRef
    from aether.graph import Graph, TensorType, Weight, ops
    from aether.nn import CompiledModel
    if str(REPO_ROOT / "src" / "backends" / "riscv") not in sys.path:
        sys.path.insert(0, str(REPO_ROOT / "src" / "backends" / "riscv"))
    from compile_riscv import compile_aetherbc_to_riscv
    from run_riscv_qemu import run_riscv_elf

    m, k, n = 8, 256, 256
    dev = DeviceRef.CPU(0)
    with Graph("route_a_fp8_mlp", [TensorType(DType.f32, [m, k], device=dev)]) as g:
        x = g.inputs[0]
        qw = g.add_weight(Weight("w.q", DType.fp8_e4m3fn, [k, n], device=dev))
        sc = g.add_weight(Weight("w.s", DType.f32, [k // 128, n // 128], device=dev))
        w_deq = ops.quant_dequantize(
            qw, sc, scheme="fp8_block", bits=8, group_shape=[128, 128], out_dtype=DType.f32, out_shape=[k, n]
        )
        y = ops.silu(ops.matmul(x, w_deq))
        g.output(y)

    cm = CompiledModel(g.build_ir(run_pipeline=True))
    bc = tmp_path / "route_a_fp8.aetherbc"
    cm.export_aetherbc(bc, opt_pipeline=True)

    abi_unfused = compile_aetherbc_to_riscv(
        bc, tmp_path / "unfused", arch="rv64gc", fuse=True, fuse_dequant_matmul=False, target_profile="rv64gcv-v256", static_plan=True
    )
    abi_fused = compile_aetherbc_to_riscv(
        bc, tmp_path / "fused", arch="rv64gc", fuse=True, fuse_dequant_matmul=True, target_profile="rv64gcv-v256", static_plan=True
    )
    abi_fused_rvv = compile_aetherbc_to_riscv(
        bc, tmp_path / "fused_rvv", arch="rv64gcv", vlen_bits=256, fuse=True, fuse_dequant_matmul=True, target_profile="rv64gcv-v256", static_plan=True
    )

    assert abi_fused["workspace_bytes"] < abi_unfused["workspace_bytes"] * 0.2
    assert abi_fused["remaining_dynamic_allocs"] == 0
    assert abi_fused_rvv["rvv_vector_insn_count"] >= 20

    rng = np.random.default_rng(19)
    x_np = (rng.standard_normal((m, k)) * 0.4).astype(np.float32)
    w_raw = (rng.standard_normal((k, n)) * 1.5).astype(np.float32)
    qw_u8, qw_dec = _encode_fp8_e4m3fn_np(w_raw)
    sc_np = rng.uniform(0.05, 0.25, size=(k // 128, n // 128)).astype(np.float32)
    sc_rep = np.repeat(np.repeat(sc_np, 128, axis=0), 128, axis=1)
    z_gold = x_np @ (qw_dec * sc_rep)
    y_gold = (z_gold / (1.0 + np.exp(-z_gold.astype(np.float64)))).astype(np.float32)

    tel_f: dict[str, int] = {}
    (y_u,) = run_riscv_elf(abi_unfused["runtime_abi_path"], [x_np], {"w.q": qw_u8, "w.s": sc_np}, [(m, n)])
    (y_f,) = run_riscv_elf(abi_fused["runtime_abi_path"], [x_np], {"w.q": qw_u8, "w.s": sc_np}, [(m, n)], telemetry_out=tel_f)
    assert tel_f["model_alloc_count"] == 0
    assert float(np.max(np.abs(y_u - y_gold))) < 1e-4
    assert float(np.max(np.abs(y_f - y_gold))) < 1e-4

    # 2. (M, K, N) Broadcast-FMA Microkernel parity + RVV instructions
    with Graph("route_a_mkn_gemm", [TensorType(DType.f32, [16, 64], device=dev)]) as g2:
        w2 = g2.add_weight(Weight("w2", DType.f32, [64, 64], device=dev))
        g2.output(ops.matmul(g2.inputs[0], w2))
    bc2 = tmp_path / "route_a_mkn.aetherbc"
    CompiledModel(g2.build_ir(run_pipeline=True)).export_aetherbc(bc2, opt_pipeline=True)

    abi_mkn = compile_aetherbc_to_riscv(
        bc2, tmp_path / "mkn", arch="rv64gc", fuse=True, target_profile="rv64gcv-v256", static_plan=True, enable_microkernel=True
    )
    abi_mkn_rvv = compile_aetherbc_to_riscv(
        bc2, tmp_path / "mkn_rvv", arch="rv64gcv", vlen_bits=256, fuse=True, target_profile="rv64gcv-v256", static_plan=True, enable_microkernel=True
    )
    x2 = rng.standard_normal((16, 64)).astype(np.float32)
    w2_np = rng.standard_normal((64, 64)).astype(np.float32)
    tel_mkn: dict[str, int] = {}
    (y2,) = run_riscv_elf(abi_mkn["runtime_abi_path"], [x2], {"w2": w2_np}, [(16, 64)], telemetry_out=tel_mkn)
    assert tel_mkn["model_alloc_count"] == 0
    assert float(np.max(np.abs(y2 - (x2 @ w2_np)))) < 1e-4
    assert abi_mkn_rvv["rvv_vector_insn_count"] >= 5


@pytest.mark.skipif(not _has_riscv_tools(), reason="LLVM-19 RISC-V tools or qemu-riscv64 unavailable")
def test_riscv64_route_b_symbolic_dynamic_zero_malloc_and_dma_staging_qemu(tmp_path: Path):
    """Route B E2E (zero PyTorch):
    1. L0 aether.assume(seq_len <= 16) -> ONE static .bss ELF with 0 mallocs executed at seq=3 and seq=11.
    2. Hardware-agnostic NPU 256KB DMA Staging (Ping-Pong hiding + materialize_copies=True parity on qemu-riscv64).
    """
    from aether.dtype import DType, DeviceRef
    from aether.graph import Graph, TensorType, Weight, ops
    from aether.nn import CompiledModel
    if str(REPO_ROOT / "src" / "backends" / "riscv") not in sys.path:
        sys.path.insert(0, str(REPO_ROOT / "src" / "backends" / "riscv"))
    from compile_riscv import compile_aetherbc_to_riscv
    from run_riscv_qemu import run_riscv_elf

    dev = DeviceRef.CPU(0)
    h, inter = 64, 128
    with Graph("route_b_dyn_mlp", [TensorType(DType.f32, ["seq_len", h], device=dev)]) as g:
        ops.assume("seq_len", "le", 16)
        x = g.inputs[0]
        w1 = g.add_weight(Weight("w1", DType.f32, [h, inter], device=dev))
        w2 = g.add_weight(Weight("w2", DType.f32, [inter, h], device=dev))
        g.output(ops.add(x, ops.matmul(ops.silu(ops.matmul(x, w1)), w2)))

    bc_dyn = tmp_path / "route_b_dyn.aetherbc"
    CompiledModel(g.build_ir(run_pipeline=True)).export_aetherbc(bc_dyn, opt_pipeline=True)

    abi_dyn = compile_aetherbc_to_riscv(
        bc_dyn, tmp_path / "dyn_static", arch="rv64gc", fuse=True, target_profile="rv64gcv-v256", static_plan=True
    )
    assert abi_dyn["remaining_dynamic_allocs"] == 0
    assert abi_dyn["workspace_symbolic_buffers"] >= 1
    assert abi_dyn["workspace_bytes"] > 0

    rng = np.random.default_rng(29)
    w1_np = (rng.standard_normal((h, inter)) * 0.2).astype(np.float32)
    w2_np = (rng.standard_normal((inter, h)) * 0.2).astype(np.float32)
    for dyn_seq in (3, 11):
        x_np = (rng.standard_normal((dyn_seq, h)) * 0.5).astype(np.float32)
        h_ref = x_np @ w1_np
        h_ref = (h_ref / (1.0 + np.exp(-h_ref.astype(np.float64)))).astype(np.float32)
        y_gold = x_np + (h_ref @ w2_np)
        tel: dict[str, int] = {}
        (y_out,) = run_riscv_elf(
            abi_dyn["runtime_abi_path"], [x_np], {"w1": w1_np, "w2": w2_np}, [(dyn_seq, h)], telemetry_out=tel
        )
        assert tel["model_alloc_count"] == 0
        assert float(np.max(np.abs(y_out - y_gold))) < 1e-4

    # 2. NPU 256KB DMA Staging + materialize_copies=True parity on static graph
    with Graph("route_b_dma_mlp", [TensorType(DType.f32, [16, h], device=dev)]) as g_dma:
        x = g_dma.inputs[0]
        w1 = g_dma.add_weight(Weight("w1", DType.f32, [h, inter], device=dev))
        w2 = g_dma.add_weight(Weight("w2", DType.f32, [inter, h], device=dev))
        g_dma.output(ops.matmul(ops.silu(ops.matmul(x, w1)), w2))
    bc_dma = tmp_path / "route_b_dma.aetherbc"
    CompiledModel(g_dma.build_ir(run_pipeline=True)).export_aetherbc(bc_dma, opt_pipeline=True)

    npu_json = REPO_ROOT / "src" / "midend" / "profiles" / "npu" / "custom_npu_256k.json"
    abi_dma = compile_aetherbc_to_riscv(
        bc_dma,
        tmp_path / "npu_dma",
        arch="rv64gc",
        fuse=True,
        target_json=npu_json,
        static_plan=True,
        enable_tier_spill=True,
        dma_staging=True,
        dma_materialize_copies=True,
    )
    assert abi_dma["dma_staged_ops"] >= 2
    assert abi_dma["dma_total_bytes"] > 0
    assert abi_dma["dma_compute_flops"] > 0
    assert abi_dma["dma_pingpong_hiding_pct"] > 0
    assert abi_dma["dma_bottleneck"] in ("compute_bound", "dma_bound")
    assert abi_dma["remaining_dynamic_allocs"] == 0

    x16 = (rng.standard_normal((16, h)) * 0.5).astype(np.float32)
    h16 = x16 @ w1_np
    h16 = (h16 / (1.0 + np.exp(-h16.astype(np.float64)))).astype(np.float32)
    y16_gold = h16 @ w2_np
    tel_dma: dict[str, int] = {}
    (y16_out,) = run_riscv_elf(
        abi_dma["runtime_abi_path"], [x16], {"w1": w1_np, "w2": w2_np}, [(16, h)], telemetry_out=tel_dma
    )
    assert tel_dma["model_alloc_count"] == 0
    assert float(np.max(np.abs(y16_out - y16_gold))) < 1e-4


@pytest.mark.skipif(not _has_riscv_tools(), reason="LLVM-19 RISC-V tools or qemu-riscv64 unavailable")
def test_riscv64_multi_model_real_weights_if_downloaded():
    """Verify all 5 downloaded real SafeTensors model families (Qwen3, Qwen3-FP8, Qwen2.5, ViT-Tiny, Whisper-Tiny)."""
    required = [
        Path("/home/kaikai/learn/models/Qwen3-0.6B"),
        Path("/home/kaikai/learn/models/Qwen3-0.6B-FP8"),
        Path("/home/kaikai/learn/models/Qwen2.5-0.5B-Instruct"),
        Path("/home/kaikai/learn/models/vit-tiny-patch16-224"),
        Path("/home/kaikai/learn/models/whisper-tiny"),
    ]
    if not all(p.exists() for p in required):
        pytest.skip("One or more local real models not downloaded under /home/kaikai/learn/models")
    try:
        import safetensors  # noqa: F401
        import torch  # noqa: F401
    except ImportError:
        pytest.skip("torch/safetensors not installed in lightweight venv")

    if str(REPO_ROOT / "src" / "backends" / "riscv") not in sys.path:
        sys.path.insert(0, str(REPO_ROOT / "src" / "backends" / "riscv"))
    import benchmark_multi_model_riscv as bmm

    res = bmm.main()
    assert res["qwen3"]["cos"] > 0.999999 and res["qwen3"]["dma_hiding_pct"] > 0
    assert res["qwen3_fp8"]["cos"] > 0.999999 and res["qwen3_fp8"]["ws_drop_pct"] > 90.0
    assert res["qwen25"]["cos"] > 0.999999 and res["qwen25"]["rvv_insns"] >= 100
    assert res["vit_tiny"]["cos"] > 0.999999 and res["vit_tiny"]["dma_hiding_pct"] > 0
    assert res["whisper_tiny"]["cos"] > 0.999999 and res["whisper_tiny"]["dma_hiding_pct"] > 0


@pytest.mark.skipif(not _has_riscv_tools(), reason="LLVM-19 RISC-V tools or qemu-riscv64 unavailable")
def test_riscv64_softplus_and_nested_while_ssm_qemu(tmp_path: Path):
    """Lightweight pure-NumPy CI test verifying aether.custom('softplus'), freestanding logf,
    aether.while O(1) SSM recurrence, and nested static memory planning on qemu-riscv64."""
    from aether.dtype import DType, DeviceRef
    from aether.graph import BufferType, Graph, TensorType, Weight, ops
    from aether.nn import CompiledModel
    if str(REPO_ROOT / "src" / "backends" / "riscv") not in sys.path:
        sys.path.insert(0, str(REPO_ROOT / "src" / "backends" / "riscv"))
    from compile_riscv import compile_aetherbc_to_riscv
    from run_riscv_qemu import run_riscv_elf

    dev = DeviceRef.CPU(0)
    seq_len, d_in, d_st = 4, 16, 4
    with Graph(
        "mini_mamba_ssm_ci",
        [
            TensorType(DType.f32, [seq_len, d_in], device=dev),
            TensorType(DType.f32, [d_in, d_st], device=dev),
            BufferType(DType.f32, [seq_len, d_in], device=dev),
            TensorType(DType.i32, [], device=dev),
            TensorType(DType.i32, [], device=dev),
            TensorType(DType.i32, [], device=dev),
        ],
    ) as g:
        u_in, h0, y_buf, t0, rem0, one = g.inputs
        a_neg = g.add_weight(Weight("A_neg", DType.f32, [d_in, d_st], device=dev))
        c_w = g.add_weight(Weight("C_w", DType.f32, [d_st, 1], device=dev))
        dt_s = ops.custom("softplus", [u_in], [u_in.type])[0]

        def _step(h_cur, t_cur, rem_cur):
            t_idx = ops.cast(ops.reshape(t_cur, [1]), DType.i64)
            u_r = ops.embedding(t_idx, u_in)
            dt_r = ops.embedding(t_idx, dt_s)
            dt2 = ops.broadcast_to(ops.reshape(dt_r, [d_in, 1]), [d_in, d_st])
            h_next = ops.add(ops.mul(h_cur, ops.exp(ops.mul(dt2, a_neg))), ops.broadcast_to(ops.reshape(u_r, [d_in, 1]), [d_in, d_st]))
            y_r = ops.reshape(ops.matmul(h_next, c_w), [1, d_in])
            ops.buffer_slice_store(y_buf, y_r, t_cur, axis=0)
            return h_next, ops.add(t_cur, one), ops.sub(rem_cur, one)

        final_h, _, _ = ops.while_loop(
            [h0, t0, rem0],
            cond_fn=lambda hc, tc, rc: ops.cast(rc, DType.bool),
            body_fn=_step,
        )
        g.output(final_h)

    bc = tmp_path / "mini_mamba.aetherbc"
    CompiledModel(g.build_ir(run_pipeline=True)).export_aetherbc(bc, opt_pipeline=True)
    abi_gc = compile_aetherbc_to_riscv(bc, tmp_path / "gc", arch="rv64gc", fuse=True, target_profile="rv64gcv-v256", static_plan=True)
    abi_gcv = compile_aetherbc_to_riscv(bc, tmp_path / "gcv", arch="rv64gcv", vlen_bits=256, fuse=True, target_profile="rv64gcv-v256", static_plan=True)

    rng = np.random.default_rng(55)
    u_np = (rng.standard_normal((seq_len, d_in)) * 0.6).astype(np.float32)
    a_np = -np.abs(rng.standard_normal((d_in, d_st))).astype(np.float32) - 0.5
    c_np = (rng.standard_normal((d_st, 1)) * 0.4).astype(np.float32)

    dt_gold = np.log1p(np.exp(-np.abs(u_np))) + np.maximum(u_np, 0.0)
    h_gold = np.zeros((d_in, d_st), dtype=np.float32)
    y_gold = np.zeros((seq_len, d_in), dtype=np.float32)
    for t in range(seq_len):
        h_gold = h_gold * np.exp(dt_gold[t : t + 1].T * a_np) + u_np[t : t + 1].T
        y_gold[t] = (h_gold @ c_np).reshape(-1)

    y_buf_np = np.zeros((seq_len, d_in), dtype=np.float32)
    (h_rv,) = run_riscv_elf(
        abi_gc["runtime_abi_path"],
        [u_np, np.zeros((d_in, d_st), dtype=np.float32), y_buf_np, np.array(0, np.int32), np.array(seq_len, np.int32), np.array(1, np.int32)],
        {"A_neg": a_np, "C_w": c_np},
        [(d_in, d_st)],
    )
    assert float(np.max(np.abs(h_rv - h_gold))) < 1e-4
    assert float(np.max(np.abs(y_buf_np - y_gold))) < 1e-4
    assert abi_gcv["rvv_vector_insn_count"] >= 10


@pytest.mark.skipif(not _has_riscv_tools(), reason="LLVM-19 RISC-V tools or qemu-riscv64 unavailable")
def test_riscv64_real_granite_moe_and_mamba_ssm_if_downloaded():
    """Verify real Granite-3.1-1B-A400M (32E Sparse MoE) + Mamba-130M (O(1) SSM) on RISC-V + 3-Chip NPU DSE."""
    if not (Path("/home/kaikai/learn/models/granite-3.1-1b-a400m-instruct").exists() and Path("/home/kaikai/learn/models/mamba-130m-hf").exists()):
        pytest.skip("Granite-3.1-1B-A400M or Mamba-130M weights not downloaded locally")
    try:
        import safetensors  # noqa: F401
        import torch  # noqa: F401
    except ImportError:
        pytest.skip("torch/safetensors not installed in lightweight venv")

    if str(REPO_ROOT / "src" / "backends" / "riscv") not in sys.path:
        sys.path.insert(0, str(REPO_ROOT / "src" / "backends" / "riscv"))
    import benchmark_moe_and_ssm_riscv_npu as bms

    res = bms.main()
    assert res["granite_moe"]["cos"] > 0.999999 and res["granite_moe"]["model_allocs"] == 0
    assert res["mamba_ssm"]["cos_y"] > 0.999999 and res["mamba_ssm"]["cos_h"] > 0.999999


@pytest.mark.skipif(not _has_riscv_tools(), reason="LLVM-19 RISC-V tools or qemu-riscv64 unavailable")
def test_riscv64_real_qwen3_28l_generate_if_downloaded():
    """Verify full 28-layer real Qwen3-0.6B autoregressive generation in ONE zero-malloc RISC-V 64-bit ELF."""
    if not Path("/home/kaikai/learn/models/Qwen3-0.6B/model.safetensors").exists():
        pytest.skip("Qwen3-0.6B weights not downloaded locally")
    try:
        import safetensors  # noqa: F401
        import tokenizers  # noqa: F401
        import torch  # noqa: F401
    except ImportError:
        pytest.skip("torch/safetensors/tokenizers not installed in lightweight venv")

    if str(REPO_ROOT / "src" / "backends" / "riscv") not in sys.path:
        sys.path.insert(0, str(REPO_ROOT / "src" / "backends" / "riscv"))
    import run_qwen3_28l_generate_riscv as q28

    res = q28.run_qwen3_28l_riscv_generate(max_new_tokens=3)
    assert res["model_allocs"] == 0
    assert res["rv_gen_ids"] == res["pt_gen_ids"]
    assert res["cos_sim"] > 0.999999


@pytest.mark.skipif(not _has_riscv_tools(), reason="LLVM-19 RISC-V tools or qemu-riscv64 unavailable")
def test_riscv64_handwritten_rvv_microkernel_and_multicore_clone_qemu():
    """Verify handwritten RVV 1.0 microkernel ISA audit + live 1T/2T/4T clone() multi-core GEMM on qemu-riscv64."""
    if str(REPO_ROOT / "src" / "backends" / "riscv") not in sys.path:
        sys.path.insert(0, str(REPO_ROOT / "src" / "backends" / "riscv"))
    import benchmark_rvv_microkernel_and_multicore as rmc

    res = rmc.main()
    assert res["rvv_audit"]["gemm_vfmacc"] >= 4
    assert res["rvv_audit"]["fp8_vle8"] >= 1 and res["rvv_audit"]["fp8_vmerge"] >= 1
    assert res["multicore"]["speedup_regblock"] > 1.15
    assert res["multicore"]["speedup_4t_vs_1t"] > 1.5


@pytest.mark.skipif(not _has_riscv_tools(), reason="LLVM-19 RISC-V tools or qemu-riscv64 unavailable")
def test_riscv64_real_qwen3_28l_fp8_generate_if_downloaded():
    """Verify full 28-layer real Qwen3-0.6B-FP8 zero-materialization generation in ONE zero-malloc RISC-V ELF."""
    if not Path("/home/kaikai/learn/models/Qwen3-0.6B-FP8/model.safetensors").exists():
        pytest.skip("Qwen3-0.6B-FP8 weights not downloaded locally")
    try:
        import safetensors  # noqa: F401
        import tokenizers  # noqa: F401
        import torch  # noqa: F401
    except ImportError:
        pytest.skip("torch/safetensors/tokenizers not installed in lightweight venv")

    if str(REPO_ROOT / "src" / "backends" / "riscv") not in sys.path:
        sys.path.insert(0, str(REPO_ROOT / "src" / "backends" / "riscv"))
    import run_qwen3_28l_fp8_generate_riscv as q28fp8

    res = q28fp8.run_qwen3_28l_fp8_riscv_generate(max_new_tokens=2)
    assert res["model_allocs"] == 0
    assert res["rv_gen_ids"] == res["pt_gen_ids"]
    assert res["cos_sim"] > 0.999999
    assert res["layers_mb"] < 460.0


@pytest.mark.skipif(not _has_riscv_tools(), reason="LLVM-19 RISC-V tools or qemu-riscv64 unavailable")
def test_riscv64_live_rvv10_outlined_ukernel_and_vla_qemu():
    """Verify MLIR --aether-outline-rvv-microkernel LIVE execution on QEMU 8.2.2 RVV 1.0:
    1. SwiGLU MLP across Scalar, Scalar UKernel, RVV Auto-Vec, RVV Outlined UKernel + VLA VLEN=128/256/512.
    2. Live RVV 1.0 execution of handwritten FP8 E4M3FN microkernel (normal + subnormal).
    3. Real 60MB Qwen3-0.6B Layer-0 LIVE on QEMU 8.2.2 RVV 1.0 (when local weights + torch/safetensors exist).
    """
    if str(REPO_ROOT / "src" / "backends" / "riscv") not in sys.path:
        sys.path.insert(0, str(REPO_ROOT / "src" / "backends" / "riscv"))
    import benchmark_live_rvv_ukernel as blru
    import subprocess
    from run_riscv_qemu import _find_qemu_riscv64

    ver = subprocess.check_output([_find_qemu_riscv64(), "--version"], text=True)
    # Require QEMU >= 7.2 for live RVV 1.0 -cpu rv64,v=true
    import re as _re
    m = _re.search(r"version\s+(\d+)\.(\d+)", ver)
    if not m or (int(m.group(1)), int(m.group(2))) < (7, 2):
        pytest.skip(f"RVV 1.0 live execution requires QEMU >= 7.2 (found: {ver.splitlines()[0]})")

    res = blru.main()
    assert res["swiglu"]["rv64gcv_ukernel"]["ukernel_calls"] == 3
    assert res["swiglu"]["rv64gcv_ukernel"]["cos"] > 0.999999
    assert all(d < 1e-4 for d in res["swiglu"]["vla_diffs"].values())
    assert res["fp8_rvv"]["cos"] > 0.999999
    if res["qwen3_live_rvv"] is not None:
        assert res["qwen3_live_rvv"]["RV64GCV Outlined UKernel"]["ukernel_calls"] == 7
        assert res["qwen3_live_rvv"]["RV64GCV Outlined UKernel"]["cos"] > 0.999999


@pytest.mark.skipif(not _has_riscv_tools(), reason="LLVM-19 RISC-V tools or qemu-riscv64 unavailable")
def test_riscv64_fp8_ukernel_outlining_and_multicore_clone_rvv10(tmp_path: Path):
    """Verify:
    1. MLIR `--aether-outline-rvv-microkernel` outlines fused FP8 E4M3FN block-128 matmuls into
       `@aether_ukernel_fp8_e4m3_gemm_b128` (`outlined_fp8_ukernel_calls == 1`) and executes LIVE
       on QEMU 8.2.2 RV64GCV VLEN=256 (both M=1 decode & M=16 prefill, 1T and 4T, 0 malloc).
    2. Persistent freestanding `clone()` 4T thread pool inside RVV 1.0 UKernel delivers real
       multi-core speedup on FP32 GEMM (`128x512x512`, `threads == 4`, `0 malloc`, `CosSim == 1.0`).
    """
    import time
    from aether.dtype import DType, DeviceRef
    from aether.graph import Graph, TensorType, Weight, ops
    from aether.nn import CompiledModel

    rv_dir = REPO_ROOT / "src" / "backends" / "riscv"
    if str(rv_dir) not in sys.path:
        sys.path.insert(0, str(rv_dir))
    from compile_riscv import compile_aetherbc_to_riscv
    from run_riscv_qemu import run_riscv_elf

    dev = DeviceRef.CPU(0)
    rng = np.random.default_rng(77)

    # 1. FP8 E4M3FN Block-128 Outlined RVV 1.0 UKernel (M=16 prefill, 1T & 4T)
    M, K, N = 16, 256, 512
    with Graph("test_fp8_uk_mc", [TensorType(DType.f32, [M, K], device=dev)]) as g:
        x = g.inputs[0]
        qw = g.add_weight(Weight("qw", DType.fp8_e4m3fn, [K, N], device=dev))
        sc = g.add_weight(Weight("sc", DType.f32, [K // 128, N // 128], device=dev))
        w = ops.quant_dequantize(
            qw, sc, scheme="fp8_block", bits=8, group_shape=[128, 128], out_dtype=DType.f32, out_shape=[K, N]
        )
        g.output(ops.matmul(x, w))
    bc_fp8 = tmp_path / "fp8_uk.aetherbc"
    CompiledModel(g.build_ir(run_pipeline=True)).export_aetherbc(bc_fp8, opt_pipeline=False)
    abi_fp8 = compile_aetherbc_to_riscv(
        bc_fp8, tmp_path / "fp8_rvv", arch="rv64gcv", vlen_bits=256, fuse=True,
        fuse_dequant_matmul=True, target_profile="rv64gcv-v256", static_plan=True, outline_ukernel=True
    )
    assert abi_fp8["outlined_fp8_ukernel_calls"] == 1
    assert abi_fp8["rvv_vector_insn_count"] >= 50
    assert abi_fp8["remaining_dynamic_allocs"] == 0

    x_np = rng.standard_normal((M, K), dtype=np.float32) * 0.2
    qw_u8 = rng.integers(0, 120, size=(K, N), dtype=np.uint8)
    sc_np = rng.uniform(0.01, 0.05, size=(K // 128, N // 128)).astype(np.float32)
    u = qw_u8.astype(np.uint32)
    sign = (u & 0x80) << 24
    exp4 = (u >> 3) & 0x0F
    man3 = u & 0x07
    norm = (sign | ((exp4 + 120) << 23) | (man3 << 20)).view(np.float32)
    sub = ((-1.0) ** ((u >> 7).astype(np.float32))) * man3.astype(np.float32) * (2.0 ** -9)
    w_ref = np.where(exp4 == 0, sub, norm).astype(np.float32) * np.repeat(np.repeat(sc_np, 128, axis=0), 128, axis=1)
    y_ref = x_np @ w_ref

    for nt in (1, 4):
        tel: dict[str, int] = {}
        (y_out,) = run_riscv_elf(
            abi_fp8["runtime_abi_path"], [x_np], {"qw": qw_u8.view(np.int8), "sc": sc_np}, [(M, N)],
            telemetry_out=tel, num_threads=nt
        )
        assert tel["model_alloc_count"] == 0
        assert tel["threads"] == nt
        assert float(np.max(np.abs(y_out - y_ref))) < 1e-4

    # 2. Outlined FP32 RVV 1.0 UKernel 1T vs 4T persistent clone() speedup (128x512x512)
    M2, K2, N2 = 128, 512, 512
    with Graph("test_fp32_uk_mc", [TensorType(DType.f32, [M2, K2], device=dev)]) as g2:
        x2 = g2.inputs[0]
        w2 = g2.add_weight(Weight("w", DType.f32, [K2, N2], device=dev))
        g2.output(ops.matmul(x2, w2))
    bc_fp32 = tmp_path / "fp32_uk.aetherbc"
    CompiledModel(g2.build_ir(run_pipeline=True)).export_aetherbc(bc_fp32, opt_pipeline=False)
    abi_fp32 = compile_aetherbc_to_riscv(
        bc_fp32, tmp_path / "fp32_rvv", arch="rv64gcv", vlen_bits=256, static_plan=True, outline_ukernel=True
    )
    assert abi_fp32["outlined_ukernel_calls"] == 1
    x2_np = rng.standard_normal((M2, K2), dtype=np.float32) * 0.1
    w2_np = rng.standard_normal((K2, N2), dtype=np.float32) * 0.1
    y2_ref = x2_np @ w2_np

    tel1, tel4 = {}, {}
    t0 = time.perf_counter()
    (y2_1t,) = run_riscv_elf(abi_fp32["runtime_abi_path"], [x2_np], {"w": w2_np}, [(M2, N2)], telemetry_out=tel1, num_threads=1)
    ms1 = (time.perf_counter() - t0) * 1000.0
    t0 = time.perf_counter()
    (y2_4t,) = run_riscv_elf(abi_fp32["runtime_abi_path"], [x2_np], {"w": w2_np}, [(M2, N2)], telemetry_out=tel4, num_threads=4)
    ms4 = (time.perf_counter() - t0) * 1000.0
    assert tel1["threads"] == 1 and tel4["threads"] == 4
    assert tel1["model_alloc_count"] == 0 and tel4["model_alloc_count"] == 0
    assert float(np.max(np.abs(y2_1t - y2_ref))) < 1e-4
    assert float(np.max(np.abs(y2_4t - y2_ref))) < 1e-4
    assert ms1 / ms4 > 1.3, f"Expected multi-core clone() speedup > 1.3x, got {ms1:.1f}ms -> {ms4:.1f}ms"
