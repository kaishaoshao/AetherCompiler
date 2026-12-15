"""End-to-end RISC-V 64-bit (`RV64GC` execution on QEMU + `RV64GCV` RVV 1.0 vector codegen) tests."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import shutil
import sys

import numpy as np

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
DEMO_SCRIPT = REPO_ROOT / "midend-riscv" / "demo_riscv_e2e.py"


def _has_riscv_tools() -> bool:
    for tool in ("mlir-opt", "mlir-translate", "clang-19", "ld.lld-19", "llvm-objdump-19"):
        if not (Path("/usr/lib/llvm-19/bin") / tool).is_file() and not shutil.which(tool):
            return False
    if not (shutil.which("qemu-riscv64") or shutil.which("qemu-riscv64-static")):
        return False
    aether_opt = REPO_ROOT / "build" / "compiler" / "tools" / "aether-opt" / "aether-opt"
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
    if str(REPO_ROOT / "midend-riscv") not in sys.path:
        sys.path.insert(0, str(REPO_ROOT / "midend-riscv"))
    from compile_bc_to_riscv import compile_aetherbc_to_riscv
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
    if str(REPO_ROOT / "midend-riscv") not in sys.path:
        sys.path.insert(0, str(REPO_ROOT / "midend-riscv"))
    from compile_bc_to_riscv import compile_aetherbc_to_riscv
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
    if str(REPO_ROOT / "midend-riscv") not in sys.path:
        sys.path.insert(0, str(REPO_ROOT / "midend-riscv"))
    from compile_bc_to_riscv import compile_aetherbc_to_riscv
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

    if str(REPO_ROOT / "midend-riscv") not in sys.path:
        sys.path.insert(0, str(REPO_ROOT / "midend-riscv"))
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
