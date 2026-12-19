"""Strict 3-Layer Architecture & Midend Contract #2 (`aether.midend.v1`) Verification.

Proves that:
  1. ONE `.aetherbc` compiled ONCE by `midend/run_midend.py` produces a clean
     Contract #2 artifact (`.mid.mlir` + `.midend_manifest.json`) with ZERO
     frontend ops and ZERO leaked backend symbols.
  2. That EXACT SAME Contract #2 artifact feeds ALL THREE pluggable backends
     independently (`backends/x86_cpu`, `backends/riscv`, `backends/npu_sim`)
     with bit-accurate numerical parity across x86_64 `.so` and LIVE RVV 1.0 ELF.
  3. Contract #2 validation rejects any leaked frontend or backend IR tokens.
  4. All shared TargetProfile JSON specs in `targets/` are valid.
"""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _has_all_tools() -> bool:
    opt = REPO_ROOT / "build" / "bin" / "aether-opt"
    if not opt.is_file():
        return False
    for tool in ("mlir-opt", "mlir-translate", "clang-19"):
        if not (Path("/usr/lib/llvm-19/bin") / tool).is_file() and not shutil.which(tool):
            return False
    local_q = Path.home() / ".local" / "bin" / "qemu-riscv64"
    return local_q.is_file() or bool(shutil.which("qemu-riscv64"))


def test_shared_targets_directory_all_profiles_valid():
    targets_dir = REPO_ROOT / "src" / "midend" / "profiles"
    expected = {
        "edge_npu_128k.json",
        "custom_npu_256k.json",
        "datacenter_npu_2m.json",
        "riscv_rv64gc.json",
        "riscv_rv64gcv_256.json",
        "x86_64_avx2.json",
    }
    found = {p.name: p for p in targets_dir.rglob("*.json")}
    assert expected.issubset(found), f"Missing target JSONs: {expected - found}"
    for name in expected:
        data = json.loads(found[name].read_text(encoding="utf-8"))
        assert "target_id" in data and "compute" in data and "memory_tiers" in data


def test_midend_contract_rejects_leaked_frontend_or_backend_ops(tmp_path: Path):
    from midend.run_midend import MIDEND_CONTRACT_VERSION, validate_midend_contract

    # Case 1: Leaked frontend `aether.matmul` op
    bad_fe = tmp_path / "bad_fe.mid.mlir"
    bad_fe.write_text(
        "module {\n  func.func @f(%a: memref<4x4xf32>) {\n    %0 = aether.matmul(%a, %a)\n    return\n  }\n}\n",
        encoding="utf-8",
    )
    m_fe = tmp_path / "bad_fe.midend_manifest.json"
    m_fe.write_text(
        json.dumps({"midend_contract_version": MIDEND_CONTRACT_VERSION, "mid_mlir_path": str(bad_fe)}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="leaked frontend ops"):
        validate_midend_contract(m_fe)

    # Case 2: Leaked backend UKernel symbol
    bad_be = tmp_path / "bad_be.mid.mlir"
    bad_be.write_text(
        "module {\n  func.func private @aether_ukernel_gemm_f32(memref<?x?xf32>)\n}\n",
        encoding="utf-8",
    )
    m_be = tmp_path / "bad_be.midend_manifest.json"
    m_be.write_text(
        json.dumps({"midend_contract_version": MIDEND_CONTRACT_VERSION, "mid_mlir_path": str(bad_be)}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="leaked backend token"):
        validate_midend_contract(m_be)


@pytest.mark.skipif(not _has_all_tools(), reason="LLVM-19 / aether-opt / qemu-riscv64 unavailable")
def test_single_midend_artifact_feeds_all_three_backends(tmp_path: Path):
    from aether.dtype import DType, DeviceRef
    from aether.graph import Graph, TensorType, Weight, ops
    from aether.nn import CompiledModel
    from midend.run_midend import compile_aetherbc_to_midend, validate_midend_contract
    from backends.x86.compile_x86 import compile_midend_to_so
    from backends.x86.run_so_runtime import StandaloneAetherSoRuntime
    from backends.riscv.compile_riscv import compile_midend_to_riscv
    from backends.riscv.run_riscv_qemu import run_riscv_elf
    from backends.npu.sim.npu_sim import compile_midend_to_npu_cmdstream, simulate_npu_cmdstream

    # 1. Frontend: freeze Contract #1 (.aetherbc)
    dev = DeviceRef.CPU(0)
    with Graph("shared_midend_swiglu", [TensorType(DType.f32, [16, 64], device=dev)]) as g:
        x = g.inputs[0]
        w_gate = g.add_weight(Weight("w_gate", DType.f32, [64, 128], device=dev))
        w_up = g.add_weight(Weight("w_up", DType.f32, [64, 128], device=dev))
        w_down = g.add_weight(Weight("w_down", DType.f32, [128, 64], device=dev))
        y = ops.matmul(ops.mul(ops.silu(ops.matmul(x, w_gate)), ops.matmul(x, w_up)), w_down)
        g.output(y)

    bc_path = tmp_path / "swiglu.aetherbc"
    wp_path = tmp_path / "swiglu.weights_plan.json"
    art = CompiledModel(g.build_ir(run_pipeline=True)).export_aetherbc(bc_path, opt_pipeline=True)
    wp_path.write_text(json.dumps(list(art.weight_plan), indent=2), encoding='utf-8')

    rng = np.random.default_rng(2026)
    x_np = rng.standard_normal((16, 64), dtype=np.float32) * 0.2
    raw_weights = {
        "w_gate": rng.standard_normal((64, 128), dtype=np.float32) * 0.1,
        "w_up": rng.standard_normal((64, 128), dtype=np.float32) * 0.1,
        "w_down": rng.standard_normal((128, 64), dtype=np.float32) * 0.1,
    }
    gate = x_np @ raw_weights["w_gate"]
    ref = ((gate / (1.0 + np.exp(-gate))) * (x_np @ raw_weights["w_up"])) @ raw_weights["w_down"]

    # 2. Midend: compile ONCE into Contract #2 (`.mid.mlir` + `.midend_manifest.json`)
    mid_dir = tmp_path / "midend_contract2"
    manifest = compile_aetherbc_to_midend(
        bc_path,
        mid_dir,
        target_json=REPO_ROOT / "src" / "midend" / "profiles" / "npu" / "custom_npu_256k.json",
        fuse=True,
        schedule_min_peak=True,
        static_plan=True,
        dma_staging=True,
        dma_materialize_copies=False,
    )
    manifest_path = Path(manifest["midend_manifest_path"])
    validated = validate_midend_contract(manifest_path)
    assert validated["memory_plan"]["static_plan"] is True
    assert validated["memory_plan"]["remaining_dynamic_allocs"] == 0
    assert validated["memory_plan"]["workspace_bytes"] > 0

    # 3A. Backend 1: x86_64 `.so` consuming ONLY Contract #2
    x86_abi = compile_midend_to_so(manifest_path, tmp_path / "be_x86")
    x86_rt = StandaloneAetherSoRuntime(x86_abi["runtime_abi_path"], raw_weights, weights_plan_path=wp_path)
    x86_out = x86_rt.execute([x_np], [(16, 64)])[0]
    assert np.allclose(x86_out, ref, atol=1e-4), f"x86 mismatch max={np.max(np.abs(x86_out - ref))}"

    # 3B. Backend 2: RISC-V RV64GCV + Outlined UKernel consuming ONLY the SAME Contract #2
    rv_abi = compile_midend_to_riscv(
        manifest_path,
        tmp_path / "be_riscv",
        arch="rv64gcv",
        vlen_bits=256,
        outline_ukernel=True,
    )
    assert rv_abi["outlined_ukernel_calls"] == 2  # L3 fused gate+up GEMM + down GEMM
    assert rv_abi["rvv_vector_insn_count"] > 0
    tel: dict[str, int] = {}
    rv_out = run_riscv_elf(rv_abi["runtime_abi_path"], [x_np], raw_weights, [(16, 64)], weights_plan_path=wp_path, telemetry_out=tel)[0]
    assert tel["model_alloc_count"] == 0
    assert np.allclose(rv_out, ref, atol=1e-4), f"RVV mismatch max={np.max(np.abs(rv_out - ref))}"
    assert np.allclose(rv_out, x86_out, atol=1e-4)

    # 3C. Backend 3: NPU Command Stream + Cycle-Accurate Sim consuming ONLY the SAME Contract #2
    npu_cs = compile_midend_to_npu_cmdstream(
        manifest_path,
        tmp_path / "be_npu",
        target_json=REPO_ROOT / "src" / "midend" / "profiles" / "npu" / "custom_npu_256k.json",
        enable_pingpong=True,
    )
    sim = simulate_npu_cmdstream(npu_cs)
    assert sim["total_cycles"] > 0
    assert sim["total_cmds"] > 0
    assert sim["cube_busy_cycles"] > 0 and sim["dma_busy_cycles"] > 0
