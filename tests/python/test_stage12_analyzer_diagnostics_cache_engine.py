"""Stage 1 + Stage 2 Commercial Hardening Verification Suite:
  1. Direct `.aetherbc` Co-Design Static Analyzer (`analyze_aetherbc` + SSA Liveness Peak SRAM + Multi-NPU Comm + `aether-analyze` CLI)
  2. Source-Highlighted Compiler Diagnostics (`AetherCompileError` capturing C++ MLIR-19 `ScopedDiagCapture` + user file/line snippet + fix hint)
  3. Hardened `CompileCache` (ABI fingerprint invalidation + LRU disk quota eviction + stats/clear)
  4. Zero-Dependency Pure-Python `AetherInterpreter` (`engine.py`) full op parity (incl. math, reduction, layer_norm, concat, slice, collectives, recursive `aether.call`)
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys
import time

import pytest

from aether.cache import CompileCache
from aether.diagnostics import AetherCompileError, format_compiler_diagnostic
from aether.dtype import DType, DeviceRef
from aether.graph import Graph, TensorType, Weight, ops
from aether.graph.native_bridge import _load_native_core, lower_ir_to_native_mlir
from aether.interpreter.array_ops import RefTensor
from aether.interpreter.engine import AetherInterpreter
from aether.nn import CompiledModel
from aether.analysis import (
    VIRTUAL_NPU_CLUSTER_8X,
    VIRTUAL_NPU_EDGE,
    VIRTUAL_NPU_V0,
    analyze_aetherbc,
)


def _has_native_core() -> bool:
    try:
        _load_native_core()
        return True
    except RuntimeError:
        return False


def test_stage1_aetherbc_codesign_analyzer_sram_liveness_comm_and_cli(tmp_path: Path) -> None:
    """验证直接从 `.aetherbc` 二进制分析全算子 FLOPs、SSA Liveness 峰值激活显存、SRAM 溢出检测、多卡通信量与 CLI。"""
    if not _has_native_core():
        pytest.skip("Native C++ aether._core not built")

    # 1. 构建 2-NPU Tensor-Parallel SwiGLU 图（包含 matmul + silu + mul + all_reduce）
    d0, d1 = DeviceRef.NPU(0), DeviceRef.NPU(1)
    h, inter = 512, 1024
    with Graph(
        "tp2_swiglu_codesign",
        [
            TensorType(DType.f32, ["batch", "seq_len", h], device=d0),
            TensorType(DType.f32, ["batch", "seq_len", h], device=d1),
        ],
    ) as g:
        x0, x1 = g.inputs[0], g.inputs[1]
        partials = []
        for idx, (x, dev) in enumerate([(x0, d0), (x1, d1)]):
            wg = ops.constant_external(Weight(f"tp{idx}.gate", DType.f32, (h, inter), device=dev))
            wu = ops.constant_external(Weight(f"tp{idx}.up", DType.f32, (h, inter), device=dev))
            wd = ops.constant_external(Weight(f"tp{idx}.down", DType.f32, (inter, h), device=dev))
            mid = ops.mul(ops.silu(ops.matmul(x, wg)), ops.matmul(x, wu))
            partials.append(ops.matmul(mid, wd))
        y0, y1 = ops.all_reduce(partials, reduce_op="sum")
        g.output(y0, y1)

    compiled = CompiledModel(g.build_ir(run_pipeline=True))
    art = compiled.export_native_mlir(run_pipeline=True, opt_pipeline=True, verify_roundtrip=True)
    bc_path = art.save_bytecode(tmp_path / "tp2_swiglu.aetherbc")

    # 2. 直接吃 .aetherbc 分析（零源码依赖！）
    rep_v0 = analyze_aetherbc(bc_path, {"batch": 4, "seq_len": 128}, target=VIRTUAL_NPU_V0)
    rep_edge = analyze_aetherbc(bc_path, {"batch": 4, "seq_len": 128}, target=VIRTUAL_NPU_EDGE)
    rep_cluster = analyze_aetherbc(bc_path, {"batch": 4, "seq_len": 128}, target=VIRTUAL_NPU_CLUSTER_8X)

    assert rep_v0.graph_name == "tp2_swiglu_codesign"
    assert rep_v0.total_flops > 0 and rep_v0.flops_by_category["matmul"] > 0
    assert rep_v0.total_weight_bytes == 2 * (3 * h * inter * 4)
    assert rep_v0.peak_activation_bytes > 0
    assert rep_v0.comm_bytes == 4 * 128 * h * 4  # 2-rank ring all_reduce: 2*(2-1)/2 * B = B
    assert rep_v0.weight_plan_entries == 2  # 2 ranks each fused gate+up
    assert rep_v0.fits_in_sram is True  # fits in 32MB V0 SRAM
    assert rep_edge.fits_in_sram is False  # spills 8MB Edge SRAM!
    assert rep_cluster.est_total_ms < rep_v0.est_total_ms

    # 3. 验证 CLI `python -m aether.analysis.analyzer --bytecode ... --json`
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "aether.analysis.analyzer",
            "--bytecode",
            str(bc_path),
            "--bind",
            "batch=2,seq_len=64",
            "--target",
            "v0",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    parsed = json.loads(proc.stdout)
    assert parsed["graph_name"] == "tp2_swiglu_codesign"
    assert parsed["comm_bytes"] == 2 * 64 * h * 4


def test_stage2_source_highlighted_diagnostics_from_cpp_mlir19() -> None:
    """验证 C++ MLIR-19 ScopedDiagCapture 捕获真实报错行号，并渲染带 Python 源码高亮与修复建议的 AetherCompileError。"""
    if not _has_native_core():
        pytest.skip("Native C++ aether._core not built")

    d0, d1 = DeviceRef.NPU(0), DeviceRef.NPU(1)
    with Graph(
        "diag_cross_dev",
        [TensorType(DType.f32, [4, 8], device=d0), TensorType(DType.f32, [4, 8], device=d1)],
    ) as g:
        bad_add = ops.add(g.inputs[0], g.inputs[1])  # 故意跨设备相加，触发 C++ ValidateDevices 报错
        g.output(bad_add)

    raw_ir = g.build_ir(run_pipeline=False)
    with pytest.raises(AetherCompileError) as exc_info:
        lower_ir_to_native_mlir(raw_ir, run_pipeline=True)

    msg = str(exc_info.value)
    assert "cross-device" in msg.lower()
    assert "test_stage12_analyzer_diagnostics_cache_engine.py" in msg
    assert "ops.add(g.inputs[0], g.inputs[1])" in msg
    assert "^" in msg
    assert "= help:" in msg and "ops.transfer" in msg

    # 同时验证纯文本诊断格式化器对 matmul K 维错误给出建议
    fmt = format_compiler_diagnostic("aether.matmul K-dim mismatch at /tmp/fake.py:10: 16 vs 32")
    assert "= help:" in fmt and "transpose" in fmt


def test_stage2_compile_cache_abi_invalidation_and_lru_eviction(tmp_path: Path) -> None:
    """验证 CompileCache 绑定 dialect_abi 自动失效、LRU 磁盘配额淘汰与统计接口。"""
    if not _has_native_core():
        pytest.skip("Native C++ aether._core not built")

    dev = DeviceRef.NPU(0)
    irs = []
    for dim_n in (16, 32, 64):
        with Graph(f"cache_lru_{dim_n}", [TensorType(DType.f32, ["batch", dim_n], device=dev)]) as g:
            w = ops.constant_external(Weight(f"w_{dim_n}", DType.f32, (dim_n, dim_n), device=dev))
            g.output(ops.silu(ops.matmul(g.inputs[0], w)))
        irs.append(g.build_ir(run_pipeline=True))

    # 1. 验证 ABI 版本变更会自动产生全新缓存键（杜绝旧版 .aetherbc 脏复用）
    cache_abi = CompileCache(tmp_path / "abi_cache")
    k_v1 = cache_abi.compute_key(irs[0], abi_override={"aether": "1.0", "aether_sh": "1.0"})
    k_v2 = cache_abi.compute_key(irs[0], abi_override={"aether": "2.0", "aether_sh": "1.0"})
    assert k_v1 != k_v2

    # 2. 验证极小配额触发 LRU 淘汰：写入 3 个条目后仅保留最近使用的条目，且淘汰计数 > 0
    cache_lru = CompileCache(tmp_path / "lru_cache", max_size_mb=0.0025)
    r0 = cache_lru.get_or_compile(irs[0])
    time.sleep(0.02)
    r1 = cache_lru.get_or_compile(irs[1])
    time.sleep(0.02)
    r2 = cache_lru.get_or_compile(irs[2])

    stats = cache_lru.get_stats()
    assert stats["misses"] == 3
    assert stats["evictions"] >= 1
    assert r2.bytecode_path.exists()
    assert not r0.bytecode_path.exists()  # 最老条目已被 LRU 自动淘汰
    assert cache_lru.clear() >= 1
    assert cache_lru.get_stats()["entries"] == 0


def test_stage2_zero_dependency_engine_full_op_parity() -> None:
    """验证零 PyTorch/NumPy 依赖的纯 Python AetherInterpreter 完整支持全部新算子与递归 aether.call。"""
    d0, d1 = DeviceRef.NPU(0), DeviceRef.NPU(1)
    x_ty = TensorType(DType.f32, ["batch", 4], device=d0)

    # 1. 数学/规约/LayerNorm/Concat/Slice + 模块化 aether.call
    with Graph("pure_py_all_ops", [x_ty]) as g:
        with g.subgraph("math_blk", [x_ty]) as sg:
            x = sg.inputs[0]
            w = ops.constant_external(Weight("ln.w", DType.f32, (4,), device=d0))
            b = ops.constant_external(Weight("ln.b", DType.f32, (4,), device=d0))
            h = ops.layer_norm(x, w, b, eps=1e-5)
            p0 = ops.slice_axis(h, axis=1, start=0, end=2)
            p1 = ops.slice_axis(h, axis=1, start=2, end=4)
            c = ops.concat([ops.sigmoid(p0), ops.tanh(p1)], axis=1)
            sg.output(ops.exp(ops.neg(ops.relu(c))))

        (y,) = ops.call("math_blk", [g.inputs[0]])
        out = ops.reduce_mean(y, axis=1, keepdims=True)
        g.output(out)

    ir = g.build_ir(run_pipeline=True)
    x_rt = RefTensor([1.0, -2.0, 0.5, 3.0, -1.0, 0.0, 2.0, -0.5], (2, 4))
    weights = {
        "ln.w": RefTensor([1.0, 1.0, 1.0, 1.0], (4,)),
        "ln.b": RefTensor([0.0, 0.0, 0.0, 0.0], (4,)),
    }
    (res,) = AetherInterpreter(ir, weights=weights).execute(x_rt)
    assert res.shape == (2, 1)
    assert all(0.0 < v <= 1.0 for v in res.data)

    # 2. 多卡集合通信 AllToAll + AllReduce 纯 Python 执行验证
    with Graph(
        "pure_py_collectives",
        [TensorType(DType.f32, [2, 2], device=d0), TensorType(DType.f32, [2, 2], device=d1)],
    ) as gc:
        a0, a1 = ops.all_to_all([gc.inputs[0], gc.inputs[1]], split_axis=0, concat_axis=0)
        r0, r1 = ops.all_reduce([a0, a1], reduce_op="sum")
        gc.output(r0, r1)

    ir_c = gc.build_ir(run_pipeline=True)
    t0 = RefTensor([1.0, 2.0, 3.0, 4.0], (2, 2))
    t1 = RefTensor([10.0, 20.0, 30.0, 40.0], (2, 2))
    o0, o1 = AetherInterpreter(ir_c, weights={}).execute(t0, t1)
    # a0 = [[1,2],[10,20]], a1 = [[3,4],[30,40]] -> sum = [[4,6],[40,60]]
    assert o0.shape == (2, 2) and o1.shape == (2, 2)
    assert all(math.isclose(a, b) for a, b in zip(o0.data, [4.0, 6.0, 40.0, 60.0]))
    assert o0.data == o1.data
