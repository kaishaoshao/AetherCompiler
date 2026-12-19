"""Native C++ MLIR-19 + nanobind `aether._core` end-to-end integration tests."""

from __future__ import annotations

from pathlib import Path
import sys

import pytest


def _import_native_core():
    # 优先尝试已安装的 aether._core，若在仓库开发模式则自动探测 build/src/frontend/bindings/
    try:
        import aether._core as core  # type: ignore[import-not-found]
        return core
    except ImportError:
        build_bindings = Path(__file__).resolve().parents[2] / "build" / "bindings"
        if build_bindings.is_dir() and list(build_bindings.glob("_core*.so")):
            if str(build_bindings) not in sys.path:
                sys.path.insert(0, str(build_bindings))
            import _core as core  # type: ignore[import-not-found]
            return core
    pytest.skip("Native C++ extension aether._core not built yet")


def test_native_core_build_pipeline_bytecode_and_idempotency() -> None:
    """验证 Python -> nanobind -> C++ MLIR-19 构图、降阶、.aetherbc 字节码往返与幂等性。"""
    core = _import_native_core()
    ctx = core.Context()
    gb = core.GraphBuilder(ctx, "native_linear_bias", ["batch"])

    x = gb.add_input_tensor(["batch", "16"], "f32", "npu", 0, "user_model.py", 42)
    w = gb.emit_constant_external("fc.weight", ["16", "32"], "f32", "npu", 0, "user_model.py", 43)
    b = gb.emit_constant_external("fc.bias", ["32"], "f32", "npu", 0, "user_model.py", 44)
    mm = gb.emit_relaxed_matmul(x, w, ["batch", "32"], "f32", "npu", 0, "user_model.py", 45)
    y = gb.emit_relaxed_add(mm, b, ["batch", "32"], "f32", "npu", 0, "user_model.py", 46)
    gb.finalize_outputs([y], "user_model.py", 47)

    # 1. 运行 C++ MLIR 前端流水线 (LegalizeRelaxedOps + ValidateDevices + Canonicalizer + CSE)
    gb.run_frontend_pipeline()
    ir_once = gb.dump_ir()
    digest_once = gb.content_digest()

    assert "aether_r." not in ir_once
    assert "aether.matmul" in ir_once
    assert "aether.broadcast_to" in ir_once
    assert "aether.add" in ir_once
    assert '#aether_sh.sym<"batch">' in ir_once
    assert len(digest_once) == 64

    # 2. 幂等性验证：二次运行前端流水线，IR 与 SHA-256 指纹必须比特级一致
    gb.run_frontend_pipeline()
    assert gb.dump_ir() == ir_once
    assert gb.content_digest() == digest_once

    # 3. .aetherbc MLIR Bytecode 序列化与 C++ 无损反序列化往返验证
    bc = gb.to_bytecode()
    assert isinstance(bc, bytes) and len(bc) > 16
    assert bc[:4] == b"ML\xefR"  # 标准 MLIR Bytecode 魔数

    reloaded_ir, reloaded_digest = core.verify_bytecode(ctx, bc)
    assert reloaded_ir == ir_once
    assert reloaded_digest == digest_once


def test_native_core_rejects_cross_device_without_transfer() -> None:
    """负向契约测试：跨设备操作数未插 aether.transfer 时，C++ 流水线必须明确报错。"""
    core = _import_native_core()
    ctx = core.Context()
    gb = core.GraphBuilder(ctx, "bad_cross_dev", ["batch"])

    x = gb.add_input_tensor(["batch", "8"], "f32", "npu", 0, "bad.py", 10)
    b = gb.emit_constant_external("bias", ["8"], "f32", "cpu", 0, "bad.py", 11)
    y = gb.emit_relaxed_add(x, b, ["batch", "8"], "f32", "npu", 0, "bad.py", 12)
    gb.finalize_outputs([y], "bad.py", 13)

    with pytest.raises(RuntimeError, match="Aether frontend pipeline failed"):
        gb.run_frontend_pipeline()
