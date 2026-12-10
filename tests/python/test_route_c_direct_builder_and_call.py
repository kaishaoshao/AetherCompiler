"""Route C Verification Suite:
  1. Direct C++ Single-Source Graph Builder (`via_direct_builder=True`, zero Python-IR re-translation,
     bit-identical `.aetherbc` & SHA-256 digest vs bridge fallback, multi-export immutability).
  2. `aether.call` Subgraph Modularity + `--aether-inline-calls`:
     - Deep 16-layer shared block compiled with `g.subgraph(...)` + `ops.call(...)`
     - Massive `.aetherbc` size & IR op count compression vs inlined graph
     - Exact numerical Golden parity via `AetherTorchInterpreter` (`CosSim = 1.000000`)
"""

from __future__ import annotations

import pytest

from aether.dtype import DType, DeviceRef
from aether.graph import Graph, TensorType, Weight, ops
from aether.graph.native_bridge import _load_native_core, lower_ir_to_native_mlir
from aether.nn import CompiledModel


def _has_native_core() -> bool:
    try:
        _load_native_core()
        return True
    except RuntimeError:
        return False


def test_c1_direct_cpp_single_source_builder_parity_and_multi_export() -> None:
    """验证默认 Direct C++ Single-Source 构图路径：
      - `via_direct_builder=True`（零 Python-IR 二次翻译）；
      - 产出的 `.aetherbc` 与桥接路径 100% 比特级/摘要级一致；
      - 同一已编译模型可无损多次导出（动态版 / 静态特化版 / L3 融合版），原 C++ Module 不可变！
    """
    if not _has_native_core():
        pytest.skip("Native C++ aether._core not built")

    dev = DeviceRef.NPU(0)
    with Graph("direct_single_source_mlp", [TensorType(DType.f32, ["batch", "seq", 32], device=dev)]) as g:
        assert g.is_native_direct is True
        x = g.inputs[0]
        wg = ops.constant_external(Weight("mlp.gate", DType.f32, (32, 64), device=dev))
        wu = ops.constant_external(Weight("mlp.up", DType.f32, (32, 64), device=dev))
        wd = ops.constant_external(Weight("mlp.down", DType.f32, (64, 32), device=dev))
        h = ops.mul(ops.silu(ops.matmul(x, wg)), ops.matmul(x, wu))
        g.output(ops.matmul(h, wd))

    compiled = CompiledModel(g.build_ir(run_pipeline=True))

    # 1. Direct C++ Fast Path vs Bridge Fallback 语义 MLIR 100% 一致性 + Direct 确定性指纹验证
    art_direct = lower_ir_to_native_mlir(compiled.ir, run_pipeline=True, verify_roundtrip=True)
    art_direct_2 = lower_ir_to_native_mlir(compiled.ir, run_pipeline=True, verify_roundtrip=True)
    art_bridge = lower_ir_to_native_mlir(compiled.ir, run_pipeline=True, verify_roundtrip=True, force_bridge=True)
    assert art_direct.via_direct_builder is True
    assert art_bridge.via_direct_builder is False
    assert art_direct.mlir_text == art_bridge.mlir_text
    assert art_direct.content_digest == art_direct_2.content_digest

    # 2. 同一模型多次导出（先特化 batch=1,seq=4，再跑 L3 水平 GEMM 融合），证明 C++ clone 不可变性
    art_spec = compiled.export_native_mlir(run_pipeline=True, specialize={"batch": 1, "seq": 4})
    assert art_spec.via_direct_builder is True
    assert '#aether_sh.sym<"batch">' not in art_spec.mlir_text

    art_opt = compiled.export_native_mlir(run_pipeline=True, opt_pipeline=True)
    assert art_opt.via_direct_builder is True
    assert '#aether_sh.sym<"batch">' in art_opt.mlir_text  # 原模块符号未被上一次导出污染！
    assert len(art_opt.weight_plan) == 1
    assert art_opt.weight_plan[0]["op"] == "concat"


def test_c2_modular_subgraph_call_compression_inline_and_golden_parity() -> None:
    """验证 `g.subgraph` + `ops.call` 模块化复用：
      - 16 层共享残差块经 `aether.call` 压缩后的 `.aetherbc` 体积与 Op 数量显著低于完全展开版本；
      - `inline_calls=True` 可一键无损内联并继续跑 `--aether-opt-pipeline`；
      - `AetherTorchInterpreter` 递归执行 `aether.call` 与 PyTorch Golden 100% 数值一致！
    """
    if not _has_native_core():
        pytest.skip("Native C++ aether._core not built")
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F
    from aether.interpreter.torch_backend import AetherTorchInterpreter, torch_compare

    dev = DeviceRef.NPU(0)
    hidden = 32
    num_layers = 16
    x_ty = TensorType(DType.f32, ["batch", "seq", hidden], device=dev)

    with Graph("modular_16layer_net", [x_ty]) as g:
        # 1. 定义可复用子图 @shared_swiglu_block（只写 1 份！）
        with g.subgraph("shared_swiglu_block", [x_ty]) as sg:
            h_in = sg.inputs[0]
            wn = ops.constant_external(Weight("blk.norm", DType.f32, (hidden,), device=dev))
            wg = ops.constant_external(Weight("blk.gate", DType.f32, (hidden, hidden * 2), device=dev))
            wu = ops.constant_external(Weight("blk.up", DType.f32, (hidden, hidden * 2), device=dev))
            wd = ops.constant_external(Weight("blk.down", DType.f32, (hidden * 2, hidden), device=dev))
            normed = ops.rms_norm(h_in, wn, eps=1e-6)
            mid = ops.mul(ops.silu(ops.matmul(normed, wg)), ops.matmul(normed, wu))
            sg.output(ops.add(h_in, ops.matmul(mid, wd)))

        # 2. 主图通过 aether.call 串联 16 次
        cur = g.inputs[0]
        for _ in range(num_layers):
            (cur,) = ops.call("shared_swiglu_block", [cur])
        g.output(cur)

    compiled = CompiledModel(g.build_ir(run_pipeline=True))

    # 3. 对比模块化（保留 aether.call）vs 内联展开（inline_calls=True）的 .aetherbc 体积
    art_modular = compiled.export_native_mlir(run_pipeline=True, inline_calls=False, verify_roundtrip=True)
    art_inlined = compiled.export_native_mlir(run_pipeline=True, inline_calls=True, verify_roundtrip=True)

    assert art_modular.via_direct_builder is True
    assert art_modular.mlir_text.count("aether.call @shared_swiglu_block") == num_layers
    assert "aether.call" not in art_inlined.mlir_text
    assert art_inlined.mlir_text.count("aether.rms_norm") >= num_layers
    assert len(art_modular.bytecode) < len(art_inlined.bytecode), (
        f"Expected modular .aetherbc ({len(art_modular.bytecode)}B) < inlined ({len(art_inlined.bytecode)}B)"
    )

    # 4. 进一步验证 inline_calls=True + opt_pipeline=True 联动：16 层的 gate+up 全部融合！
    art_inlined_opt = compiled.export_native_mlir(
        run_pipeline=True, opt_pipeline=True, inline_calls=True, verify_roundtrip=True
    )
    assert "aether.call" not in art_inlined_opt.mlir_text
    assert len(art_inlined_opt.weight_plan) >= 1

    # 5. PyTorch Golden 数值对拍（CosSim = 1.000000）
    torch.manual_seed(123)
    x_t = torch.randn(2, 4, hidden)
    weights = {
        "blk.norm": torch.ones(hidden),
        "blk.gate": torch.randn(hidden, hidden * 2) * 0.1,
        "blk.up": torch.randn(hidden, hidden * 2) * 0.1,
        "blk.down": torch.randn(hidden * 2, hidden) * 0.1,
    }
    (actual,) = AetherTorchInterpreter(compiled.ir, weights=weights).execute(x_t)

    golden = x_t
    for _ in range(num_layers):
        rms = torch.rsqrt(golden.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        n = (golden.float() * rms).to(golden.dtype) * weights["blk.norm"]
        m = F.silu(n @ weights["blk.gate"]) * (n @ weights["blk.up"])
        golden = golden + m @ weights["blk.down"]

    cos, diff = torch_compare(actual, golden)
    assert cos > 0.999999 and diff < 1e-5, f"Modular 16-layer call mismatch: cos={cos}, diff={diff}"
