"""Route 1 verification: 2026 frontier types (fp8_e8m0fnu, fp4_e2m1fn),
quant-transpose folding through aether.quant.dequantize, MXFP4 dequantization,
and 3D fused-expert aether.grouped_matmul (dual-interpreter + native MLIR-19 .aetherbc + analyzer).
"""
from __future__ import annotations

import math
from pathlib import Path

import pytest

from aether.dtype import DType, DeviceRef
from aether.graph import Graph, TensorType, Weight, ops
from aether.interpreter import AetherInterpreter, RefTensor
from aether.nn import CompiledModel, FP8BlockLinear, GroupedExpertSwiGLU, MXFP4Linear
from aether.analysis.analyzer import analyze_aetherbc
from aether.weights import apply_weight_plan, extract_weight_plan


def _has_torch() -> bool:
    try:
        import torch  # noqa: F401
        return True
    except ImportError:
        return False


def test_fp8_ue8m0_quant_transpose_folding_and_packer_native(tmp_path: Path):
    """DeepSeek-V4/V4.1 style FP8 E4M3FN + UE8M0 scale:
    1) Native MLIR-19 emits `!aether.fp8_e8m0fnu` and round-trips `.aetherbc`;
    2) `--aether-opt-pipeline` pierces `aether.quant.dequantize` to fold `transpose([1, 0])`
       offline into BOTH qweight and UE8M0 scale, swapping group_shape [64, 32] -> [32, 64];
    3) `apply_weight_plan` packs both tensors offline and yields bit-exact outputs!
    """
    dev = DeviceRef.NPU(0)
    lin = FP8BlockLinear(
        in_features=64,
        out_features=128,
        weight_name="layers.0.attn.wq_a.weight",
        scale_inv_name="layers.0.attn.wq_a.scale",
        block_size=(64, 32),
        act_dtype=DType.f32,
        scale_dtype=DType.fp8_e8m0fnu,
        device=dev,
    )
    cm = lin.compile(TensorType(DType.f32, ["batch", "seq_len", 64], device=dev), name="ds4_ue8m0")
    bc_path = tmp_path / "ds4_ue8m0.aetherbc"
    art = cm.export_aetherbc(bc_path, opt_pipeline=True)

    assert "!aether.fp8_e8m0fnu" in art.mlir_text
    assert "aether.transpose" not in art.mlir_text
    assert "array<i64: 32, 64>" in art.mlir_text

    plan = extract_weight_plan(bc_path)
    dsts = {e["dst"] for e in plan}
    assert "layers.0.attn.wq_a.weight#transpose_1_0" in dsts
    assert "layers.0.attn.wq_a.scale#transpose_1_0" in dsts

    # Pure-Python interpreter parity before vs after weight_plan folding!
    qw_raw = RefTensor([float(((i * 7 + 3) % 13) - 6) * 0.25 for i in range(128 * 64)], (128, 64))
    sc_raw = RefTensor([125.0, 126.0, 127.0, 128.0], (2, 2))  # UE8M0 exponents -> 2^-2..2^1
    x_in = RefTensor([float((i % 9) - 4) * 0.5 for i in range(2 * 3 * 64)], (2, 3, 64))
    (y_orig,) = AetherInterpreter(
        cm.ir,
        weights={"layers.0.attn.wq_a.weight": qw_raw, "layers.0.attn.wq_a.scale": sc_raw},
    ).execute(x_in)

    # Verify numpy/packer offline transform matches folded dequantize directly
    import numpy as np

    np_raw = {
        "layers.0.attn.wq_a.weight": np.array(qw_raw.data, dtype=np.float32).reshape(128, 64),
        "layers.0.attn.wq_a.scale": np.array(sc_raw.data, dtype=np.uint8).reshape(2, 2),
    }
    np_packed = apply_weight_plan(np_raw, plan, drop_consumed=True)
    assert np_packed["layers.0.attn.wq_a.weight#transpose_1_0"].shape == (64, 128)
    assert np_packed["layers.0.attn.wq_a.scale#transpose_1_0"].shape == (2, 2)

    qw_t = np_packed["layers.0.attn.wq_a.weight#transpose_1_0"]
    sc_t = np.power(2.0, np_packed["layers.0.attn.wq_a.scale#transpose_1_0"].astype(np.float32) - 127.0)
    # Swapped group_shape = (32, 64)
    w_folded = qw_t * np.repeat(np.repeat(sc_t, 32, axis=0), 64, axis=1)
    y_folded = np.array(x_in.data, dtype=np.float32).reshape(2, 3, 64) @ w_folded
    max_diff = float(np.max(np.abs(np.array(y_orig.data).reshape(2, 3, 128) - y_folded)))
    assert max_diff < 1e-4

    # Analyzer must understand fp8_e8m0fnu cleanly
    rep = analyze_aetherbc(bc_path, sym_bindings={"batch": 2, "seq_len": 3})
    assert rep.weight_plan_entries == 2
    assert rep.total_weight_bytes == 128 * 64 * 1 + 2 * 2 * 1


def test_mxfp4_linear_native_bc_and_dual_interpreter(tmp_path: Path):
    """OCP MXFP4 (fp4_e2m1fn + fp8_e8m0fnu, group=32) native bytecode + exact E2M1FN math."""
    dev = DeviceRef.NPU(0)
    # Logical fp4_e2m1fn declaration (verifies 0.5-byte accounting in analyzer!)
    lin_logical = MXFP4Linear(
        in_features=64,
        out_features=16,
        weight_name="expert.mxfp4.w",
        scale_name="expert.mxfp4.s",
        group_size=32,
        packed_u8=False,
        act_dtype=DType.f32,
        device=dev,
    )
    cm_log = lin_logical.compile(TensorType(DType.f32, ["M", 64], device=dev), name="mxfp4_logical")
    bc_log = tmp_path / "mxfp4_log.aetherbc"
    art_log = cm_log.export_aetherbc(bc_log, opt_pipeline=False)
    assert "!aether.fp4_e2m1fn" in art_log.mlir_text
    assert "!aether.fp8_e8m0fnu" in art_log.mlir_text
    rep_log = analyze_aetherbc(bc_log, sym_bindings={"M": 8})
    # 16*64 * 0.5B (512B) + 16*2 * 1B (32B) = 544B
    assert rep_log.total_weight_bytes == 512 + 32

    # Packed u8 MXFP4 execution in pure-Python AetherInterpreter (+ PyTorch if installed)
    lin_packed = MXFP4Linear(
        in_features=64,
        out_features=8,
        weight_name="expert.mxfp4.packed",
        scale_name="expert.mxfp4.scale",
        group_size=32,
        packed_u8=True,
        act_dtype=DType.f32,
        device=dev,
    )
    cm_p = lin_packed.compile(TensorType(DType.f32, [2, 64], device=dev), name="mxfp4_packed")
    lut = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]
    packed_bytes = [((i * 5 + 1) & 0x0F) | ((((i * 3 + 2) & 0x0F)) << 4) for i in range(8 * 32)]
    scales_e8m0 = [126 + (i % 3) for i in range(8 * 2)]
    x_vals = [float((i % 7) - 3) * 0.25 for i in range(2 * 64)]

    (y_py,) = AetherInterpreter(
        cm_p.ir,
        weights={
            "expert.mxfp4.packed": RefTensor([float(b) for b in packed_bytes], (8, 32)),
            "expert.mxfp4.scale": RefTensor([float(s) for s in scales_e8m0], (8, 2)),
        },
    ).execute(RefTensor(x_vals, (2, 64)))

    # Reference math
    w_ref = []
    for r in range(8):
        row = []
        for b_i in range(32):
            bv = packed_bytes[r * 32 + b_i]
            row.append(lut[bv & 0x0F])
            row.append(lut[(bv >> 4) & 0x0F])
        for c in range(64):
            row[c] *= 2.0 ** (scales_e8m0[r * 2 + (c // 32)] - 127.0)
        w_ref.append(row)

    for m in range(2):
        for n in range(8):
            ref = sum(x_vals[m * 64 + k] * w_ref[n][k] for k in range(64))
            assert math.isclose(y_py.data[m * 8 + n], ref, rel_tol=1e-5, abs_tol=1e-5)

    if _has_torch():
        import torch
        from aether.interpreter.torch_backend import AetherTorchInterpreter, torch_compare

        (y_pt,) = AetherTorchInterpreter(
            cm_p.ir,
            weights={
                "expert.mxfp4.packed": torch.tensor(packed_bytes, dtype=torch.uint8).reshape(8, 32),
                "expert.mxfp4.scale": torch.tensor(scales_e8m0, dtype=torch.uint8).reshape(8, 2),
            },
        ).execute(torch.tensor(x_vals, dtype=torch.float32).reshape(2, 64))
        cos, diff = torch_compare(y_pt, torch.tensor(y_py.data, dtype=torch.float32).reshape(2, 8))
        assert cos > 0.999999 and diff < 1e-5


def test_grouped_matmul_and_3d_moe_swiglu_e2e(tmp_path: Path):
    """3D fused-expert MoE SwiGLU (`GroupedExpertSwiGLU`) with empty experts,
    3D `#transpose_0_2_1` folding into `aether.weight_plan`, dual-interpreter parity,
    and active MoE FLOPs in `aether-analyze`!
    """
    dev = DeviceRef.NPU(0)
    num_e, h, inter = 4, 16, 12
    moe = GroupedExpertSwiGLU(
        num_experts=num_e,
        hidden_size=h,
        intermediate_size=inter,
        gate_up_name="layers.0.mlp.experts.gate_up_proj",
        down_name="layers.0.mlp.experts.down_proj",
        dtype=DType.f32,
        transposed_weights=True,
        device=dev,
    )
    cm = moe.compile(
        TensorType(DType.f32, ["M", h], device=dev),
        TensorType(DType.i32, [num_e + 1], device=dev),
        name="qwen4_grouped_moe",
    )
    bc_path = tmp_path / "qwen4_grouped_moe.aetherbc"
    art = cm.export_aetherbc(bc_path, opt_pipeline=True)

    # 3D transposes folded completely into weight_plan!
    assert "aether.grouped_matmul" in art.mlir_text
    assert "aether.transpose" not in art.mlir_text
    plan = extract_weight_plan(bc_path)
    assert len(plan) == 2
    assert all(e["perm"] == [0, 2, 1] for e in plan)

    # Analyzer active MoE FLOPs = 2*M*H*(2*inter) + 2*M*inter*H = 6*M*H*inter (independent of E!)
    rep = analyze_aetherbc(bc_path, sym_bindings={"M": 6})
    assert rep.flops_by_category["moe"] == 2 * 6 * h * (2 * inter) + 2 * 6 * inter * h
    assert rep.total_weight_bytes == (num_e * 2 * inter * h + num_e * h * inter) * 4

    # Skewed routing with an EMPTY expert (expert 1 gets 0 tokens): offsets = [0, 2, 2, 5, 6]
    import numpy as np

    rng = np.random.default_rng(42)
    x_np = rng.standard_normal((6, h)).astype(np.float32)
    w_gu_np = rng.standard_normal((num_e, 2 * inter, h)).astype(np.float32) * 0.2
    w_dn_np = rng.standard_normal((num_e, h, inter)).astype(np.float32) * 0.2
    offs_list = [0, 2, 2, 5, 6]

    (y_py,) = AetherInterpreter(
        cm.ir,
        weights={
            "layers.0.mlp.experts.gate_up_proj": RefTensor(w_gu_np.reshape(-1).tolist(), w_gu_np.shape),
            "layers.0.mlp.experts.down_proj": RefTensor(w_dn_np.reshape(-1).tolist(), w_dn_np.shape),
        },
    ).execute(
        RefTensor(x_np.reshape(-1).tolist(), x_np.shape),
        RefTensor([float(v) for v in offs_list], (num_e + 1,)),
    )

    # Golden NumPy per-expert reference
    y_ref = np.zeros((6, h), dtype=np.float32)
    for e in range(num_e):
        s, t = offs_list[e], offs_list[e + 1]
        if t == s:
            continue
        gu = x_np[s:t] @ w_gu_np[e].T
        g, u = gu[:, :inter], gu[:, inter:]
        hid = (g / (1.0 + np.exp(-g))) * u
        y_ref[s:t] = hid @ w_dn_np[e].T

    assert float(np.max(np.abs(np.array(y_py.data).reshape(6, h) - y_ref))) < 1e-4

    if _has_torch():
        import torch
        from aether.interpreter.torch_backend import AetherTorchInterpreter, torch_compare

        (y_pt,) = AetherTorchInterpreter(
            cm.ir,
            weights={
                "layers.0.mlp.experts.gate_up_proj": torch.from_numpy(w_gu_np),
                "layers.0.mlp.experts.down_proj": torch.from_numpy(w_dn_np),
            },
        ).execute(torch.from_numpy(x_np), torch.tensor(offs_list, dtype=torch.int32))
        cos, diff = torch_compare(y_pt, torch.from_numpy(y_ref))
        assert cos > 0.999999 and diff < 1e-5
