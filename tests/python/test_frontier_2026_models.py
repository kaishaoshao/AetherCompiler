"""End-to-end tests for standardized 2026 frontier reference models:
  - Qwen4MoeForCausalLM (Qwen4-35B-A3B 40L 3:1 Gated DeltaNet / GQA + 256E 3D GroupedExpertSwiGLU)
  - DeepSeekV4ForCausalLM (DeepSeek-V4-Flash 43L & V4.1-Flash 40L FP8 UE8M0 MLA + HC)
  - KimiK3ForCausalLM (Kimi-K3.1-Pro 93L 3:1 KDA / MLA+DSA + MXFP4)
"""
from __future__ import annotations

from pathlib import Path

from aether.dtype import DType, DeviceRef
from aether.graph import TensorType
from aether.models import (
    DeepSeekV4Config,
    DeepSeekV4ForCausalLM,
    KimiK3Config,
    KimiK3ForCausalLM,
    Qwen4MoeConfig,
    Qwen4MoeForCausalLM,
)
from aether.analysis.analyzer import analyze_aetherbc
from aether.weights import extract_weight_plan


def _has_torch() -> bool:
    try:
        import torch  # noqa: F401
        return True
    except ImportError:
        return False


def test_qwen4_moe_full_40l_native_bc_and_tiny_execution(tmp_path: Path):
    dev = DeviceRef.NPU(0)
    # 1. Full 40-layer Qwen4-35B-A3B native MLIR-19 compile + opt + analyzer
    cfg_full = Qwen4MoeConfig()
    cm_full = Qwen4MoeForCausalLM(cfg_full, dtype=DType.bf16, device=dev).compile(
        TensorType(DType.i64, ["batch", "seq_len"], device=dev),
        name="qwen4_35b_a3b_full",
    )
    bc_path = tmp_path / "qwen4_35b_a3b_full.aetherbc"
    art = cm_full.export_aetherbc(bc_path, opt_pipeline=True)
    assert "aether.grouped_matmul" in art.mlir_text
    assert "aether.transpose" not in art.mlir_text

    plan = extract_weight_plan(bc_path)
    # 40 layers * 2 3D expert weights (#transpose_0_2_1) + 10 full-attn layers horizontal QKV fusions
    trans_3d = [e for e in plan if e["op"] == "transpose" and e["perm"] == [0, 2, 1]]
    assert len(trans_3d) == 80

    rep = analyze_aetherbc(bc_path, sym_bindings={"batch": 1, "seq_len": 32})
    assert rep.flops_by_category.get("moe", 0) > 0
    assert rep.total_weight_bytes > 60 * (1024**3)  # ~65+ GB BF16 with 256 experts x 40L

    # 2. Tiny 4-layer functional execution in PyTorch backend
    if _has_torch():
        import torch
        from aether.interpreter.torch_backend import AetherTorchInterpreter

        cfg_t = Qwen4MoeConfig.tiny()
        cm_t = Qwen4MoeForCausalLM(cfg_t, dtype=DType.f32, device=dev).compile(
            TensorType(DType.i64, ["batch", "seq_len"], device=dev),
            name="qwen4_tiny",
        )
        torch.manual_seed(0)
        weights = {}
        for name, ty in cm_t.ir.external_weights.items():
            shp = tuple(int(d.value) for d in ty.shape)
            weights[name] = torch.randn(shp, dtype=torch.float32) * 0.05
        toks = torch.randint(0, cfg_t.vocab_size, (2, 5), dtype=torch.long)
        (logits,) = AetherTorchInterpreter(cm_t.ir, weights=weights, device="cpu").execute(toks)
        assert tuple(logits.shape) == (2, 5, cfg_t.vocab_size)
        assert torch.isfinite(logits).all()


def test_deepseek_v4_and_v41_full_native_bc_and_tiny_execution(tmp_path: Path):
    dev = DeviceRef.NPU(0)
    # 1. Full 43L DeepSeek-V4-Flash & 40L DeepSeek-V4.1-Flash native MLIR-19 opt + quant-transpose folding
    for tag, cfg in [("ds4_flash_43l", DeepSeekV4Config.v4_flash()), ("ds41_flash_40l", DeepSeekV4Config.v41_flash())]:
        cm = DeepSeekV4ForCausalLM(cfg, act_dtype=DType.bf16, device=dev).compile(
            TensorType(DType.i64, ["batch", "seq_len"], device=dev),
            name=tag,
        )
        bc_path = tmp_path / f"{tag}.aetherbc"
        art = cm.export_aetherbc(bc_path, opt_pipeline=True)
        assert "!aether.fp8_e8m0fnu" in art.mlir_text
        # FoldQuantDequantizeTransposePattern folds EVERY single FP8 UE8M0 transpose offline!
        assert "aether.transpose" not in art.mlir_text
        plan = extract_weight_plan(bc_path)
        # 6 FP8BlockLinear per layer * 2 tensors (qweight + UE8M0 scale)
        assert len(plan) == 6 * cfg.num_hidden_layers * 2
        rep = analyze_aetherbc(bc_path, sym_bindings={"batch": 1, "seq_len": 16})
        assert rep.weight_plan_entries == len(plan)

    # 2. Tiny 2-layer functional execution in PyTorch backend with real FP8 + UE8M0 uint8 scales
    if _has_torch():
        import torch
        from aether.interpreter.torch_backend import AetherTorchInterpreter

        cfg_t = DeepSeekV4Config.tiny()
        cm_t = DeepSeekV4ForCausalLM(cfg_t, act_dtype=DType.f32, device=dev).compile(
            TensorType(DType.i64, ["batch", "seq_len"], device=dev),
            name="ds4_tiny",
        )
        torch.manual_seed(1)
        weights = {}
        for name, ty in cm_t.ir.external_weights.items():
            shp = tuple(int(d.value) for d in ty.shape)
            if ty.dtype == DType.fp8_e4m3fn:
                weights[name] = (torch.randn(shp) * 0.5).to(torch.float8_e4m3fn)
            elif ty.dtype == DType.fp8_e8m0fnu:
                weights[name] = torch.full(shp, 125, dtype=torch.uint8)  # 2^-2 = 0.25
            else:
                weights[name] = torch.randn(shp, dtype=torch.float32) * 0.05
        toks = torch.randint(0, cfg_t.vocab_size, (2, 4), dtype=torch.long)
        (logits,) = AetherTorchInterpreter(cm_t.ir, weights=weights, device="cpu").execute(toks)
        assert tuple(logits.shape) == (2, 4, cfg_t.vocab_size)
        assert torch.isfinite(logits).all()


def test_kimi_k31_pro_93l_native_bc_and_tiny_execution(tmp_path: Path):
    dev = DeviceRef.NPU(0)
    # 1. Full 93-layer Kimi-K3.1-Pro with logical fp4_e2m1fn + fp8_e8m0fnu
    cfg_full = KimiK3Config.k31_pro()
    cm_full = KimiK3ForCausalLM(cfg_full, packed_u8=False, act_dtype=DType.bf16, device=dev).compile(
        TensorType(DType.i64, ["batch", "seq_len"], device=dev),
        name="kimi_k31_pro_93l",
    )
    bc_path = tmp_path / "kimi_k31_pro_93l.aetherbc"
    art = cm_full.export_aetherbc(bc_path, opt_pipeline=True)
    assert "!aether.fp4_e2m1fn" in art.mlir_text
    assert "!aether.fp8_e8m0fnu" in art.mlir_text
    rep = analyze_aetherbc(bc_path, sym_bindings={"batch": 1, "seq_len": 16})
    assert rep.total_ops > 1000
    assert rep.total_weight_bytes > 0

    # 2. Tiny 4-layer functional execution in PyTorch backend with packed u8 MXFP4 + UE8M0 scales
    if _has_torch():
        import torch
        from aether.interpreter.torch_backend import AetherTorchInterpreter

        cfg_t = KimiK3Config.tiny()
        cm_t = KimiK3ForCausalLM(cfg_t, packed_u8=True, act_dtype=DType.f32, device=dev).compile(
            TensorType(DType.i64, ["batch", "seq_len"], device=dev),
            name="kimi_tiny",
        )
        torch.manual_seed(2)
        weights = {}
        for name, ty in cm_t.ir.external_weights.items():
            shp = tuple(int(d.value) for d in ty.shape)
            if ty.dtype == DType.u8:
                weights[name] = torch.randint(0, 256, shp, dtype=torch.uint8)
            elif ty.dtype == DType.fp8_e8m0fnu:
                weights[name] = torch.full(shp, 123, dtype=torch.uint8)  # 2^-4 = 0.0625
            else:
                weights[name] = torch.randn(shp, dtype=torch.float32) * 0.05
        toks = torch.randint(0, cfg_t.vocab_size, (2, 4), dtype=torch.long)
        (logits,) = AetherTorchInterpreter(cm_t.ir, weights=weights, device="cpu").execute(toks)
        assert tuple(logits.shape) == (2, 4, cfg_t.vocab_size)
        assert torch.isfinite(logits).all()
