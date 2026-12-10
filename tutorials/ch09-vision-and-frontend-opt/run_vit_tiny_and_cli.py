"""Chapter 09 实战：真实视觉模型 vit-tiny-patch16-224 + 原生 C++ MLIR-19 `.aetherbc` + CLI 打包。"""

from __future__ import annotations

import os
from pathlib import Path
import time

os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")

import torch
import torch.nn.functional as F

from aether.dtype import DType, DeviceRef
from aether.graph import TensorType
from aether.interpreter import AetherTorchInterpreter, torch_compare
from aether.models.vit import ViTConfig, ViTForImageClassification, load_vit_weights
from aether.models.whisper.custom_ops import whisper_mha_reference


def _ln(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor, eps: float) -> torch.Tensor:
    return F.layer_norm(x.float(), (x.shape[-1],), weight=w.float(), bias=b.float(), eps=eps).to(x.dtype)


def run_vit_pytorch_golden(cfg: ViTConfig, w: dict[str, torch.Tensor], pixels: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        h = F.conv2d(
            pixels,
            w["vit.embeddings.patch_embeddings.projection.weight"],
            w["vit.embeddings.patch_embeddings.projection.bias"],
            stride=cfg.patch_size,
        )
        bsz = h.shape[0]
        patches = h.reshape(bsz, cfg.hidden_size, cfg.num_patches).transpose(1, 2)
        cls = w["vit.embeddings.cls_token"].expand(bsz, 1, cfg.hidden_size)
        x = torch.cat([cls, patches], dim=1) + w["vit.embeddings.position_embeddings"]

        head_dim = cfg.hidden_size // cfg.num_attention_heads
        for i in range(cfg.num_hidden_layers):
            p = f"vit.encoder.layer.{i}"
            h1 = _ln(x, w[f"{p}.layernorm_before.weight"], w[f"{p}.layernorm_before.bias"], cfg.layer_norm_eps)
            q = h1 @ w[f"{p}.attention.attention.query.weight"] + w[f"{p}.attention.attention.query.bias"]
            k = h1 @ w[f"{p}.attention.attention.key.weight"] + w[f"{p}.attention.attention.key.bias"]
            v = h1 @ w[f"{p}.attention.attention.value.weight"] + w[f"{p}.attention.attention.value.bias"]
            a = whisper_mha_reference(q, k, v, num_heads=cfg.num_attention_heads, head_dim=head_dim, is_causal=False)
            x = x + (a @ w[f"{p}.attention.output.dense.weight"] + w[f"{p}.attention.output.dense.bias"])

            h2 = _ln(x, w[f"{p}.layernorm_after.weight"], w[f"{p}.layernorm_after.bias"], cfg.layer_norm_eps)
            ffn = F.gelu(h2 @ w[f"{p}.intermediate.dense.weight"] + w[f"{p}.intermediate.dense.bias"])
            x = x + (ffn @ w[f"{p}.output.dense.weight"] + w[f"{p}.output.dense.bias"])

        x = _ln(x, w["vit.layernorm.weight"], w["vit.layernorm.bias"], cfg.layer_norm_eps)
        cls_out = x[:, 0, :]
        return cls_out @ w["classifier.weight"] + w["classifier.bias"]


def run_vit_tiny_demo(
    model_dir: str | Path = "/home/kaikai/learn/models/vit-tiny-patch16-224",
) -> tuple[float, float, int]:
    root = Path(model_dir)
    cfg = ViTConfig.from_hf_json(root)
    dev = DeviceRef.NPU(0)

    t0 = time.perf_counter()
    compiled = ViTForImageClassification(cfg, dtype=DType.f32, device=dev).compile(
        TensorType(DType.f32, ["batch", cfg.num_channels, cfg.image_size, cfg.image_size], device=dev),
        name="vit_tiny_patch16_224",
    )
    native = compiled.export_native_mlir(run_pipeline=True, verify_roundtrip=True)
    assert "aether.conv2d" in native.mlir_text
    assert "aether.concat" in native.mlir_text
    assert "aether.slice" in native.mlir_text
    assert native.bytecode[:4] == b"ML\xefR"
    print(
        f"[ViT Native MLIR-19] vit-tiny-patch16-224: {len(compiled.ir.ops)} ops, "
        f".aetherbc={len(native.bytecode)/1024:.1f} KB, digest={native.content_digest[:16]}... "
        f"({(time.perf_counter()-t0)*1000:.1f} ms)"
    )

    reg = load_vit_weights(root, dtype=torch.float32, device="cpu")
    reg.verify_against_ir(compiled.ir)
    interp = AetherTorchInterpreter(compiled.ir, reg.as_dict())

    # 一次符号编译，动态批量 Batch=1 & Batch=2 全部精确对拍！
    torch.manual_seed(42)
    b1 = torch.randn(1, 3, 224, 224, dtype=torch.float32)
    b2 = torch.randn(2, 3, 224, 224, dtype=torch.float32)

    out1 = interp.execute(b1)[0]
    g1 = run_vit_pytorch_golden(cfg, reg.as_dict(), b1)
    cos1, diff1 = torch_compare(out1, g1)

    out2 = interp.execute(b2)[0]
    g2 = run_vit_pytorch_golden(cfg, reg.as_dict(), b2)
    cos2, diff2 = torch_compare(out2, g2)

    print(f"[ViT Parity] Batch=1: Cosine Sim={cos1:.6f}, Max Abs Diff={diff1:.2e}")
    print(f"[ViT Parity] Batch=2: Cosine Sim={cos2:.6f}, Max Abs Diff={diff2:.2e}")
    assert cos1 > 0.999999 and diff1 < 1e-5
    assert cos2 > 0.999999 and diff2 < 1e-5
    return cos1, cos2, len(native.bytecode)


if __name__ == "__main__":
    run_vit_tiny_demo()
