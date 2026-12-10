"""Commercial Aether Frontend Compiler CLI (`python -m aether.cli`).

将任意受支持模型经由原生 C++ MLIR-19 编译并一键输出交付给中后端的完整产物包：
  1. `<name>.aetherbc`      : 经 C++ mlir::verify & 无损往返校验的标准 MLIR Bytecode 契约
  2. `<name>.mlir`          : 人类可读的规范化 Layer 1 `aether` MLIR 文本
  3. `<name>.manifest.json` : SHA-256 指纹、符号参数、算子直方图、外部权重数量与数据类型统计
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import time

from aether.dtype import DType, DeviceRef
from aether.graph import BufferType, TensorType
from aether.models import (
    GraniteMoeConfig,
    GraniteMoeForCausalLM,
    Qwen2AWQConfig,
    Qwen2AWQForCausalLM,
    Qwen3Config,
    Qwen3ForCausalLM,
    ViTConfig,
    ViTForImageClassification,
    WhisperConfig,
    WhisperEncoder,
)


def _parse_specialize(spec: str | None) -> dict[str, int] | None:
    if not spec:
        return None
    out: dict[str, int] = {}
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        k, v = item.split("=", 1)
        out[k.strip()] = int(v.strip())
    return out


def compile_model_to_bundle(
    model_kind: str,
    model_dir: str | Path,
    out_dir: str | Path,
    *,
    specialize: dict[str, int] | None = None,
    max_seq_len: int = 2048,
) -> dict:
    root = Path(model_dir)
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    dev = DeviceRef.NPU(0)

    t0 = time.perf_counter()
    if model_kind in ("qwen3", "qwen3-fp8"):
        cfg = Qwen3Config.from_hf_json(root)
        specs = [
            TensorType(DType.i64, ["batch", "seq_len"], device=dev),
            TensorType(DType.i64, [], device=dev),
        ]
        for _ in range(cfg.num_hidden_layers):
            kv = BufferType(DType.f32, ["batch", max_seq_len, cfg.num_key_value_heads, cfg.head_dim], device=dev)
            specs.extend([kv, kv])
        compiled = Qwen3ForCausalLM(cfg, device=dev).compile(*specs, name=model_kind.replace("-", "_"))
    elif model_kind == "qwen2-awq":
        cfg = Qwen2AWQConfig.from_hf_json(root)
        specs = [
            TensorType(DType.i64, ["batch", "seq_len"], device=dev),
            TensorType(DType.i64, [], device=dev),
        ]
        for _ in range(cfg.num_hidden_layers):
            kv = BufferType(DType.f32, ["batch", max_seq_len, cfg.num_key_value_heads, cfg.head_dim], device=dev)
            specs.extend([kv, kv])
        compiled = Qwen2AWQForCausalLM(cfg, device=dev).compile(*specs, name="qwen2_awq")
    elif model_kind == "granite-moe":
        cfg = GraniteMoeConfig.from_hf_json(root)
        specs = [
            TensorType(DType.i64, ["batch", "seq_len"], device=dev),
            TensorType(DType.i64, [], device=dev),
        ]
        for _ in range(cfg.num_hidden_layers):
            kv = BufferType(DType.f32, ["batch", max_seq_len, cfg.num_key_value_heads, cfg.head_dim], device=dev)
            specs.extend([kv, kv])
        compiled = GraniteMoeForCausalLM(cfg, device=dev).compile(*specs, name="granite_moe")
    elif model_kind == "vit":
        cfg = ViTConfig.from_hf_json(root)
        compiled = ViTForImageClassification(cfg, device=dev).compile(
            TensorType(DType.f32, ["batch", cfg.num_channels, cfg.image_size, cfg.image_size], device=dev),
            name="vit_classifier",
        )
    elif model_kind == "whisper-encoder":
        cfg = WhisperConfig.from_hf_json(root)
        compiled = WhisperEncoder(cfg, device=dev).compile(
            TensorType(DType.f32, ["batch", cfg.num_mel_bins, cfg.max_source_positions * 2], device=dev),
            name="whisper_encoder",
        )
    else:
        raise ValueError(f"Unsupported model kind: {model_kind}")

    artifact = compiled.export_native_mlir(run_pipeline=True, specialize=specialize, verify_roundtrip=True)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    bc_path = artifact.save_bytecode(out_root / f"{compiled.ir.name}.aetherbc")
    mlir_path = out_root / f"{compiled.ir.name}.mlir"
    mlir_path.write_text(artifact.mlir_text, encoding="utf-8")

    op_hist = dict(Counter(op.name for op in compiled.ir.ops))
    weight_dtypes = dict(Counter(ty.dtype.value for ty in compiled.ir.external_weights.values()))
    manifest = {
        "model_kind": model_kind,
        "graph_name": compiled.ir.name,
        "specialize": specialize or {},
        "content_digest_sha256": artifact.content_digest,
        "bytecode_file": bc_path.name,
        "bytecode_bytes": len(artifact.bytecode),
        "mlir_file": mlir_path.name,
        "total_ops": len(compiled.ir.ops),
        "external_weight_count": len(compiled.ir.external_weights),
        "weight_dtypes": weight_dtypes,
        "op_histogram": op_hist,
        "compile_ms": round(elapsed_ms, 2),
    }
    manifest_path = out_root / f"{compiled.ir.name}.manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="AetherCompiler Frontend CLI -> native C++ MLIR-19 .aetherbc")
    parser.add_argument("--model", required=True, choices=["qwen3", "qwen3-fp8", "qwen2-awq", "granite-moe", "vit", "whisper-encoder"])
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--specialize", default=None, help="Optional shape bindings, e.g. batch=1,seq_len=1")
    args = parser.parse_args()

    manifest = compile_model_to_bundle(
        args.model,
        args.model_dir,
        args.out_dir,
        specialize=_parse_specialize(args.specialize),
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
