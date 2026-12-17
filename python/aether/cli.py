"""Commercial Aether Frontend Compiler CLI (`aether-compile` / `python -m aether.cli`).

将任意受支持模型经由原生 C++ MLIR-19 编译并一键输出交付给中后端的完整产物包：
  1. `<name>.aetherbc`      : 经 C++ mlir::verify & 无损往返校验的标准 MLIR Bytecode 契约
  2. `<name>.mlir`          : 人类可读的规范化 Layer 1 `aether` MLIR 文本
  3. `<name>.weights_plan.json`   : L3 图优化产出的离线权重转置/融合打包计划（若有）
  4. `<name>.codesign_report.json`: 可选 `--analyze` 芯片选型静态分析报告（FLOPs / 权重 / 峰值 SRAM / 瓶颈）
  5. `<name>.manifest.json`       : SHA-256 指纹、ABI 版本、缓存命中、算子直方图与汇总指标
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time

from aether.cache import CompileCache
from aether.dtype import DType, DeviceRef
from aether.graph import BufferType, TensorType
from aether.models import (
    DeepSeekV4Config,
    DeepSeekV4ForCausalLM,
    GraniteMoeConfig,
    GraniteMoeForCausalLM,
    KimiK3Config,
    KimiK3ForCausalLM,
    MambaConfig,
    MambaForCausalLM,
    Qwen2AWQConfig,
    Qwen2AWQForCausalLM,
    Qwen3Config,
    Qwen3ForCausalLM,
    Qwen4MoeConfig,
    Qwen4MoeForCausalLM,
    SmolVLMConfig,
    SmolVLMMultimodalDecoder,
    SmolVLMVisionProjector,
    ViTConfig,
    ViTForImageClassification,
    WhisperConfig,
    WhisperEncoder,
)
from aether.target.analyzer import analyze_aetherbc
from aether.target.spec import TARGET_PRESETS

SUPPORTED_MODELS = (
    "qwen3",
    "qwen3-fp8",
    "qwen2-awq",
    "granite-moe",
    "vit",
    "whisper-encoder",
    "mamba",
    "smolvlm-vision",
    "smolvlm-decoder",
    "qwen4-moe",
    "deepseek-v4",
    "deepseek-v41",
    "kimi-k3",
)

FRONTIER_PRESET_MODELS = frozenset({"qwen4-moe", "deepseek-v4", "deepseek-v41", "kimi-k3"})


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


def _resolve_config_json(model_dir: str | Path | None) -> Path | None:
    if model_dir is None:
        return None
    p = Path(model_dir)
    return p if p.is_file() else (p / "config.json")


def compile_model_to_bundle(
    model_kind: str,
    model_dir: str | Path | None,
    out_dir: str | Path,
    *,
    specialize: dict[str, int] | None = None,
    opt_pipeline: bool = False,
    cache_dir: str | Path | None = None,
    max_seq_len: int = 2048,
    preset: str = "full",
    mxfp4_logical: bool = False,
    analyze: bool = False,
    analyze_bindings: dict[str, int] | None = None,
    target_name: str = "v0",
) -> dict:
    if model_dir is None and model_kind not in FRONTIER_PRESET_MODELS:
        raise ValueError(f"--model-dir is required for model '{model_kind}'")
    root = Path(model_dir) if model_dir is not None else Path(".")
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
    elif model_kind == "mamba":
        cfg = MambaConfig.from_hf_json(root)
        specs = [TensorType(DType.i64, ["batch", "seq_len"], device=dev)]
        for _ in range(cfg.num_hidden_layers):
            specs.append(BufferType(DType.f32, ["batch", cfg.intermediate_size, cfg.conv_kernel], device=dev))
            specs.append(BufferType(DType.f32, ["batch", cfg.intermediate_size, cfg.state_size], device=dev))
        compiled = MambaForCausalLM(cfg, dtype=DType.f32, device=dev).compile(*specs, name="mamba_ssm")
    elif model_kind == "smolvlm-vision":
        cfg = SmolVLMConfig.from_hf_json(root)
        compiled = SmolVLMVisionProjector(cfg, dtype=DType.f32, device=dev).compile(
            TensorType(DType.f32, ["batch", 3, cfg.vision_image_size, cfg.vision_image_size], device=dev),
            name="smolvlm_vision_projector",
        )
    elif model_kind == "smolvlm-decoder":
        cfg = SmolVLMConfig.from_hf_json(root)
        specs = [
            TensorType(DType.i64, ["batch", "prefix_len"], device=dev),
            TensorType(DType.f32, ["batch", cfg.num_image_tokens, cfg.text_hidden_size], device=dev),
            TensorType(DType.i64, ["batch", "suffix_len"], device=dev),
            TensorType(DType.i64, [], device=dev),
        ]
        for _ in range(cfg.text_num_layers):
            kv = BufferType(DType.f32, ["batch", max_seq_len, cfg.text_num_kv_heads, cfg.text_head_dim], device=dev)
            specs.extend([kv, kv])
        compiled = SmolVLMMultimodalDecoder(cfg, dtype=DType.f32, device=dev).compile(
            *specs, name="smolvlm_multimodal_decoder"
        )
    elif model_kind == "qwen4-moe":
        cfg_json = _resolve_config_json(model_dir)
        if cfg_json is not None:
            cfg = Qwen4MoeConfig.from_json(cfg_json)
        elif preset == "tiny":
            cfg = Qwen4MoeConfig.tiny()
        else:
            cfg = Qwen4MoeConfig()
        compiled = Qwen4MoeForCausalLM(cfg, dtype=DType.bf16, device=dev).compile(
            TensorType(DType.i64, ["batch", "seq_len"], device=dev),
            name="qwen4_35b_a3b" if preset != "tiny" else "qwen4_moe_tiny",
        )
    elif model_kind in ("deepseek-v4", "deepseek-v41"):
        cfg_json = _resolve_config_json(model_dir)
        if cfg_json is not None:
            cfg = DeepSeekV4Config.from_json(cfg_json)
        elif preset == "tiny":
            cfg = DeepSeekV4Config.tiny()
        elif model_kind == "deepseek-v41":
            cfg = DeepSeekV4Config.v41_flash()
        else:
            cfg = DeepSeekV4Config.v4_flash()
        gname = (
            f"{model_kind.replace('-', '_')}_tiny"
            if preset == "tiny"
            else ("deepseek_v41_flash" if model_kind == "deepseek-v41" else "deepseek_v4_flash")
        )
        compiled = DeepSeekV4ForCausalLM(cfg, act_dtype=DType.bf16, device=dev).compile(
            TensorType(DType.i64, ["batch", "seq_len"], device=dev),
            name=gname,
        )
    elif model_kind == "kimi-k3":
        cfg_json = _resolve_config_json(model_dir)
        if cfg_json is not None:
            cfg = KimiK3Config.from_json(cfg_json)
        elif preset == "tiny":
            cfg = KimiK3Config.tiny()
        else:
            cfg = KimiK3Config.k31_pro()
        compiled = KimiK3ForCausalLM(
            cfg, packed_u8=not mxfp4_logical, act_dtype=DType.bf16, device=dev
        ).compile(
            TensorType(DType.i64, ["batch", "seq_len"], device=dev),
            name="kimi_k31_pro" if preset != "tiny" else "kimi_k3_tiny",
        )
    else:
        raise ValueError(f"Unsupported model kind: {model_kind}")

    cache_hit = False
    cache_key: str | None = None
    if cache_dir is not None:
        cache = CompileCache(cache_dir)
        lookup = cache.get_or_compile(
            compiled.ir,
            run_pipeline=True,
            opt_pipeline=opt_pipeline,
            specialize=specialize,
            verify_on_hit=True,
        )
        artifact = lookup.artifact
        cache_hit = lookup.cache_hit
        cache_key = lookup.cache_key
    else:
        artifact = compiled.export_native_mlir(
            run_pipeline=True,
            opt_pipeline=opt_pipeline,
            specialize=specialize,
            verify_roundtrip=True,
        )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    bc_path = artifact.save_bytecode(out_root / f"{compiled.ir.name}.aetherbc")
    mlir_path = out_root / f"{compiled.ir.name}.mlir"
    mlir_path.write_text(artifact.mlir_text, encoding="utf-8")

    weights_plan_file: str | None = None
    if artifact.weight_plan:
        wp_path = out_root / f"{compiled.ir.name}.weights_plan.json"
        wp_path.write_text(json.dumps(list(artifact.weight_plan), indent=2), encoding="utf-8")
        weights_plan_file = wp_path.name

    from aether.graph.native_bridge import _load_native_core

    dialect_abi = dict(_load_native_core().get_dialect_abi_version())

    codesign_report_file: str | None = None
    codesign_summary: dict | None = None
    if analyze:
        if target_name not in TARGET_PRESETS:
            raise ValueError(
                f"Unknown target '{target_name}', expected one of {sorted(TARGET_PRESETS)}"
            )
        eff_bindings = dict(specialize or {})
        if analyze_bindings:
            eff_bindings.update(analyze_bindings)
        if not eff_bindings:
            eff_bindings = {"batch": 1, "seq_len": 128}
        report = analyze_aetherbc(bc_path, sym_bindings=eff_bindings, target=TARGET_PRESETS[target_name])
        rep_path = out_root / f"{compiled.ir.name}.codesign_report.json"
        rep_path.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
        codesign_report_file = rep_path.name
        codesign_summary = {
            "target": report.target_name,
            "sym_bindings": report.sym_bindings,
            "total_gflops": round(report.total_flops / 1e9, 3),
            "total_weight_gb": round(report.total_weight_bytes / (1024**3), 3),
            "peak_activation_mb": round(report.peak_activation_bytes / (1024**2), 3),
            "fits_in_sram": report.fits_in_sram,
            "bottleneck": report.bottleneck,
            "summary": report.format_summary(),
        }

    op_hist = dict(Counter(op.name for op in compiled.ir.ops))
    weight_dtypes = dict(Counter(ty.dtype.value for ty in compiled.ir.external_weights.values()))
    manifest = {
        "model_kind": model_kind,
        "graph_name": compiled.ir.name,
        "dialect_abi": dialect_abi,
        "specialize": specialize or {},
        "opt_pipeline": bool(opt_pipeline),
        "cache_hit": cache_hit,
        "cache_key": cache_key,
        "content_digest_sha256": artifact.content_digest,
        "bytecode_file": bc_path.name,
        "bytecode_bytes": len(artifact.bytecode),
        "mlir_file": mlir_path.name,
        "weights_plan_file": weights_plan_file,
        "weight_plan_entries": len(artifact.weight_plan),
        "codesign_report_file": codesign_report_file,
        "codesign_summary": codesign_summary,
        "total_ops": len(compiled.ir.ops),
        "external_weight_count": len(compiled.ir.external_weights),
        "weight_dtypes": weight_dtypes,
        "op_histogram": op_hist,
        "compile_ms": round(elapsed_ms, 2),
    }
    manifest_path = out_root / f"{compiled.ir.name}.manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest



SUPPORTED_BACKENDS = ("none", "x86_cpu", "riscv_gc", "riscv_gcv", "cuda", "npu_sim")


def compile_bytecode_to_package(
    bytecode_path: str | Path,
    out_dir: str | Path,
    *,
    backend: str = "x86_cpu",
    target_profile: str | None = None,
    target_json: str | Path | None = None,
    fuse: bool = True,
    fuse_dequant_matmul: bool = False,
    flash_attention: bool = False,
    flash_br: int = 32,
    flash_bc: int = 32,
    schedule_min_peak: bool = True,
    static_plan: bool = True,
    dma_staging: bool = False,
    outline_ukernel: bool = False,
    vlen_bits: int = 256,
    opt_level: str = "O3",
    num_cores: int = 1,
) -> dict:
    """Unified Midend + Pluggable Backend Driver -> `aether_package.json` (`aether.package.v1`)."""
    if backend not in ("x86_cpu", "riscv_gc", "riscv_gcv", "cuda", "npu_sim"):
        raise ValueError(f"Unsupported backend '{backend}'")

    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    from midend.run_midend import compile_aetherbc_to_midend

    bc_path = Path(bytecode_path).resolve()
    out_root = Path(out_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    mid_dir = out_root / "midend"
    be_dir = out_root / "backend"
    manifest = compile_aetherbc_to_midend(
        bc_path,
        mid_dir,
        fuse=fuse,
        fuse_dequant_matmul=fuse_dequant_matmul,
        flash_attention=flash_attention,
        flash_br=flash_br,
        flash_bc=flash_bc,
        schedule_min_peak=schedule_min_peak,
        target_profile=target_profile,
        target_json=target_json,
        static_plan=static_plan,
        dma_staging=dma_staging or (backend == "npu_sim"),
        dma_materialize_copies=False,
    )
    mid_manifest_path = Path(manifest["midend_manifest_path"])

    target_id = target_profile or (Path(target_json).stem if target_json else backend)
    pkg: dict = {
        "package_version": "aether.package.v1",
        "backend": backend,
        "target_id": target_id,
        "bytecode_source": str(bc_path),
        "midend_manifest_path": str(mid_manifest_path.relative_to(out_root)),
        "flash_attention": manifest.get("flash_attention", {}),
        "memory_plan": manifest.get("memory_plan", {}),
    }

    if backend == "x86_cpu":
        from backends.x86_cpu.compile_x86 import compile_midend_to_so

        abi = compile_midend_to_so(mid_manifest_path, be_dir, opt_level=opt_level)
        pkg["artifact_path"] = str(Path(abi["shared_library"]).relative_to(out_root))
        pkg["runtime_abi_path"] = str(Path(abi["runtime_abi_path"]).relative_to(out_root))
    elif backend == "cuda":
        from backends.cuda.compile_cuda import compile_midend_to_cuda

        abi = compile_midend_to_cuda(mid_manifest_path, be_dir, opt_level=opt_level)
        pkg["artifact_path"] = str(Path(abi["shared_library"]).relative_to(out_root))
        pkg["runtime_abi_path"] = str(Path(abi["runtime_abi_path"]).relative_to(out_root))
        pkg["ptx_path"] = str(Path(abi["ptx_path"]).relative_to(out_root))
        pkg["outlined_cuda_calls"] = abi.get("outlined_cuda_calls", 0)
        pkg["outlined_cuda_fp8_calls"] = abi.get("outlined_cuda_fp8_calls", 0)
    elif backend in ("riscv_gc", "riscv_gcv"):
        from backends.riscv.compile_riscv import compile_midend_to_riscv

        rv_arch = "rv64gcv" if backend == "riscv_gcv" else "rv64gc"
        abi = compile_midend_to_riscv(
            mid_manifest_path,
            be_dir,
            arch=rv_arch,
            vlen_bits=vlen_bits,
            opt_level=opt_level,
            outline_ukernel=outline_ukernel,
        )
        pkg["artifact_path"] = str(Path(abi["elf_path"]).relative_to(out_root))
        pkg["runtime_abi_path"] = str(Path(abi["runtime_abi_path"]).relative_to(out_root))
        pkg["outlined_ukernel_calls"] = abi.get("outlined_ukernel_calls", 0)
        pkg["outlined_fp8_ukernel_calls"] = abi.get("outlined_fp8_ukernel_calls", 0)
        pkg["rvv_vector_insn_count"] = abi.get("rvv_vector_insn_count", 0)
    else:
        from backends.npu_sim.npu_sim import compile_midend_to_npu_cmdstream, simulate_npu_cmdstream

        cs = compile_midend_to_npu_cmdstream(
            mid_manifest_path,
            be_dir,
            target_profile=target_profile,
            target_json=target_json,
            enable_pingpong=True,
            num_cores=num_cores,
        )
        sim = simulate_npu_cmdstream(cs)
        pkg["artifact_path"] = str(Path(cs["cmdstream_path"]).relative_to(out_root))
        pkg["runtime_abi_path"] = str(mid_manifest_path.relative_to(out_root))
        pkg["npu_sim_summary"] = {
            "total_cycles": sim["total_cycles"],
            "latency_ms": sim["latency_ms"],
            "cube_util_pct": sim["cube_util_pct"],
            "dma_util_pct": sim["dma_util_pct"],
        }

    pkg_path = out_root / "aether_package.json"
    pkg_path.write_text(json.dumps(pkg, indent=2), encoding="utf-8")
    pkg["package_path"] = str(pkg_path)
    return pkg


def main() -> None:
    parser = argparse.ArgumentParser(
        description="AetherCompiler Unified Commercial CLI: Frontend (.aetherbc) -> Midend (Contract #2) -> Pluggable Backends (aether_package.json)"
    )
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--model", choices=list(SUPPORTED_MODELS), help="Frontend model family to compile")
    src.add_argument("--bytecode", default=None, help="Existing frozen Contract #1 `.aetherbc` to compile directly to a backend package")
    parser.add_argument(
        "--model-dir",
        default=None,
        help="Checkpoint directory containing config.json (optional for 2026 frontier presets: qwen4-moe, deepseek-v4, deepseek-v41, kimi-k3)",
    )
    parser.add_argument("--out-dir", required=True)
    parser.add_argument(
        "--preset",
        choices=["full", "tiny"],
        default="full",
        help="Built-in architecture preset when --model-dir is omitted for 2026 frontier models",
    )
    parser.add_argument(
        "--mxfp4-logical",
        action="store_true",
        help="For kimi-k3: emit logical !aether.fp4_e2m1fn tensors instead of u8-packed nibbles",
    )
    parser.add_argument("--specialize", default=None, help="Optional shape bindings, e.g. batch=1,seq_len=1")
    parser.add_argument(
        "--opt-pipeline",
        action="store_true",
        help="Run L3 optimization passes (weight/quant transpose folding + horizontal GEMM fusion)",
    )
    parser.add_argument(
        "--cache-dir",
        default=None,
        help="Enable SHA-256 disk compilation cache directory for `.aetherbc` artifacts",
    )
    parser.add_argument(
        "--analyze",
        action="store_true",
        help="Run Co-Design static analyzer directly on the exported `.aetherbc` and write `<name>.codesign_report.json`",
    )
    parser.add_argument(
        "--analyze-bind",
        default=None,
        help="Symbolic shape bindings for --analyze (e.g. batch=1,seq_len=128)",
    )
    parser.add_argument(
        "--target",
        choices=sorted(TARGET_PRESETS),
        default="v0",
        help="Target NPU spec preset for --analyze (default: v0)",
    )
    # Unified Midend + Backend Packaging flags (`aether_package.json` for `libaether_rt.a`)
    parser.add_argument(
        "--backend",
        choices=list(SUPPORTED_BACKENDS),
        default="none",
        help="Target backend to compile into a deployable `aether_package.json` (default: none = frontend .aetherbc only)",
    )
    parser.add_argument("--target-profile", default=None, help="Midend TargetProfile preset name")
    parser.add_argument("--target-json", default=None, help="External TargetProfile JSON path (e.g. targets/custom_npu_256k.json)")
    parser.add_argument("--flash-attention", action="store_true", help="Enable Midend Online-Softmax Tiled FlashAttention fusion")
    parser.add_argument("--flash-br", type=int, default=32, help="FlashAttention query tile size Br (default: 32)")
    parser.add_argument("--flash-bc", type=int, default=32, help="FlashAttention KV tile size Bc (default: 32)")
    parser.add_argument("--static-plan", action="store_true", help="Enable Midend zero-malloc static workspace planning")
    parser.add_argument("--fuse", action="store_true", help="Enable Midend Linalg elementwise producer-consumer fusion")
    parser.add_argument("--fuse-dequant-matmul", action="store_true", help="Enable zero-materialization FP8/INT8 dequant-matmul fusion")
    parser.add_argument("--schedule-min-peak", action="store_true", help="Enable Sethi-Ullman minimum-peak DAG scheduling")
    parser.add_argument("--dma-staging", action="store_true", help="Enable Midend DMA staging & Ping-Pong analysis")
    parser.add_argument("--outline-ukernel", action="store_true", help="Outline FP32 & FP8 GEMMs to handwritten RVV 1.0 UKernel (RISC-V backend)")
    parser.add_argument("--vlen", type=int, default=256, help="RVV 1.0 VLEN bits for riscv_gcv backend (default: 256)")
    parser.add_argument("--opt-level", default="O3", choices=["O0", "O1", "O2", "O3"])
    parser.add_argument("--num-cores", type=int, default=1, help="Number of NPU cores for npu_sim backend")
    args = parser.parse_args()

    if args.bytecode:
        be = args.backend if args.backend != "none" else "x86_cpu"
        pkg = compile_bytecode_to_package(
            args.bytecode,
            args.out_dir,
            backend=be,
            target_profile=args.target_profile,
            target_json=args.target_json,
            fuse=args.fuse,
            fuse_dequant_matmul=args.fuse_dequant_matmul,
            flash_attention=args.flash_attention,
            flash_br=args.flash_br,
            flash_bc=args.flash_bc,
            schedule_min_peak=args.schedule_min_peak,
            static_plan=args.static_plan,
            dma_staging=args.dma_staging,
            outline_ukernel=args.outline_ukernel,
            vlen_bits=args.vlen,
            opt_level=args.opt_level,
            num_cores=args.num_cores,
        )
        print(json.dumps(pkg, indent=2))
        return

    manifest = compile_model_to_bundle(
        args.model,
        args.model_dir,
        args.out_dir,
        specialize=_parse_specialize(args.specialize),
        opt_pipeline=args.opt_pipeline,
        cache_dir=args.cache_dir,
        preset=args.preset,
        mxfp4_logical=args.mxfp4_logical,
        analyze=args.analyze,
        analyze_bindings=_parse_specialize(args.analyze_bind),
        target_name=args.target,
    )
    if args.backend != "none":
        bc_path = Path(args.out_dir).resolve() / manifest["bytecode_file"]
        pkg = compile_bytecode_to_package(
            bc_path,
            args.out_dir,
            backend=args.backend,
            target_profile=args.target_profile,
            target_json=args.target_json,
            fuse=args.fuse,
            fuse_dequant_matmul=args.fuse_dequant_matmul,
            flash_attention=args.flash_attention,
            flash_br=args.flash_br,
            flash_bc=args.flash_bc,
            schedule_min_peak=args.schedule_min_peak,
            static_plan=args.static_plan,
            dma_staging=args.dma_staging,
            outline_ukernel=args.outline_ukernel,
            vlen_bits=args.vlen,
            opt_level=args.opt_level,
            num_cores=args.num_cores,
        )
        manifest["deployment_package"] = pkg
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
