"""End-to-end CLI tests for `aether-compile` with 2026 frontier models
(`qwen4-moe`, `deepseek-v4`, `deepseek-v41`, `kimi-k3`), `--opt-pipeline`,
`--analyze`, SHA-256 disk cache hits, and `--model-dir config.json` loading.
"""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

from aether.cli import SUPPORTED_MODELS, compile_model_to_bundle


@pytest.mark.parametrize(
    "model_kind,expected_graph,min_wplan,extra_kwargs",
    [
        ("qwen4-moe", "qwen4_35b_a3b", 80, {}),
        ("deepseek-v4", "deepseek_v4_flash", 516, {}),
        ("deepseek-v41", "deepseek_v41_flash", 480, {}),
        ("kimi-k3", "kimi_k31_pro", 0, {"mxfp4_logical": True}),
    ],
)
def test_cli_frontier_2026_one_command_bundle_and_codesign_report(
    tmp_path: Path,
    model_kind: str,
    expected_graph: str,
    min_wplan: int,
    extra_kwargs: dict,
):
    assert model_kind in SUPPORTED_MODELS
    out_dir = tmp_path / model_kind
    cache_dir = tmp_path / "cache"

    # First run: cold compile + L3 opt + one-command Co-Design --analyze
    m1 = compile_model_to_bundle(
        model_kind,
        None,
        out_dir,
        opt_pipeline=True,
        cache_dir=cache_dir,
        analyze=True,
        analyze_bindings={"batch": 1, "seq_len": 64},
        target_name="v0",
        **extra_kwargs,
    )
    assert m1["graph_name"] == expected_graph
    assert m1["cache_hit"] is False
    assert m1["weight_plan_entries"] >= min_wplan
    assert (out_dir / m1["bytecode_file"]).is_file()
    assert (out_dir / m1["mlir_file"]).is_file()
    assert (out_dir / m1["codesign_report_file"]).is_file()
    assert m1["codesign_summary"] is not None
    assert m1["codesign_summary"]["total_gflops"] > 0
    assert m1["codesign_summary"]["total_weight_gb"] > 0

    if min_wplan > 0:
        wp_file = out_dir / m1["weights_plan_file"]
        assert wp_file.is_file()
        wp_data = json.loads(wp_file.read_text(encoding="utf-8"))
        assert len(wp_data) >= min_wplan

    # Second run: must hit SHA-256 disk cache with identical digest
    m2 = compile_model_to_bundle(
        model_kind,
        None,
        out_dir,
        opt_pipeline=True,
        cache_dir=cache_dir,
        analyze=True,
        analyze_bindings={"batch": 1, "seq_len": 64},
        target_name="v0",
        **extra_kwargs,
    )
    assert m2["cache_hit"] is True
    assert m2["content_digest_sha256"] == m1["content_digest_sha256"]


def test_cli_subprocess_with_custom_config_json(tmp_path: Path):
    """Verify real `python -m aether.cli` invocation with a custom `--model-dir` config.json."""
    cfg_dir = tmp_path / "custom_ds4"
    cfg_dir.mkdir()
    (cfg_dir / "config.json").write_text(
        json.dumps(
            {
                "vocab_size": 256,
                "hidden_size": 128,
                "num_hidden_layers": 2,
                "q_lora_rank": 64,
                "kv_lora_rank": 32,
                "o_lora_rank": 64,
                "num_attention_heads": 4,
                "n_routed_experts": 8,
                "num_experts_per_tok": 2,
                "moe_intermediate_size": 64,
                "quantization_config": {"weight_block_size": [32, 32]},
            }
        ),
        encoding="utf-8",
    )
    out_dir = tmp_path / "out_ds4"
    proc = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "aether.cli",
            "--model",
            "deepseek-v4",
            "--model-dir",
            str(cfg_dir),
            "--out-dir",
            str(out_dir),
            "--opt-pipeline",
            "--analyze",
            "--analyze-bind",
            "batch=2,seq_len=16",
            "--target",
            "v0",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    manifest = json.loads(proc.stdout)
    # 2 layers * 6 FP8BlockLinear * 2 tensors = 24 offline quant-transpose plan entries!
    assert manifest["weight_plan_entries"] == 24
    assert manifest["codesign_summary"]["sym_bindings"] == {"batch": 2, "seq_len": 16}
    assert (out_dir / manifest["codesign_report_file"]).is_file()
    assert (out_dir / manifest["weights_plan_file"]).is_file()


def test_cli_requires_model_dir_for_legacy_models(tmp_path: Path):
    with pytest.raises(ValueError, match="--model-dir is required"):
        compile_model_to_bundle("vit", None, tmp_path / "out")
