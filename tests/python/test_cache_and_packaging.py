"""Commercial Engineering Verification: SHA-256 Disk Compile Cache & Packaging / CLI."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import pytest

from aether.cache import CompileCache
from aether.cli import compile_model_to_bundle
from aether.dtype import DType, DeviceRef
from aether.graph import TensorType
from aether.models import ViTConfig, ViTForImageClassification


def _has_native_core() -> bool:
    try:
        from aether.graph.native_bridge import _load_native_core
        _load_native_core()
        return True
    except RuntimeError:
        return False


def test_sha256_disk_compile_cache_miss_hit_and_invalidation(tmp_path: Path) -> None:
    """验证 SHA-256 `.aetherbc` 磁盘编译缓存的首次编译落盘、二次命中复用与选项变更隔离。"""
    if not _has_native_core():
        pytest.skip("Native C++ aether._core not built")

    dev = DeviceRef.NPU(0)
    cfg = ViTConfig(num_hidden_layers=2)
    compiled = ViTForImageClassification(cfg, device=dev).compile(
        TensorType(DType.f32, ["batch", 3, 224, 224], device=dev),
        name="vit_cache_test",
    )

    cache = CompileCache(tmp_path / "cache")

    # 1. 首次调用：Cache Miss -> 编译并原子落盘
    res1 = cache.get_or_compile(compiled.ir, run_pipeline=True, opt_pipeline=False)
    assert res1.cache_hit is False
    assert cache.misses == 1 and cache.hits == 0
    assert res1.bytecode_path.exists()
    assert res1.artifact.bytecode[:4] == b"ML\xefR"

    # 2. 二次相同调用：Cache Hit -> 直接复用字节码，摘要与内容比特级一致！
    res2 = cache.get_or_compile(compiled.ir, run_pipeline=True, opt_pipeline=False)
    assert res2.cache_hit is True
    assert cache.hits == 1 and cache.misses == 1
    assert res2.cache_key == res1.cache_key
    assert res2.artifact.bytecode == res1.artifact.bytecode
    assert res2.artifact.content_digest == res1.artifact.content_digest

    # 3. 切换特化选项 specialize={"batch": 1} -> 产生全新缓存键（零串味）
    res3 = cache.get_or_compile(compiled.ir, run_pipeline=True, specialize={"batch": 1})
    assert res3.cache_hit is False
    assert res3.cache_key != res1.cache_key
    assert '#aether_sh.sym<"batch">' not in res3.artifact.mlir_text

    # 4. 经 CompiledModel.export_native_mlir(cache_dir=...) 便捷接口命中同一缓存
    art = compiled.export_native_mlir(cache_dir=tmp_path / "cache", specialize={"batch": 1})
    assert art.content_digest == res3.artifact.content_digest


def test_cli_with_disk_cache_and_help(tmp_path: Path) -> None:
    """验证 `python -m aether.cli --help` 与带 `--cache-dir` 的商业打包流程。"""
    proc = subprocess.run(
        [sys.executable, "-m", "aether.cli", "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--cache-dir" in proc.stdout
    assert "--opt-pipeline" in proc.stdout

    model_dir = Path("/home/kaikai/learn/models/vit-tiny-patch16-224")
    if not (model_dir / "config.json").exists() or not _has_native_core():
        return

    cache_dir = tmp_path / "cli_cache"
    m1 = compile_model_to_bundle("vit", model_dir, tmp_path / "out1", specialize={"batch": 1}, cache_dir=cache_dir)
    m2 = compile_model_to_bundle("vit", model_dir, tmp_path / "out2", specialize={"batch": 1}, cache_dir=cache_dir)
    assert m1["cache_hit"] is False
    assert m2["cache_hit"] is True
    assert m1["content_digest_sha256"] == m2["content_digest_sha256"]
