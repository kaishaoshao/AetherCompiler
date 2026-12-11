"""Commercial SHA-256 Disk Compilation Cache for Native C++ MLIR-19 `.aetherbc` Artifacts.

商业级运维特性：
  1. 缓存键自动绑定 `dialect_abi`（`aether` + `aether_sh` + `producer`），工具链 ABI 升级自动安全失效；
  2. 覆盖图语义摘要、`run_pipeline`、`opt_pipeline`、`inline_calls` 与 `specialize`；
  3. 原子临时文件 + `os.replace` 落盘，命中时更新访问时间戳并执行可选 C++ `verify_bytecode` 完整性校验；
  4. 支持 `max_size_mb` LRU 磁盘配额自动淘汰、`get_stats()` 指标观测与 `clear()`。
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Mapping

from aether.graph.ir import GraphModuleIR
from aether.graph.native_bridge import (
    NativeMLIRArtifact,
    _load_native_core,
    lower_ir_to_native_mlir,
    try_load_native_core,
)

CACHE_SCHEMA_VERSION = "aether-bc-v2"


@dataclass(frozen=True)
class CacheLookupResult:
    artifact: NativeMLIRArtifact
    cache_hit: bool
    cache_key: str
    bytecode_path: Path


def _current_abi_fingerprint() -> dict[str, str]:
    core = try_load_native_core()
    if core is not None and hasattr(core, "get_dialect_abi_version"):
        return {str(k): str(v) for k, v in dict(core.get_dialect_abi_version()).items()}
    return {"aether": "python-only", "aether_sh": "python-only", "producer": "python-only"}


class CompileCache:
    """基于内容指纹（SHA-256）+ ABI 版本感知 + LRU 磁盘配额管理的 `.aetherbc` 编译缓存。"""

    def __init__(
        self,
        cache_dir: str | Path | None = None,
        *,
        max_size_mb: float | None = 512.0,
    ):
        if cache_dir is None:
            env_dir = os.environ.get("AETHER_CACHE_DIR")
            cache_dir = Path(env_dir) if env_dir else (Path.home() / ".cache" / "aether_compiler")
        self.root = Path(cache_dir)
        self.root.mkdir(parents=True, exist_ok=True)
        self.max_size_bytes: int | None = (
            int(max_size_mb * 1024 * 1024) if max_size_mb is not None else None
        )
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def compute_key(
        self,
        ir: GraphModuleIR,
        *,
        run_pipeline: bool = True,
        opt_pipeline: bool = False,
        specialize: Mapping[str, int] | None = None,
        inline_calls: bool = False,
        abi_override: Mapping[str, str] | None = None,
    ) -> str:
        abi = dict(abi_override) if abi_override is not None else _current_abi_fingerprint()
        payload = {
            "schema": CACHE_SCHEMA_VERSION,
            "dialect_abi": dict(sorted(abi.items())),
            "ir_digest": ir.content_digest(),
            "run_pipeline": bool(run_pipeline),
            "opt_pipeline": bool(opt_pipeline),
            "inline_calls": bool(inline_calls),
            "specialize": dict(sorted((str(k), int(v)) for k, v in (specialize or {}).items())),
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def _entry_files(self, key: str) -> tuple[Path, Path, Path]:
        return (
            self.root / f"{key}.aetherbc",
            self.root / f"{key}.mlir",
            self.root / f"{key}.meta.json",
        )

    def _touch_entry(self, key: str) -> None:
        for p in self._entry_files(key):
            if p.exists():
                try:
                    os.utime(p, None)
                except OSError:
                    pass

    def _evict_lru_if_needed(self, protect_key: str | None = None) -> int:
        if self.max_size_bytes is None:
            return 0
        entries: list[tuple[float, str, int]] = []
        total_bytes = 0
        for bc_path in self.root.glob("*.aetherbc"):
            key = bc_path.stem
            files = self._entry_files(key)
            sz = sum(f.stat().st_size for f in files if f.exists())
            mtime = bc_path.stat().st_mtime
            total_bytes += sz
            entries.append((mtime, key, sz))

        if total_bytes <= self.max_size_bytes:
            return 0

        entries.sort(key=lambda item: item[0])  # 最久未访问的条目排在最前
        evicted = 0
        for _, key, sz in entries:
            if total_bytes <= self.max_size_bytes:
                break
            if key == protect_key:
                continue
            for f in self._entry_files(key):
                if f.exists():
                    try:
                        f.unlink()
                    except OSError:
                        pass
            total_bytes -= sz
            evicted += 1
            self.evictions += 1
        return evicted

    def get_stats(self) -> dict[str, Any]:
        entries = list(self.root.glob("*.aetherbc"))
        total_bytes = sum(
            f.stat().st_size
            for bc in entries
            for f in self._entry_files(bc.stem)
            if f.exists()
        )
        return {
            "cache_dir": str(self.root),
            "entries": len(entries),
            "total_bytes": total_bytes,
            "max_size_bytes": self.max_size_bytes,
            "hits": self.hits,
            "misses": self.misses,
            "evictions": self.evictions,
            "dialect_abi": _current_abi_fingerprint(),
        }

    def clear(self) -> int:
        removed = 0
        for bc in list(self.root.glob("*.aetherbc")):
            for f in self._entry_files(bc.stem):
                if f.exists():
                    f.unlink()
            removed += 1
        return removed

    def get_or_compile(
        self,
        ir: GraphModuleIR,
        *,
        run_pipeline: bool = True,
        opt_pipeline: bool = False,
        specialize: Mapping[str, int] | None = None,
        inline_calls: bool = False,
        verify_on_hit: bool = True,
    ) -> CacheLookupResult:
        key = self.compute_key(
            ir,
            run_pipeline=run_pipeline,
            opt_pipeline=opt_pipeline,
            specialize=specialize,
            inline_calls=inline_calls,
        )
        bc_path, mlir_path, meta_path = self._entry_files(key)

        # 1. 缓存命中路径（毫秒级加载 + 更新 LRU 访问时间 + 可选 C++ 字节码完整性校验）
        if bc_path.exists() and meta_path.exists():
            try:
                bc_bytes = bc_path.read_bytes()
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                expected_digest = str(meta["content_digest"])
                if verify_on_hit:
                    core = _load_native_core()
                    ctx = core.Context()
                    mlir_text, actual_digest = core.verify_bytecode(ctx, bc_bytes)
                    if actual_digest != expected_digest:
                        raise RuntimeError("Cached bytecode digest mismatch")
                else:
                    mlir_text = mlir_path.read_text(encoding="utf-8") if mlir_path.exists() else ""
                self._touch_entry(key)
                self.hits += 1
                return CacheLookupResult(
                    artifact=NativeMLIRArtifact(
                        mlir_text=mlir_text,
                        bytecode=bc_bytes,
                        content_digest=expected_digest,
                        weight_plan=tuple(meta.get("weight_plan", ())),
                    ),
                    cache_hit=True,
                    cache_key=key,
                    bytecode_path=bc_path,
                )
            except Exception:
                pass

        # 2. 缓存未命中路径：调用原生 C++ MLIR-19 编译、原子落盘并执行 LRU 磁盘配额检查
        artifact = lower_ir_to_native_mlir(
            ir,
            run_pipeline=run_pipeline,
            opt_pipeline=opt_pipeline,
            specialize=specialize,
            inline_calls=inline_calls,
            verify_roundtrip=True,
        )
        self.misses += 1

        pid = os.getpid()
        tmp_bc = self.root / f".{key}.{pid}.aetherbc.tmp"
        tmp_mlir = self.root / f".{key}.{pid}.mlir.tmp"
        tmp_meta = self.root / f".{key}.{pid}.meta.tmp"
        tmp_bc.write_bytes(artifact.bytecode)
        tmp_mlir.write_text(artifact.mlir_text, encoding="utf-8")
        tmp_meta.write_text(
            json.dumps(
                {
                    "schema": CACHE_SCHEMA_VERSION,
                    "dialect_abi": _current_abi_fingerprint(),
                    "cache_key": key,
                    "graph_name": ir.name,
                    "content_digest": artifact.content_digest,
                    "bytecode_bytes": len(artifact.bytecode),
                    "weight_plan": list(artifact.weight_plan),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        os.replace(tmp_bc, bc_path)
        os.replace(tmp_mlir, mlir_path)
        os.replace(tmp_meta, meta_path)

        self._evict_lru_if_needed(protect_key=key)

        return CacheLookupResult(
            artifact=artifact,
            cache_hit=False,
            cache_key=key,
            bytecode_path=bc_path,
        )
