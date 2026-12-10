"""Commercial SHA-256 Disk Compilation Cache for Native C++ MLIR-19 `.aetherbc` Artifacts."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
from typing import Mapping

from aether.graph.ir import GraphModuleIR
from aether.graph.native_bridge import NativeMLIRArtifact, _load_native_core, lower_ir_to_native_mlir

CACHE_SCHEMA_VERSION = "aether-bc-v1"


@dataclass(frozen=True)
class CacheLookupResult:
    artifact: NativeMLIRArtifact
    cache_hit: bool
    cache_key: str
    bytecode_path: Path


class CompileCache:
    """基于内容指纹（SHA-256）的 `.aetherbc` 磁盘编译缓存。

    缓存键同时覆盖：
      - `ir.content_digest()`（图结构、算子、类型、符号参数与属性）
      - `run_pipeline` / `opt_pipeline` / `specialize`（完整编译选项）
      - `CACHE_SCHEMA_VERSION`（契约格式版本）
    采用原子临时文件 + `os.replace` 写入，保证多进程并发编译安全无脏读！
    """

    def __init__(self, cache_dir: str | Path | None = None):
        if cache_dir is None:
            env_dir = os.environ.get("AETHER_CACHE_DIR")
            cache_dir = Path(env_dir) if env_dir else (Path.home() / ".cache" / "aether_compiler")
        self.root = Path(cache_dir)
        self.root.mkdir(parents=True, exist_ok=True)
        self.hits = 0
        self.misses = 0

    def compute_key(
        self,
        ir: GraphModuleIR,
        *,
        run_pipeline: bool = True,
        opt_pipeline: bool = False,
        specialize: Mapping[str, int] | None = None,
        inline_calls: bool = False,
    ) -> str:
        payload = {
            "schema": CACHE_SCHEMA_VERSION,
            "ir_digest": ir.content_digest(),
            "run_pipeline": bool(run_pipeline),
            "opt_pipeline": bool(opt_pipeline),
            "inline_calls": bool(inline_calls),
            "specialize": dict(sorted((str(k), int(v)) for k, v in (specialize or {}).items())),
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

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
        bc_path = self.root / f"{key}.aetherbc"
        mlir_path = self.root / f"{key}.mlir"
        meta_path = self.root / f"{key}.meta.json"

        # 1. 缓存命中路径（毫秒级加载 + 可选 C++ 字节码完整性校验）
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
                # 缓存损坏时自动降级为重新编译并原子覆盖
                pass

        # 2. 缓存未命中路径：调用原生 C++ MLIR-19 编译并原子落盘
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

        return CacheLookupResult(
            artifact=artifact,
            cache_hit=False,
            cache_key=key,
            bytecode_path=bc_path,
        )
