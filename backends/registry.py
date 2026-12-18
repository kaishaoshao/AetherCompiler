"""Pluggable Backend Registry for AetherCompiler (Route I).

Provides lazy, plugin-style discovery and dispatch for all Contract #2 -> target
backends (`x86_cpu`, `cuda`, `riscv_gc`, `riscv_gcv`, `npu_sim`) without any
eager cross-backend or frontend-to-backend imports.

Future proprietary NPU backend teams can plug in a new target by calling
`register_backend(BackendSpec(...))` without modifying `aether/cli.py`.
"""

from __future__ import annotations

from dataclasses import dataclass
import importlib
from pathlib import Path
from typing import Any, Callable


@dataclass(frozen=True)
class BackendSpec:
    name: str
    description: str
    default_dma_staging: bool
    handler: Callable[[Path, Path, Path, dict[str, Any]], dict[str, Any]]


_REGISTRY: dict[str, BackendSpec] = {}


def register_backend(spec: BackendSpec) -> None:
    """Register (or override) a pluggable backend target."""
    _REGISTRY[spec.name] = spec


def list_backends() -> tuple[str, ...]:
    """Return all registered backend target names."""
    return tuple(_REGISTRY.keys())


def get_backend(name: str) -> BackendSpec:
    if name not in _REGISTRY:
        raise ValueError(
            f"Unsupported backend {name!r}; registered backends: {list(_REGISTRY.keys())}"
        )
    return _REGISTRY[name]


def _compile_x86_cpu(
    mid_manifest_path: Path, be_dir: Path, out_root: Path, opts: dict[str, Any]
) -> dict[str, Any]:
    mod = importlib.import_module("backends.x86_cpu.compile_x86")
    abi = mod.compile_midend_to_so(
        mid_manifest_path, be_dir, opt_level=opts.get("opt_level", "O3")
    )
    return {
        "artifact_path": str(Path(abi["shared_library"]).relative_to(out_root)),
        "runtime_abi_path": str(Path(abi["runtime_abi_path"]).relative_to(out_root)),
    }


def _compile_cuda(
    mid_manifest_path: Path, be_dir: Path, out_root: Path, opts: dict[str, Any]
) -> dict[str, Any]:
    mod = importlib.import_module("backends.cuda.compile_cuda")
    abi = mod.compile_midend_to_cuda(
        mid_manifest_path, be_dir, opt_level=opts.get("opt_level", "O3")
    )
    return {
        "artifact_path": str(Path(abi["shared_library"]).relative_to(out_root)),
        "runtime_abi_path": str(Path(abi["runtime_abi_path"]).relative_to(out_root)),
        "ptx_path": str(Path(abi["ptx_path"]).relative_to(out_root)),
        "outlined_cuda_calls": abi.get("outlined_cuda_calls", 0),
        "outlined_cuda_fp8_calls": abi.get("outlined_cuda_fp8_calls", 0),
    }


def _make_riscv_handler(rv_arch: str) -> Callable[[Path, Path, Path, dict[str, Any]], dict[str, Any]]:
    def _compile_riscv(
        mid_manifest_path: Path, be_dir: Path, out_root: Path, opts: dict[str, Any]
    ) -> dict[str, Any]:
        mod = importlib.import_module("backends.riscv.compile_riscv")
        abi = mod.compile_midend_to_riscv(
            mid_manifest_path,
            be_dir,
            arch=rv_arch,
            vlen_bits=opts.get("vlen_bits", 256),
            opt_level=opts.get("opt_level", "O3"),
            outline_ukernel=opts.get("outline_ukernel", False),
        )
        return {
            "artifact_path": str(Path(abi["elf_path"]).relative_to(out_root)),
            "runtime_abi_path": str(Path(abi["runtime_abi_path"]).relative_to(out_root)),
            "outlined_ukernel_calls": abi.get("outlined_ukernel_calls", 0),
            "outlined_fp8_ukernel_calls": abi.get("outlined_fp8_ukernel_calls", 0),
            "rvv_vector_insn_count": abi.get("rvv_vector_insn_count", 0),
        }

    return _compile_riscv


def _compile_npu_sim(
    mid_manifest_path: Path, be_dir: Path, out_root: Path, opts: dict[str, Any]
) -> dict[str, Any]:
    mod = importlib.import_module("backends.npu_sim.npu_sim")
    cs = mod.compile_midend_to_npu_cmdstream(
        mid_manifest_path,
        be_dir,
        target_profile=opts.get("target_profile"),
        target_json=opts.get("target_json"),
        enable_pingpong=True,
        num_cores=opts.get("num_cores", 1),
    )
    sim = mod.simulate_npu_cmdstream(cs)
    return {
        "artifact_path": str(Path(cs["cmdstream_path"]).relative_to(out_root)),
        "runtime_abi_path": str(mid_manifest_path.relative_to(out_root)),
        "npu_sim_summary": {
            "total_cycles": sim["total_cycles"],
            "latency_ms": sim["latency_ms"],
            "cube_util_pct": sim["cube_util_pct"],
            "dma_util_pct": sim["dma_util_pct"],
        },
    }




def _compile_npu_isa(
    mid_manifest_path: Path, be_dir: Path, out_root: Path, opts: dict[str, Any]
) -> dict[str, Any]:
    mod = importlib.import_module("backends.npu_isa.compile_npu_isa")
    abi = mod.compile_midend_to_npu_isa(mid_manifest_path, be_dir)
    return {
        "artifact_path": str(Path(abi["firmware_path"]).relative_to(out_root)),
        "runtime_abi_path": str(Path(abi["runtime_abi_path"]).relative_to(out_root)),
        "npu_isa_version": abi["isa_version"],
        "npu_num_insns": abi["num_insns"],
    }

def _register_builtin_backends() -> None:
    register_backend(BackendSpec("x86_cpu", "LLVM-19 x86_64 native shared library", False, _compile_x86_cpu))
    register_backend(BackendSpec("riscv_gc", "LLVM-19 RISC-V RV64GC static ELF", False, _make_riscv_handler("rv64gc")))
    register_backend(BackendSpec("riscv_gcv", "LLVM-19 RISC-V RV64GCV (RVV 1.0) static ELF", False, _make_riscv_handler("rv64gcv")))
    register_backend(BackendSpec("cuda", "LLVM-19 NVPTX64 PTX 8.5 + pure-C99 CUDA Driver RT", False, _compile_cuda))
    register_backend(BackendSpec("npu_sim", "Cycle-accurate multi-core NPU command-stream simulator", True, _compile_npu_sim))
    register_backend(BackendSpec("npu_isa", "AetherNPU-64 v1.0 64-bit binary ISA firmware & pure-C99 ISS", True, _compile_npu_isa))


_register_builtin_backends()


def compile_midend_for_backend(
    backend: str,
    mid_manifest_path: Path,
    be_dir: Path,
    out_root: Path,
    **opts: Any,
) -> dict[str, Any]:
    """Lazily dispatch Contract #2 midend artifact to the registered backend handler."""
    spec = get_backend(backend)
    return spec.handler(mid_manifest_path, be_dir, out_root, opts)
