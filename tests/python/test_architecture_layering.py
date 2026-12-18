"""Automated Architecture & Layering Guardrail Suite (Route I).

Permanently enforces AetherCompiler's 3-layer separation and modularity bounds in CI:
  1. C++ Include DAG: Dialect <- Midend <- Backends (ZERO upward or cross-backend includes)
  2. Backend Python Purity: `backends/*` NEVER imports `aether.models`, `aether.interpreter`,
     `aether.nn`, `aether.graph`, or sibling backends
  3. Zero Demo/Benchmark Clutter inside `backends/`
  4. Frontend Strict Layering: `aether.nn` NEVER imports `aether.models`, and `aether.cli`
     dispatches exclusively via `backends.registry` (zero direct backend imports)
  5. God-File Modularity Budget: C++/C modules under `Midend/`, `Backends/CUDA/`, and
     `backends/cuda/runtime/` remain decomposed under clean line budgets
  6. Plugin Backend Registry Contract: lazy discovery + custom backend registration works
"""

from __future__ import annotations

import ast
from pathlib import Path
import re
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _iter_py_imports(py_file: Path) -> list[str]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"))
    mods: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                mods.append(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods.append(node.module)
    return mods


def test_cpp_compiler_include_dag_is_strictly_acyclic():
    """Enforce C++ header DAG: Dialect never includes Midend/Backends; Midend never includes Backends; Backends/<X> never includes Backends/<Y>."""
    inc_re = re.compile(r'#include\s+"(aether/[^"]+)"')
    violations: list[str] = []

    def check_dir(rel_dir: str, forbidden_prefixes: tuple[str, ...]):
        base = REPO_ROOT / rel_dir
        if not base.exists():
            return
        for fp in list(base.rglob("*.cpp")) + list(base.rglob("*.h")):
            txt = fp.read_text(encoding="utf-8", errors="ignore")
            for m in inc_re.finditer(txt):
                hdr = m.group(1)
                if any(hdr.startswith(p) for p in forbidden_prefixes):
                    violations.append(f"{fp.relative_to(REPO_ROOT)} -> {hdr}")

    check_dir("compiler/lib/Dialect", ("aether/Midend/", "aether/Backends/", "aether/Transforms/"))
    check_dir("compiler/include/aether/Dialect", ("aether/Midend/", "aether/Backends/", "aether/Transforms/"))
    check_dir("compiler/lib/Transforms", ("aether/Midend/", "aether/Backends/"))
    check_dir("compiler/lib/Midend", ("aether/Backends/",))
    check_dir("compiler/include/aether/Midend", ("aether/Backends/",))

    backends = ("CUDA", "NPU", "RISCV")
    for be in backends:
        siblings = tuple(f"aether/Backends/{s}/" for s in backends if s != be)
        check_dir(f"compiler/lib/Backends/{be}", siblings)
        check_dir(f"compiler/include/aether/Backends/{be}", siblings)

    assert not violations, f"C++ compiler include DAG violations: {violations}"


def test_backends_directory_has_zero_demo_or_benchmark_scripts():
    """All demo/benchmark/DSE scripts must live in top-level `examples/` or `benchmarks/`, never in `backends/`."""
    forbidden_prefixes = ("demo_", "benchmark_", "run_qwen3_", "codesign_dse")
    offenders = [
        str(p.relative_to(REPO_ROOT))
        for p in (REPO_ROOT / "backends").rglob("*.py")
        if "__pycache__" not in p.parts and p.name.startswith(forbidden_prefixes)
    ]
    assert not offenders, f"Found demo/benchmark scripts inside backends/: {offenders}"


def test_backends_python_modules_are_strictly_isolated_from_frontend_and_siblings():
    """Every backend Python module may depend ONLY on `midend` and its own target package."""
    forbidden_frontend = ("aether.models", "aether.interpreter", "aether.nn", "aether.graph")
    backend_dirs = ("cuda", "npu_isa", "npu_sim", "riscv", "x86_cpu")
    violations: list[str] = []

    for be in backend_dirs:
        be_root = REPO_ROOT / "backends" / be
        sibling_prefixes = tuple(f"backends.{s}" for s in backend_dirs if s != be)
        for fp in be_root.rglob("*.py"):
            if "__pycache__" in fp.parts:
                continue
            for mod in _iter_py_imports(fp):
                if any(mod == f or mod.startswith(f + ".") for f in forbidden_frontend):
                    violations.append(f"{fp.relative_to(REPO_ROOT)} imports frontend module {mod!r}")
                if any(mod == s or mod.startswith(s + ".") for s in sibling_prefixes):
                    violations.append(f"{fp.relative_to(REPO_ROOT)} imports sibling backend {mod!r}")

    assert not violations, f"Backend isolation violations: {violations}"


def test_frontend_nn_has_no_cycle_with_models_and_cli_uses_registry():
    """Enforce `aether.nn` never imports `aether.models`, and `aether.cli` never hard-imports any backend implementation."""
    nn_violations: list[str] = []
    for fp in (REPO_ROOT / "python/aether/nn").rglob("*.py"):
        if "__pycache__" in fp.parts:
            continue
        for mod in _iter_py_imports(fp):
            if mod == "aether.models" or mod.startswith("aether.models."):
                nn_violations.append(f"{fp.relative_to(REPO_ROOT)} imports {mod!r}")
    assert not nn_violations, f"aether.nn -> aether.models cycle detected: {nn_violations}"

    cli_imports = _iter_py_imports(REPO_ROOT / "python/aether/cli.py")
    hard_be = [
        m for m in cli_imports
        if m.startswith("backends.") and m != "backends.registry"
    ]
    assert not hard_be, f"cli.py must dispatch through backends.registry, not import {hard_be}"


def test_modular_file_line_budgets_and_pure_cuda_runtime():
    """Prevent regression back into 2,500+ line God files and keep legacy LLM harness out of compiler runtime."""
    checked_roots = [
        ("compiler/lib/Midend", 1250),
        ("compiler/lib/Backends/CUDA", 800),
        ("backends/cuda/runtime", 1250),
    ]
    oversized: list[str] = []
    for rel_root, max_lines in checked_roots:
        for ext in ("*.cpp", "*.c", "*.inc", "*.h"):
            for fp in (REPO_ROOT / rel_root).rglob(ext):
                n = len(fp.read_text(encoding="utf-8").splitlines())
                if n > max_lines:
                    oversized.append(f"{fp.relative_to(REPO_ROOT)}: {n} lines > budget {max_lines}")
    assert not oversized, f"Oversized monolithic compiler/runtime files detected: {oversized}"

    # Pure CUDA compiler runtime must never contain legacy Route G/G+ handwritten LLM harness
    for fp in (REPO_ROOT / "backends/cuda/runtime").rglob("*"):
        if fp.is_file():
            txt = fp.read_text(encoding="utf-8", errors="ignore")
            assert "aether_cuda_llm_create" not in txt, f"Legacy LLM bench harness leaked into {fp}"
            assert "aether_cuda_bench_bf16_gemm" not in txt, f"Legacy microbench leaked into {fp}"

    assert (REPO_ROOT / "benchmarks/cuda/aether_cuda_llm_bench_rt.c").is_file()


def test_backend_registry_lazy_discovery_and_extensibility():
    """Verify `backends.registry` exposes all 5 built-in targets and supports plugging in custom NPU targets."""
    from backends.registry import BackendSpec, get_backend, list_backends, register_backend

    names = list_backends()
    for expected in ("x86_cpu", "riscv_gc", "riscv_gcv", "cuda", "npu_sim", "npu_isa"):
        assert expected in names
        spec = get_backend(expected)
        assert spec.name == expected
        assert callable(spec.handler)

    # Verify custom third-party NPU target plugs in cleanly without editing cli.py
    dummy_called = {"ok": False}

    def _dummy_npu(mid_manifest_path, be_dir, out_root, opts):
        dummy_called["ok"] = True
        return {"artifact_path": "dummy.bin", "runtime_abi_path": "dummy.abi.json"}

    register_backend(BackendSpec("custom_npu_test", "Unit-test NPU plugin", True, _dummy_npu))
    try:
        assert "custom_npu_test" in list_backends()
        res = get_backend("custom_npu_test").handler(Path("a"), Path("b"), Path("c"), {})
        assert dummy_called["ok"] and res["artifact_path"] == "dummy.bin"
    finally:
        from backends import registry as _reg
        _reg._REGISTRY.pop("custom_npu_test", None)


def test_llvm_style_multilevel_directory_layout():
    """Verify LLVM-style multi-level hierarchy for compiler/, runtime/, targets/, docs/, benchmarks/, tests/."""
    required_dirs = [
        "compiler/lib/Midend/Conversion",
        "compiler/lib/Midend/Transforms",
        "compiler/lib/Midend/Target",
        "compiler/lib/Backends/CUDA",
        "compiler/lib/Backends/RISCV",
        "compiler/lib/Backends/NPU",
        "runtime/lib/Core",
        "runtime/lib/Serving",
        "runtime/lib/NPU",
        "targets/cpu",
        "targets/gpu",
        "targets/npu",
        "tests/mlir/Dialect",
        "tests/mlir/Transforms",
        "tests/mlir/Conversion",
        "tests/mlir/Diagnostics",
        "benchmarks/cuda",
        "benchmarks/riscv",
        "benchmarks/npu_sim",
        "docs/architecture",
        "docs/frontend",
        "docs/midend",
        "docs/backends",
        "docs/runtime",
    ]
    missing = [d for d in required_dirs if not (REPO_ROOT / d).is_dir()]
    assert not missing, f"Missing LLVM-style multi-level directories: {missing}"


def test_refactored_complexity_hotspots_stay_bounded():
    """Ensure ZERO functions across the entire repo exceed CC > 80 and all 8 refactored hotspots stay bounded."""
    from tools.complexity_audit import audit_repository

    rep = audit_repository(REPO_ROOT)
    assert rep["top_cc_hotspots"][0]["cc"] <= 80, f"Repo max CC regressed above 80: {rep['top_cc_hotspots'][0]}"
    guarded_files = {
        "compiler/lib/Backends/CUDA/AetherOutlineCUDAKernels.cpp": 45,
        "compiler/lib/Backends/CUDA/CUDAHorizontalFusion.cpp": 40,
        "compiler/lib/Midend/Transforms/AetherStaticMemoryPlan.cpp": 40,
        "compiler/lib/Backends/NPU/AetherEmitNPUCmdStream.cpp": 45,
        "python/aether/importers/onnx_importer.py": 35,
        "python/aether/importers/torch_export.py": 35,
        "python/aether/interpreter/engine.py": 35,
        "python/aether/interpreter/torch_backend.py": 35,
    }
    for h in rep["top_cc_hotspots"]:
        lim = guarded_files.get(h["file"])
        if lim is not None:
            assert h["cc"] <= lim, f"Hotspot regression in {h['file']}::{h['name']} (CC={h['cc']} > {lim})"
