"""Automated Architecture & Layering Guardrail Suite (Layout B — 6 Top-Level Dirs).

Permanently enforces AetherCompiler's 3-layer separation and vertical cohesion in CI:
  1. 6-Dir Root Layout: ONLY `src/`, `models/`, `tests/`, `benchmarks/`, `docs/`, `tools/`
  2. C++ Include DAG: Frontend <- Midend <- Backends/<X> (ZERO upward or cross-backend includes)
  3. Backend Python Isolation: `src/backends/*` NEVER imports frontend (`aether.*`, `models.*`) or sibling backends
  4. Zero Demo/Benchmark Clutter inside `src/backends/`
  5. Frontend Strict Layering: `src/frontend/python/aether/nn` NEVER imports `models`; `cli.py` uses `backends.registry`
  6. Modularity Line Budgets & Repo-Wide Complexity Gate (`Max CC <= 80`)
  7. Plugin Backend Registry Contract: lazy discovery + custom backend registration
"""

from __future__ import annotations

import ast
from pathlib import Path
import re
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(REPO_ROOT / "src"), str(REPO_ROOT / "src" / "frontend" / "python"), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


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


def test_six_dir_layout_b_hierarchy():
    """Verify the clean 6-top-level-directory Layout B hierarchy."""
    allowed_top = {"src", "models", "tests", "benchmarks", "docs", "tools"}
    ignored = {".git", ".github", "build", ".venv", ".pytest_cache", "__pycache__"}
    actual_top = {d.name for d in REPO_ROOT.iterdir() if d.is_dir() and d.name not in ignored}
    assert actual_top == allowed_top, f"Unexpected top-level dirs: {sorted(actual_top)} != {sorted(allowed_top)}"

    required_dirs = [
        "src/frontend/include/aether/Dialect",
        "src/frontend/lib/Dialect",
        "src/frontend/bindings",
        "src/frontend/python/aether",
        "src/frontend/python/aether/analysis",
        "src/midend/include/aether/Midend",
        "src/midend/lib/Conversion",
        "src/midend/lib/Transforms",
        "src/midend/profiles/cpu",
        "src/midend/profiles/gpu",
        "src/midend/profiles/npu",
        "src/midend/profiles/virtual_npu",
        "src/backends/cuda/lib",
        "src/backends/cuda/runtime/kernels",
        "src/backends/riscv/lib",
        "src/backends/npu/lib",
        "src/backends/npu/sim",
        "src/backends/npu/isa",
        "src/backends/x86",
        "src/runtime/include/aether",
        "src/runtime/lib/Core",
        "src/runtime/lib/Serving",
        "src/runtime/lib/NPU",
        "src/tools/aether-opt",
        "models/qwen3",
        "tests/mlir/Dialect",
        "tests/mlir/Transforms",
        "tests/mlir/Conversion",
        "tests/mlir/Diagnostics",
        "tests/python",
        "tests/runtime",
        "benchmarks/cuda",
        "benchmarks/riscv",
        "benchmarks/npu",
        "benchmarks/examples",
        "docs/architecture",
        "docs/frontend",
        "docs/midend",
        "docs/backends",
        "docs/runtime",
        "docs/tutorials/01-frontend",
        "docs/tutorials/02-midend",
        "docs/tutorials/03-backends",
        "docs/tutorials/04-runtime-serving",
    ]
    missing = [d for d in required_dirs if not (REPO_ROOT / d).is_dir()]
    assert not missing, f"Missing Layout B directories: {missing}"
    # no_confusing_target_dirs: ensure Target/targets naming collision never returns
    bad_target_dirs = [
        str(p.relative_to(REPO_ROOT))
        for p in (REPO_ROOT / 'src').rglob('*')
        if p.is_dir() and p.name.lower() in {'target', 'targets'}
    ]
    assert not bad_target_dirs, f"Confusing target/targets directories returned: {bad_target_dirs}"


def test_cpp_compiler_include_dag_is_strictly_acyclic():
    """Enforce C++ header DAG: Frontend never includes Midend/Backends; Midend never includes Backends; Backends/<X> never includes Backends/<Y>."""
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

    check_dir("src/frontend/lib/Dialect", ("aether/Midend/", "aether/Backends/", "aether/Transforms/"))
    check_dir("src/frontend/include/aether/Dialect", ("aether/Midend/", "aether/Backends/", "aether/Transforms/"))
    check_dir("src/frontend/lib/Transforms", ("aether/Midend/", "aether/Backends/"))
    check_dir("src/midend", ("aether/Backends/",))

    backends = (("cuda", "CUDA"), ("npu", "NPU"), ("riscv", "RISCV"))
    for be_dir, be_inc in backends:
        siblings = tuple(f"aether/Backends/{s_inc}/" for _, s_inc in backends if s_inc != be_inc)
        check_dir(f"src/backends/{be_dir}", siblings)

    assert not violations, f"C++ compiler include DAG violations: {violations}"


def test_backends_directory_has_zero_demo_or_benchmark_scripts():
    """All demo/benchmark/DSE scripts must live in top-level `benchmarks/`, never in `src/backends/`."""
    forbidden_prefixes = ("demo_", "benchmark_", "run_qwen3_", "codesign_dse")
    offenders = [
        str(p.relative_to(REPO_ROOT))
        for p in (REPO_ROOT / "src/backends").rglob("*.py")
        if "__pycache__" not in p.parts and p.name.startswith(forbidden_prefixes)
    ]
    assert not offenders, f"Found demo/benchmark scripts inside src/backends/: {offenders}"


def test_backends_python_modules_are_strictly_isolated_from_frontend_and_siblings():
    """Every backend Python module may depend ONLY on `midend` and its own target package."""
    forbidden_frontend = ("aether.models", "models", "aether.interpreter", "aether.nn", "aether.graph")
    backend_dirs = ("cuda", "npu", "riscv", "x86")
    violations: list[str] = []

    for be in backend_dirs:
        be_root = REPO_ROOT / "src/backends" / be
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
    """Enforce `aether.nn` never imports `models`, and `aether.cli` never hard-imports any backend implementation."""
    nn_violations: list[str] = []
    for fp in (REPO_ROOT / "src/frontend/python/aether/nn").rglob("*.py"):
        if "__pycache__" in fp.parts:
            continue
        for mod in _iter_py_imports(fp):
            if mod in ("aether.models", "models") or mod.startswith(("aether.models.", "models.")):
                nn_violations.append(f"{fp.relative_to(REPO_ROOT)} imports {mod!r}")
    assert not nn_violations, f"aether.nn -> models cycle detected: {nn_violations}"

    cli_imports = _iter_py_imports(REPO_ROOT / "src/frontend/python/aether/cli.py")
    hard_be = [
        m for m in cli_imports
        if m.startswith("backends.") and m != "backends.registry"
    ]
    assert not hard_be, f"cli.py must dispatch through backends.registry, not import {hard_be}"


def test_modular_file_line_budgets_and_pure_cuda_runtime():
    """Prevent regression back into 2,500+ line God files and keep legacy LLM harness out of compiler runtime."""
    checked_roots = [
        ("src/midend/lib", 1250),
        ("src/backends/cuda/lib", 800),
        ("src/backends/cuda/runtime", 1250),
    ]
    oversized: list[str] = []
    for rel_root, max_lines in checked_roots:
        for ext in ("*.cpp", "*.c", "*.inc", "*.h"):
            for fp in (REPO_ROOT / rel_root).rglob(ext):
                n = len(fp.read_text(encoding="utf-8").splitlines())
                if n > max_lines:
                    oversized.append(f"{fp.relative_to(REPO_ROOT)}: {n} lines > budget {max_lines}")
    assert not oversized, f"Oversized monolithic compiler/runtime files detected: {oversized}"

    for fp in (REPO_ROOT / "src/backends/cuda/runtime").rglob("*"):
        if fp.is_file():
            txt = fp.read_text(encoding="utf-8", errors="ignore")
            assert "aether_cuda_llm_create" not in txt, f"Legacy LLM bench harness leaked into {fp}"
            assert "aether_cuda_bench_bf16_gemm" not in txt, f"Legacy microbench leaked into {fp}"

    assert (REPO_ROOT / "benchmarks/cuda/aether_cuda_llm_bench_rt.c").is_file()


def test_backend_registry_lazy_discovery_and_extensibility():
    """Verify `backends.registry` exposes all built-in targets and supports plugging in custom NPU targets."""
    from backends.registry import BackendSpec, get_backend, list_backends, register_backend

    names = list_backends()
    for expected in ("x86_cpu", "riscv_gc", "riscv_gcv", "cuda", "npu_sim", "npu_isa"):
        assert expected in names
        spec = get_backend(expected)
        assert spec.name == expected
        assert callable(spec.handler)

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


def test_refactored_complexity_hotspots_stay_bounded():
    """Ensure ZERO functions across the entire repo exceed CC > 80 and all 8 refactored hotspots stay bounded."""
    from tools.complexity_audit import audit_repository

    rep = audit_repository(REPO_ROOT)
    assert rep["top_cc_hotspots"][0]["cc"] <= 80, f"Repo max CC regressed above 80: {rep['top_cc_hotspots'][0]}"
    guarded_files = {
        "src/backends/cuda/lib/AetherOutlineCUDAKernels.cpp": 45,
        "src/backends/cuda/lib/CUDAHorizontalFusion.cpp": 40,
        "src/midend/lib/Transforms/AetherStaticMemoryPlan.cpp": 40,
        "src/backends/npu/lib/AetherEmitNPUCmdStream.cpp": 45,
        "src/frontend/python/aether/importers/onnx_importer.py": 35,
        "src/frontend/python/aether/importers/torch_export.py": 35,
        "src/frontend/python/aether/interpreter/engine.py": 35,
        "src/frontend/python/aether/interpreter/torch_backend.py": 35,
    }
    for rel, max_cc in guarded_files.items():
        file_ccs = [f["cc"] for f in rep["all_functions"] if f["file"] == rel]
        assert file_ccs, f"No functions found in {rel}"
        assert max(file_ccs) <= max_cc, f"{rel} max CC={max(file_ccs)} exceeded bound {max_cc}"
