#!/usr/bin/env python3
"""Zero-dependency Repo-Wide Code Complexity & Maintainability Auditor for AetherCompiler.

Computes:
  - Python (AST-exact): per-function McCabe Cyclomatic Complexity (CC), LOC, max nesting depth
  - C / C++ (comment/string-stripped lexical parser): per-function CC, LOC, max brace depth
  - File-level size distribution and Top-N complexity hotspots across core layers
    (`compiler/`, `runtime/`, `backends/`, `midend/`, `python/aether/`, `tools/`).
"""

from __future__ import annotations

import argparse
import ast
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re

REPO_ROOT = Path(__file__).resolve().parents[1]
CORE_DIRS = ("src/frontend", "src/midend", "src/backends", "src/runtime", "src/tools", "models", "tools")


@dataclass
class FuncMetric:
    file: str
    lang: str
    name: str
    line: int
    loc: int
    cc: int
    max_depth: int


def _py_func_metrics(node: ast.AST, rel: str) -> FuncMetric:
    cc = 1
    max_depth = 0

    def walk(n: ast.AST, depth: int) -> None:
        nonlocal cc, max_depth
        is_branch = isinstance(
            n,
            (ast.If, ast.For, ast.AsyncFor, ast.While, ast.ExceptHandler, ast.With, ast.AsyncWith, ast.IfExp),
        )
        if is_branch:
            cc += 1
            depth += 1
            if depth > max_depth:
                max_depth = depth
        elif isinstance(n, ast.BoolOp):
            cc += max(0, len(n.values) - 1)
        elif isinstance(n, ast.comprehension):
            cc += 1 + len(n.ifs)
        for child in ast.iter_child_nodes(n):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            walk(child, depth)

    for stmt in getattr(node, "body", []):
        walk(stmt, 0)
    start = getattr(node, "lineno", 1)
    end = getattr(node, "end_lineno", start)
    return FuncMetric(rel, "python", getattr(node, "name", "<fn>"), start, max(1, end - start + 1), cc, max_depth)


def analyze_python_file(fp: Path, repo_root: Path) -> list[FuncMetric]:
    rel = str(fp.relative_to(repo_root))
    tree = ast.parse(fp.read_text(encoding="utf-8"))
    out: list[FuncMetric] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            out.append(_py_func_metrics(node, rel))
    return out


_C_COMMENT_STR_RE = re.compile(
    r"//[^\n]*|/\*[\s\S]*?\*/|\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\])*'"
)
_C_DECISION_RE = re.compile(r"\b(if|for|while|case|catch)\b|&&|\|\||\?")
_C_FN_HEAD_RE = re.compile(r"([A-Za-z_][\w:~]*)\s*\([^;{}]*\)\s*(?:const\s*)?(?:override\s*)?\{")
_C_SKIP_NAMES = {"if", "for", "while", "switch", "catch", "else", "do", "return", "sizeof", "alignof"}


def _strip_c_comments_and_strings(src: str) -> str:
    def _repl(m: re.Match[str]) -> str:
        s = m.group(0)
        return "\n" * s.count("\n")
    return _C_COMMENT_STR_RE.sub(_repl, src)


def analyze_c_cpp_file(fp: Path, repo_root: Path) -> list[FuncMetric]:
    rel = str(fp.relative_to(repo_root))
    lang = "cpp" if fp.suffix in (".cpp", ".hpp") else "c"
    clean = _strip_c_comments_and_strings(fp.read_text(encoding="utf-8", errors="ignore"))
    out: list[FuncMetric] = []
    n = len(clean)
    pos = 0
    while pos < n:
        m = _C_FN_HEAD_RE.search(clean, pos)
        if not m:
            break
        fname = m.group(1)
        if fname in _C_SKIP_NAMES:
            pos = m.end()
            continue
        brace_start = m.end() - 1
        # Verify brace is at top-level or struct/namespace level (skip inside function bodies)
        prefix = clean[:brace_start]
        # Walk balanced braces to find function end
        depth = 0
        max_d = 0
        i = brace_start
        while i < n:
            ch = clean[i]
            if ch == "{":
                depth += 1
                if depth - 1 > max_d:
                    max_d = depth - 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    break
            i += 1
        body = clean[brace_start : i + 1]
        start_line = prefix.count("\n") + 1
        loc = body.count("\n") + 1
        cc = 1 + len(_C_DECISION_RE.findall(body))
        if loc >= 4:
            out.append(FuncMetric(rel, lang, fname, start_line, loc, cc, max_d))
        pos = i + 1
    return out


def audit_repository(repo_root: Path = REPO_ROOT) -> dict:
    funcs: list[FuncMetric] = []
    file_locs: list[tuple[int, str]] = []
    layer_stats: dict[str, dict[str, int]] = {}

    for rel_dir in CORE_DIRS:
        root = repo_root / rel_dir
        if not root.exists():
            continue
        l_files = 0
        l_loc = 0
        for fp in sorted(root.rglob("*")):
            if not fp.is_file() or "__pycache__" in fp.parts or "tests" in fp.parts:
                continue
            if fp.suffix not in (".py", ".c", ".cpp", ".h", ".inc"):
                continue
            loc = len(fp.read_text(encoding="utf-8", errors="ignore").splitlines())
            l_files += 1
            l_loc += loc
            file_locs.append((loc, str(fp.relative_to(repo_root))))
            if fp.suffix == ".py":
                funcs.extend(analyze_python_file(fp, repo_root))
            elif fp.suffix in (".c", ".cpp", ".inc"):
                funcs.extend(analyze_c_cpp_file(fp, repo_root))
        layer_stats[rel_dir] = {"files": l_files, "loc": l_loc}

    file_locs.sort(reverse=True)
    by_cc = sorted(funcs, key=lambda x: (-x.cc, -x.loc))
    by_loc = sorted(funcs, key=lambda x: (-x.loc, -x.cc))

    cc_vals = [f.cc for f in funcs]
    avg_cc = sum(cc_vals) / len(cc_vals) if cc_vals else 0.0
    green = sum(1 for c in cc_vals if c <= 15)
    yellow = sum(1 for c in cc_vals if 16 <= c <= 30)
    red = sum(1 for c in cc_vals if c > 30)

    return {
        "summary": {
            "total_core_files": len(file_locs),
            "total_core_loc": sum(x[0] for x in file_locs),
            "total_functions": len(funcs),
            "avg_cc": round(avg_cc, 2),
            "median_cc": sorted(cc_vals)[len(cc_vals) // 2] if cc_vals else 0,
            "green_cc_le_15": green,
            "yellow_cc_16_30": yellow,
            "red_cc_gt_30": red,
            "green_pct": round(100.0 * green / len(cc_vals), 1) if cc_vals else 100.0,
        },
        "layer_stats": layer_stats,
        "largest_files": [{"loc": l, "file": f} for l, f in file_locs[:10]],
        "top_cc_hotspots": [asdict(f) for f in by_cc[:15]],
        "all_functions": [asdict(m) for m in funcs],
        "top_loc_functions": [asdict(f) for f in by_loc[:10]],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Audit code complexity across AetherCompiler core layers")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    rep = audit_repository(REPO_ROOT)
    if args.json:
        print(json.dumps(rep, indent=2))
        return
    s = rep["summary"]
    print(f"=== AetherCompiler Code Complexity Audit ===")
    print(f"Core files: {s['total_core_files']} | Core LOC: {s['total_core_loc']:,} | Functions: {s['total_functions']}")
    print(f"Avg CC: {s['avg_cc']:.2f} | Median CC: {s['median_cc']} | Green(<=15): {s['green_cc_le_15']} ({s['green_pct']}%) | Yellow(16-30): {s['yellow_cc_16_30']} | Red(>30): {s['red_cc_gt_30']}")
    print("\n--- Layer Breakdown ---")
    for k, v in rep["layer_stats"].items():
        print(f"  {k:16s}: {v['files']:3d} files | {v['loc']:6,d} LOC")
    print("\n--- Top 10 Largest Core Files ---")
    for item in rep["largest_files"]:
        print(f"  {item['loc']:5d} LOC  {item['file']}")
    print("\n--- Top 15 Cyclomatic Complexity Hotspots ---")
    for f in rep["top_cc_hotspots"]:
        print(f"  CC={f['cc']:3d} | LOC={f['loc']:4d} | depth={f['max_depth']:2d} | {f['file']}:{f['line']} :: {f['name']}")


if __name__ == "__main__":
    main()
