"""Commercial Source-Highlighted Compiler Diagnostics for AetherCompiler Frontend.

拦截 C++ MLIR-19 (`ScopedDiagCapture`) 与 Python 前端校验报错，结合 `FileLineColLoc`
自动渲染带 Python 用户源码上下文、波浪线高亮定位与针对性修复建议的商业级诊断消息。
"""

from __future__ import annotations

from pathlib import Path
import re


_LOC_PATTERNS = (
    # C++ MLIR ScopedDiagCapture: /path/to/file.py:42:0: error: ...
    re.compile(r"(?P<file>(?:[A-Za-z]:)?[^\s:]+\.py):(?P<line>\d+)(?::\d+)?:\s*(?:error:\s*)?"),
    # Python ir.py: ... at /path/to/file.py:42: ...
    re.compile(r"at\s+(?P<file>(?:[A-Za-z]:)?[^\s:]+\.py):(?P<line>\d+)"),
)


def _infer_hint(message: str) -> str | None:
    lower = message.lower()
    if "cross-device" in lower or "transfer" in lower:
        return "Insert `ops.transfer(tensor, target_device)` before combining tensors across different devices."
    if "matmul" in lower and ("k-dim" in lower or "mismatch" in lower or "contracting" in lower):
        return "Verify matmul inner K dimensions match, or insert `ops.transpose(weight, [1, 0])` for [out, in] weights."
    if "aether.call" in lower and "unknown" in lower:
        return "Define the callee subgraph first using `with g.subgraph(name, input_types):` before calling `ops.call(name, ...)`."
    if "aether_r." in lower or "relaxed" in lower:
        return "Run `g.build_ir(run_pipeline=True)` or `--aether-frontend-pipeline` to legalize relaxed ops into strict `aether` IR."
    if "axis" in lower and "range" in lower:
        return "Check that the normalized axis satisfies `0 <= axis < tensor.rank`."
    return None


def _render_source_snippet(file_path: str, line_no: int, context: int = 1) -> str | None:
    p = Path(file_path)
    if not p.is_file() or line_no <= 0:
        return None
    try:
        lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return None
    if line_no > len(lines):
        return None

    start = max(1, line_no - context)
    end = min(len(lines), line_no + context)
    width = len(str(end))
    rendered: list[str] = [f"  --> {file_path}:{line_no}"]
    rendered.append(f"{' ' * (width + 1)} |")
    for idx in range(start, end + 1):
        src = lines[idx - 1]
        marker = ">" if idx == line_no else " "
        rendered.append(f"{marker}{idx:>{width}} | {src}")
        if idx == line_no:
            lead = len(src) - len(src.lstrip(" \t"))
            span = max(1, len(src.strip()))
            rendered.append(f" {' ' * width} | {' ' * lead}{'^' * span}")
    rendered.append(f"{' ' * (width + 1)} |")
    return "\n".join(rendered)


def format_compiler_diagnostic(
    raw_message: str,
    *,
    stage: str = "AetherCompiler Frontend",
    hint: str | None = None,
) -> str:
    """将原始 C++/Python 编译错误美化为带源码高亮与修复建议的结构化诊断文本。"""
    file_path: str | None = None
    line_no: int = 0
    for pat in _LOC_PATTERNS:
        m = pat.search(raw_message)
        if m:
            file_path = m.group("file")
            line_no = int(m.group("line"))
            break

    parts = [f"error[{stage}]: {raw_message.strip()}"]
    if file_path and line_no > 0:
        snippet = _render_source_snippet(file_path, line_no)
        if snippet:
            parts.append(snippet)

    resolved_hint = hint or _infer_hint(raw_message)
    if resolved_hint:
        parts.append(f"  = help: {resolved_hint}")
    return "\n".join(parts)


class AetherCompileError(RuntimeError):
    """商业级结构化编译错误（继承 RuntimeError，保持与现有测试/调用方 100% 兼容）。"""

    def __init__(
        self,
        raw_message: str,
        *,
        stage: str = "AetherCompiler Frontend",
        hint: str | None = None,
    ):
        self.raw_message = raw_message
        self.stage = stage
        self.hint = hint or _infer_hint(raw_message)
        formatted = format_compiler_diagnostic(raw_message, stage=stage, hint=self.hint)
        super().__init__(formatted)
