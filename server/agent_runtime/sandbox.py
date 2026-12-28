"""Restricted Python Calculation Sandbox for deterministic legal & financial math.

Security layers:
1. Static AST gate: blocks dangerous imports, builtins (open/eval/exec/__import__),
   and dunder attribute traversal (__class__/__subclasses__/__globals__).
2. Isolated subprocess (`python -I -S` compatible, stripped environment, temp cwd).
3. Hard wall-clock timeout, CPU time limit (RLIMIT_CPU), and stdout/stderr truncation.
"""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import tempfile
import textwrap
import time
from dataclasses import asdict, dataclass
from typing import Any

ALLOWED_IMPORTS = frozenset({
    "math",
    "decimal",
    "datetime",
    "calendar",
    "statistics",
    "fractions",
    "json",
    "itertools",
    "functools",
    "collections",
    "re",
})

BLOCKED_CALL_NAMES = frozenset({
    "open",
    "eval",
    "exec",
    "compile",
    "__import__",
    "input",
    "breakpoint",
    "globals",
    "locals",
    "vars",
    "dir",
    "getattr",
    "setattr",
    "delattr",
    "memoryview",
    "type",
    "object",
})

BLOCKED_ATTR_PREFIX = "__"


@dataclass
class SandboxResult:
    ok: bool
    stdout: str
    stderr: str
    result_value: Any
    duration_ms: int
    blocked_reason: str = ""
    code_hash: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def validate_python_ast(code: str) -> tuple[bool, str]:
    """Statically verify code uses only safe math/date/data constructs."""
    if not code or not code.strip():
        return False, "Empty code payload"
    if len(code) > 12_000:
        return False, "Code exceeds 12,000-character sandbox limit"
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        return False, f"SyntaxError at line {exc.lineno}: {exc.msg}"

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_pkg = alias.name.split(".")[0]
                if root_pkg not in ALLOWED_IMPORTS:
                    return False, f"Disallowed import '{alias.name}' (allowed: {sorted(ALLOWED_IMPORTS)})"
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".")[0]
            if mod not in ALLOWED_IMPORTS:
                return False, f"Disallowed import from '{node.module}'"
        elif isinstance(node, ast.Name):
            if node.id in BLOCKED_CALL_NAMES or node.id.startswith(BLOCKED_ATTR_PREFIX):
                return False, f"Disallowed identifier '{node.id}'"
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith(BLOCKED_ATTR_PREFIX):
                return False, f"Disallowed dunder attribute access '.{node.attr}'"
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in BLOCKED_CALL_NAMES:
                return False, f"Disallowed builtin call '{node.func.id}()'"
    return True, ""


_HARNESS_WRAPPER = r'''
import json, math, decimal, datetime, calendar, statistics, fractions, sys
try:
    import resource
    resource.setrlimit(resource.RLIMIT_CPU, (3, 3))
except Exception:
    pass

_USER_CODE = json.loads(sys.stdin.read())
_SAFE_BUILTINS = {
    "abs": abs, "all": all, "any": any, "bool": bool, "dict": dict,
    "divmod": divmod, "enumerate": enumerate, "filter": filter, "float": float,
    "frozenset": frozenset, "int": int, "isinstance": isinstance, "len": len,
    "list": list, "map": map, "max": max, "min": min, "pow": pow, "print": print,
    "range": range, "reversed": reversed, "round": round, "set": set,
    "slice": slice, "sorted": sorted, "str": str, "sum": sum, "tuple": tuple,
    "zip": zip, "Exception": Exception, "ValueError": ValueError,
    "ZeroDivisionError": ZeroDivisionError,
}

def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    allowed = {
        "math", "decimal", "datetime", "calendar", "statistics",
        "fractions", "json", "itertools", "functools", "collections", "re",
    }
    root = name.split(".")[0]
    if root not in allowed:
        raise ImportError(f"Sandbox blocked import: {name}")
    return __import__(name, globals, locals, fromlist, level)

_SAFE_BUILTINS["__import__"] = _safe_import

_ns = {
    "__builtins__": _SAFE_BUILTINS,
    "math": math,
    "Decimal": decimal.Decimal,
    "ROUND_HALF_UP": decimal.ROUND_HALF_UP,
    "date": datetime.date,
    "datetime": datetime.datetime,
    "timedelta": datetime.timedelta,
    "result": None,
}
exec(compile(_USER_CODE, "<legal_sandbox>", "exec"), _ns, _ns)
if "result" in _ns and _ns["result"] is not None:
    print("__SANDBOX_RESULT__=" + json.dumps(_ns["result"], ensure_ascii=False, default=str))
'''


class PythonSandbox:
    """Subprocess-isolated deterministic Python math & legal schedule evaluator."""

    def __init__(self, timeout_s: float = 3.0, max_output_chars: int = 8000):
        self.timeout_s = max(0.5, min(float(timeout_s), 10.0))
        self.max_output_chars = max_output_chars

    def execute(self, code: str) -> SandboxResult:
        import hashlib

        t0 = time.perf_counter()
        code_clean = textwrap.dedent(str(code or "")).strip()
        code_hash = hashlib.sha256(code_clean.encode("utf-8")).hexdigest()[:12]

        ok, reason = validate_python_ast(code_clean)
        if not ok:
            return SandboxResult(
                ok=False,
                stdout="",
                stderr=reason,
                result_value=None,
                duration_ms=int((time.perf_counter() - t0) * 1000),
                blocked_reason=reason,
                code_hash=code_hash,
            )

        with tempfile.TemporaryDirectory(prefix="legal_sandbox_") as tmpdir:
            env = {
                "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                "PYTHONIOENCODING": "utf-8",
                "PYTHONDONTWRITEBYTECODE": "1",
            }
            try:
                proc = subprocess.run(
                    [sys.executable, "-I", "-c", _HARNESS_WRAPPER],
                    input=json.dumps(code_clean),
                    text=True,
                    capture_output=True,
                    timeout=self.timeout_s,
                    cwd=tmpdir,
                    env=env,
                )
            except subprocess.TimeoutExpired:
                return SandboxResult(
                    ok=False,
                    stdout="",
                    stderr=f"Sandbox timeout after {self.timeout_s:.1f}s",
                    result_value=None,
                    duration_ms=int((time.perf_counter() - t0) * 1000),
                    blocked_reason="timeout",
                    code_hash=code_hash,
                )

        duration_ms = int((time.perf_counter() - t0) * 1000)
        raw_out = proc.stdout or ""
        raw_err = (proc.stderr or "")[: self.max_output_chars]
        result_value: Any = None
        clean_lines: list[str] = []
        for line in raw_out.splitlines():
            if line.startswith("__SANDBOX_RESULT__="):
                try:
                    result_value = json.loads(line[len("__SANDBOX_RESULT__=") :])
                except Exception:
                    result_value = line[len("__SANDBOX_RESULT__=") :]
            else:
                clean_lines.append(line)

        stdout = "\n".join(clean_lines)[: self.max_output_chars]
        return SandboxResult(
            ok=proc.returncode == 0,
            stdout=stdout,
            stderr=raw_err,
            result_value=result_value,
            duration_ms=duration_ms,
            blocked_reason="" if proc.returncode == 0 else "runtime_error",
            code_hash=code_hash,
        )
