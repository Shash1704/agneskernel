"""Static safety scan of candidate code, run BEFORE anything executes.

We parse with `ast` (never exec) and reject code that imports outside numpy/numba/math,
touches dangerous builtins or modules, peeks at the reference, or lacks `def kernel`.
This is a first line of defence, not a security boundary: the sandbox subprocess
(isolated mode, minimal env, resource limits) is the second.
"""

from __future__ import annotations

import ast

from pydantic import BaseModel

from agneskernel.failures import FailureType
from agneskernel.spec import OperatorSpec

ALLOWED_IMPORTS = {"numpy", "numba", "math"}
BLOCKED_NAMES = {
    # from the project spec
    "open", "eval", "exec", "compile", "__import__", "globals", "locals",
    "os", "sys", "subprocess", "socket", "pickle", "ctypes",
    # extra: these let code reach blocked objects indirectly (e.g. getattr(np, "o"+"s"))
    "getattr", "setattr", "delattr", "vars", "breakpoint", "input", "importlib", "builtins",
}
# numpy can read and write files by itself (np.loadtxt("../.env", dtype=str) reads the API key
# file). A kernel only needs its input array, so all file I/O and native-code loaders are out (R9).
BLOCKED_NUMPY = {
    "load", "loadtxt", "genfromtxt", "fromfile", "fromregex", "save", "savez", "savez_compressed",
    "savetxt", "tofile", "memmap", "open_memmap", "DataSource", "npyio", "ctypeslib", "f2py",
    "distutils", "testing", "show_config", "info",
}


class SafetyResult(BaseModel):
    ok: bool
    failure_type: FailureType | None = None
    reasons: list[str] = []


def _root(module: str) -> str:
    return module.split(".")[0]


def scan(code: str, spec: OperatorSpec | None = None) -> SafetyResult:
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return SafetyResult(ok=False, failure_type="syntax", reasons=[f"SyntaxError line {e.lineno}: {e.msg}"])

    ref_fn = spec.reference.split(":")[1] if spec else None
    reasons: list[str] = []

    for node in ast.walk(tree):
        line = getattr(node, "lineno", "?")
        if isinstance(node, ast.Import):
            for alias in node.names:
                if _root(alias.name) not in ALLOWED_IMPORTS:
                    reasons.append(f"line {line}: import of '{alias.name}' is not allowed (only numpy, numba, math)")
                elif any(part in BLOCKED_NUMPY for part in alias.name.split(".")[1:]):  # import numpy.lib.npyio
                    reasons.append(f"line {line}: import of '{alias.name}' is not allowed")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if node.level or _root(mod) not in ALLOWED_IMPORTS:
                reasons.append(f"line {line}: import from '{mod or '.'}' is not allowed (only numpy, numba, math)")
            for alias in node.names:  # from numpy import loadtxt
                if alias.name in BLOCKED_NUMPY or alias.name in BLOCKED_NAMES:
                    reasons.append(f"line {line}: importing '{alias.name}' is not allowed")
            if any(part in BLOCKED_NUMPY for part in mod.split(".")[1:]):  # from numpy.lib.npyio import ...
                reasons.append(f"line {line}: import from '{mod}' is not allowed")
        elif isinstance(node, ast.Name):
            if node.id in BLOCKED_NAMES:
                reasons.append(f"line {line}: use of '{node.id}' is not allowed")
            elif node.id == "agneskernel" or node.id == ref_fn:
                reasons.append(f"line {line}: the kernel must not reference '{node.id}'")
        elif isinstance(node, ast.Attribute):
            # Dunder attributes (__class__, __subclasses__, __globals__...) are the classic
            # route out of any Python restriction, so block them all.
            if node.attr.startswith("__") and node.attr.endswith("__"):
                reasons.append(f"line {line}: dunder attribute '.{node.attr}' is not allowed")
            elif node.attr in BLOCKED_NAMES:
                reasons.append(f"line {line}: attribute '.{node.attr}' is not allowed")
            elif node.attr in BLOCKED_NUMPY:
                reasons.append(f"line {line}: '.{node.attr}' (file or native-code access) is not allowed")
        elif isinstance(node, ast.keyword) and node.arg == "fastmath":
            if not (isinstance(node.value, ast.Constant) and node.value.value is False):
                reasons.append(f"line {line}: fastmath must not be enabled")

    if not any(isinstance(n, ast.FunctionDef) and n.name == "kernel" for n in tree.body):
        reasons.append("no top-level function named 'kernel'")

    if reasons:
        return SafetyResult(ok=False, failure_type="safety", reasons=sorted(set(reasons)))
    return SafetyResult(ok=True)
