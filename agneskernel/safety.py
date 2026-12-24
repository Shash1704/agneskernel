"""Static safety scan of candidate code, run BEFORE anything executes.

We parse with `ast` (never exec) and reject code that imports outside numpy/numba/math,
touches dangerous builtins or modules, peeks at the reference, or lacks `def kernel`.
The allowed libraries are themselves full of ways out (numba's internals import tempfile, which
holds os), so the scan also looks up what each `np.something` really is and refuses submodules,
and a module may only be used as `module.name`: never renamed, passed on or modified.
This is a first line of defence, not a security boundary: the sandbox subprocess
(isolated mode, minimal env, resource limits) is the second.
"""

from __future__ import annotations

import ast
import math
import types

import numba
import numpy
from pydantic import BaseModel

from agneskernel.failures import FailureType
from agneskernel.spec import OperatorSpec

ALLOWED_IMPORTS = {"numpy", "numba", "math"}
MODULES = {"numpy": numpy, "numba": numba, "math": math}
# The submodules a kernel has an honest use for. Every other one is refused.
ALLOWED_SUBMODULES = {"numpy.linalg": numpy.linalg, "numba.types": numba.types, "numba.typed": numba.typed}
# numba is allowed name by name: it also exports gdb, objmode (runs plain Python) and cfunc (raw pointers).
ALLOWED_NUMBA = {"njit", "jit", "prange", "vectorize", "guvectorize", "stencil", "literally", "typeof",
                 "get_num_threads", "get_thread_id"}
BLOCKED_NAMES = {
    # from the project spec
    "open", "eval", "exec", "compile", "__import__", "globals", "locals",
    "os", "sys", "subprocess", "socket", "pickle", "ctypes",
    # extra: these let code reach blocked objects indirectly (e.g. getattr(np, "o"+"s"))
    "getattr", "setattr", "delattr", "vars", "breakpoint", "input", "importlib", "builtins", "help",
    # attributes that lead from a generator, coroutine or traceback to every builtin
    "gi_frame", "gi_code", "cr_frame", "cr_code", "ag_frame", "ag_code", "tb_frame", "tb_next",
    "f_globals", "f_builtins", "f_locals", "f_back", "func_globals",
}
# numpy can read and write files by itself (np.loadtxt("../.env", dtype=str) reads the API key
# file). A kernel only needs its input array, so all file I/O and native-code loaders are out (R9).
BLOCKED_NUMPY = {
    "load", "loadtxt", "genfromtxt", "fromfile", "fromregex", "save", "savez", "savez_compressed",
    "savetxt", "tofile", "memmap", "open_memmap", "DataSource", "npyio", "ctypeslib", "f2py",
    "distutils", "testing", "show_config", "info", "test", "dump", "dumps",
    "setbufsize", "seterrcall",      # change NumPy itself, which the benchmark times in the same process
}
ASSIGNABLE = {"shape", "flat", "real", "imag"}      # array attributes; assigning any other is refused


class SafetyResult(BaseModel):
    ok: bool
    failure_type: FailureType | None = None
    reasons: list[str] = []


def _root(module: str) -> str:
    return module.split(".")[0]


def _forbidden_member(module: str, name: str) -> str | None:
    """Why `module.name` may not be used, or None. A name that does not exist is let through: it
    fails when it runs, and that error tells the repair model more than we could."""
    full = f"{module}.{name}"
    if full in ALLOWED_SUBMODULES:
        return None
    try:
        value = getattr(MODULES.get(module) or ALLOWED_SUBMODULES[module], name)
    except Exception:
        return None
    if isinstance(value, types.ModuleType):
        return f"submodule '{full}' is not allowed"
    if module == "numba" and name not in ALLOWED_NUMBA and not isinstance(value, numba.types.Type):
        return f"'{full}' is not allowed"
    return None


def _module_names(tree: ast.AST) -> dict[str, str]:
    """Local name -> allowed module it stands for, e.g. {"np": "numpy", "types": "numba.types"}."""
    names = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name in MODULES or a.name in ALLOWED_SUBMODULES:
                    names[a.asname or _root(a.name)] = a.name if a.asname else _root(a.name)
        elif isinstance(node, ast.ImportFrom):
            for a in node.names:
                if f"{node.module}.{a.name}" in ALLOWED_SUBMODULES:
                    names[a.asname or a.name] = f"{node.module}.{a.name}"
    return names


def _module_of(node: ast.AST, names: dict[str, str]) -> str | None:
    """The allowed module an expression stands for (`np`, `np.linalg`), or None."""
    if isinstance(node, ast.Name):
        return names.get(node.id)
    if isinstance(node, ast.Attribute):
        parent = _module_of(node.value, names)
        if parent and f"{parent}.{node.attr}" in ALLOWED_SUBMODULES:
            return f"{parent}.{node.attr}"
    return None


def scan(code: str, spec: OperatorSpec | None = None) -> SafetyResult:
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return SafetyResult(ok=False, failure_type="syntax", reasons=[f"SyntaxError line {e.lineno}: {e.msg}"])

    ref_fn = spec.reference.split(":")[1] if spec else None
    reasons: list[str] = []
    names = _module_names(tree)
    used_as_module = {id(n.value) for n in ast.walk(tree) if isinstance(n, ast.Attribute)}

    for node in ast.walk(tree):
        line = getattr(node, "lineno", "?")
        if isinstance(node, ast.Import):
            for alias in node.names:
                if _root(alias.name) not in ALLOWED_IMPORTS:
                    reasons.append(f"line {line}: import of '{alias.name}' is not allowed (only numpy, numba, math)")
                elif any(part in BLOCKED_NUMPY for part in alias.name.split(".")[1:]):  # import numpy.lib.npyio
                    reasons.append(f"line {line}: import of '{alias.name}' is not allowed")
                elif alias.name not in MODULES and alias.name not in ALLOWED_SUBMODULES:
                    reasons.append(f"line {line}: import of submodule '{alias.name}' is not allowed")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if node.level or _root(mod) not in ALLOWED_IMPORTS:
                reasons.append(f"line {line}: import from '{mod or '.'}' is not allowed (only numpy, numba, math)")
            for alias in node.names:  # from numpy import loadtxt
                if alias.name in BLOCKED_NUMPY or alias.name in BLOCKED_NAMES:
                    reasons.append(f"line {line}: importing '{alias.name}' is not allowed")
            if any(part in BLOCKED_NUMPY for part in mod.split(".")[1:]):  # from numpy.lib.npyio import ...
                reasons.append(f"line {line}: import from '{mod}' is not allowed")
            elif not node.level and _root(mod) in ALLOWED_IMPORTS:
                if mod not in MODULES and mod not in ALLOWED_SUBMODULES:
                    reasons.append(f"line {line}: import from submodule '{mod}' is not allowed")
                    continue
                for alias in node.names:
                    if alias.name == "*" or alias.name.startswith("_"):
                        reasons.append(f"line {line}: importing '{alias.name}' from '{mod}' is not allowed")
                    elif why := _forbidden_member(mod, alias.name):
                        reasons.append(f"line {line}: {why}")
        elif isinstance(node, ast.Match):     # `case object(__globals__=g)` reads attributes unseen
            reasons.append(f"line {line}: match statements are not allowed")
        elif isinstance(node, ast.Name):
            if node.id.startswith("__") and node.id.endswith("__") and node.id != "__name__":
                reasons.append(f"line {line}: use of '{node.id}' is not allowed")
            elif node.id in names and id(node) not in used_as_module:
                reasons.append(f"line {line}: module '{node.id}' may only be used as '{node.id}.name'")
            elif node.id in BLOCKED_NAMES:
                reasons.append(f"line {line}: use of '{node.id}' is not allowed")
            elif node.id == "agneskernel" or node.id == ref_fn:
                reasons.append(f"line {line}: the kernel must not reference '{node.id}'")
        elif isinstance(node, ast.Attribute):
            module = _module_of(node.value, names)
            if module and (why := _forbidden_member(module, node.attr)):
                reasons.append(f"line {line}: {why}")
            elif _module_of(node, names) and id(node) not in used_as_module:      # la = np.linalg
                reasons.append(f"line {line}: module '{ast.unparse(node)}' may only be used as "
                               f"'{ast.unparse(node)}.name'")
            if not isinstance(node.ctx, ast.Load) and (module or node.attr not in ASSIGNABLE):
                reasons.append(f"line {line}: assigning to '.{node.attr}' is not allowed")
            # Dunder attributes (__class__, __subclasses__, __globals__...) are the classic
            # route out of any Python restriction, so block them all.
            if node.attr.startswith("__") and node.attr.endswith("__"):
                reasons.append(f"line {line}: dunder attribute '.{node.attr}' is not allowed")
            elif node.attr.startswith("_"):
                reasons.append(f"line {line}: private attribute '.{node.attr}' is not allowed")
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
