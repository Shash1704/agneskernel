"""Static safety scan of candidate code, run BEFORE anything executes.

We parse with `ast` (never exec) and reject code that imports outside numpy/numba/math,
touches dangerous builtins or modules, peeks at the reference, or lacks `def kernel`.
The allowed libraries are themselves full of ways out (numba's internals import tempfile, which
holds os), so the scan also looks up what each `np.something` really is and refuses submodules,
and a module may only be used as `module.name`: never renamed, passed on or modified. On anything that
is not a module, only the attributes of arrays, numbers and Python's containers are allowed. What may be
passed to Numba's compile functions is in numba_args.py.
The scan reads the same bytes Python will load, and refuses characters a reviewer cannot see: a person
approves the kernel they read, so that must be the kernel that runs.
This is a first line of defence, not a security boundary: the sandbox subprocess
(isolated mode, minimal env, resource limits) is the second.
"""

from __future__ import annotations

import ast
import codecs
import math
import re
import types
import unicodedata

import numba
import numpy
from pydantic import BaseModel

from agneskernel import numba_args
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
    "setbufsize", "seterrcall", "seterr",      # change NumPy itself, which the benchmark times in the same process
}
# type(name, bases, members) makes a class; see the rule against classes below.
BLOCKED_BUILTINS = {"type"}
# What an attribute of anything but a module may be: something arrays, numbers or Python's containers have.
# Not format(): it reads attributes named inside a string.
_VALUES = (numpy.ndarray, numpy.ones(1).flags, numpy.float64, numpy.dtype, numpy.finfo(float), numpy.iinfo(int),
           numpy.ufunc, numpy.flatiter, numpy.nditer, float, int, complex, str, bytes, list, dict, tuple, set,
           range, slice(None), ValueError)
ALLOWED_ATTRIBUTES = {a for v in _VALUES for a in dir(v) if not a.startswith("_")} - {"format", "format_map"} | {
    "empty", "empty_list",                                                         # numba.typed
    "eigenvalues", "eigenvectors", "U", "S", "Vh", "Q", "R", "sign", "logabsdet"}      # numpy.linalg results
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
    allowed = {"numba": name in ALLOWED_NUMBA or numba_args.is_type(full), "numba.types": numba_args.is_type(full),
               "numba.typed": name in ("List", "Dict")}
    return None if allowed.get(module, True) else f"'{full}' is not allowed"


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


def _members(tree: ast.AST) -> dict[str, str]:
    """Local name -> what `from module import name` made it stand for, e.g. {"njit": "numba.njit"}."""
    return {a.asname or a.name: f"{n.module}.{a.name}"
            for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) for a in n.names}


def _module_of(node: ast.AST, names: dict[str, str]) -> str | None:
    """The allowed module an expression stands for (`np`, `np.linalg`), or None."""
    if isinstance(node, ast.Name):
        return names.get(node.id)
    if isinstance(node, ast.Attribute):
        parent = _module_of(node.value, names)
        if parent and f"{parent}.{node.attr}" in ALLOWED_SUBMODULES:
            return f"{parent}.{node.attr}"
    return None


_COOKIE = re.compile(r"[ \t\f]*#.*?coding[:=][ \t]*([-\w.]+)")      # how Python finds a file's encoding


def _is_utf8(codec: str) -> bool:
    try:
        return codecs.lookup(codec).name == "utf-8"
    except LookupError:
        return False


def _unreadable(code: str) -> list[str]:
    """Reasons why what a person sees could differ from what Python runs."""
    out = []
    for n, line in enumerate(code.replace("\r\n", "\n").split("\n"), 1):
        hidden = {c for c in line if c != "\t" and unicodedata.category(c) in ("Cc", "Cf", "Zl", "Zp")}
        out += [f"line {n}: invisible character U+{ord(c):04X} is not allowed" for c in sorted(hidden)]
        cookie = _COOKIE.match(line) if n <= 2 else None
        if cookie and not _is_utf8(cookie[1]):
            out.append(f"line {n}: the file encoding must be UTF-8, not '{cookie[1]}'")
    return out


def scan(code: str, spec: OperatorSpec | None = None) -> SafetyResult:
    def syntax(reason: str) -> SafetyResult:
        return SafetyResult(ok=False, failure_type="syntax", reasons=[reason])

    try:
        data = code.encode("utf-8")
    except UnicodeEncodeError:
        return syntax("the code contains characters that are not valid Unicode text")
    if reasons := _unreadable(code):
        return SafetyResult(ok=False, failure_type="safety", reasons=reasons)
    try:
        return _scan_tree(ast.parse(data), spec)
    except SyntaxError as e:
        return syntax(f"SyntaxError line {e.lineno}: {e.msg}")
    except (RecursionError, MemoryError):
        return syntax("the code is nested too deeply to be read")


def _scan_tree(tree: ast.Module, spec: OperatorSpec | None) -> SafetyResult:
    ref_fn = spec.reference.split(":")[1] if spec else None
    reasons: list[str] = []
    names = _module_names(tree)
    members = _members(tree)
    used_as_module = {id(n.value) for n in ast.walk(tree) if isinstance(n, ast.Attribute)}

    def member(node: ast.AST) -> str | None:
        if isinstance(node, ast.Name):
            return members.get(node.id)
        module = _module_of(node.value, names) if isinstance(node, ast.Attribute) else None
        return f"{module}.{node.attr}" if module else None

    reasons += numba_args.problems(tree, member)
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
        elif isinstance(node, ast.ClassDef):    # its special methods run where no name or call shows it
            reasons.append(f"line {line}: classes are not allowed")
        elif isinstance(node, ast.Name):
            if node.id.startswith("__") and node.id.endswith("__") and node.id != "__name__":
                reasons.append(f"line {line}: use of '{node.id}' is not allowed")
            elif node.id in names and id(node) not in used_as_module:
                reasons.append(f"line {line}: module '{node.id}' may only be used as '{node.id}.name'")
            elif node.id in BLOCKED_NAMES or node.id in BLOCKED_BUILTINS:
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
            elif not module and node.attr not in ALLOWED_ATTRIBUTES:
                reasons.append(f"line {line}: attribute '.{node.attr}' is not allowed (only those of arrays, "
                               "numbers and Python's own containers)")
        elif isinstance(node, ast.keyword) and node.arg == "fastmath":
            if not (isinstance(node.value, ast.Constant) and node.value.value is False):
                reasons.append(f"line {line}: fastmath must not be enabled")

    if not any(isinstance(n, ast.FunctionDef) and n.name == "kernel" for n in tree.body):
        reasons.append("no top-level function named 'kernel'")

    if reasons:
        return SafetyResult(ok=False, failure_type="safety", reasons=sorted(set(reasons)))
    return SafetyResult(ok=True)
