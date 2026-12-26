"""What a kernel may write inside `@njit(...)` and Numba's other compile functions.

Numba turns some of these arguments into code: a signature given as text goes through Python's `eval`,
and the options of `stencil` are pasted into source text that it runs. So text and anything that cannot be
read off the page (variables, `**options`) is refused, and only these are allowed: flags and numbers,
numba types, one-word options such as "numpy", a guvectorize layout such as "(n)->(n)", and functions
defined in the kernel itself.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Callable, Iterator

import numba

COMPILERS = {f"numba.{n}" for n in ("njit", "jit", "vectorize", "guvectorize", "stencil")}
TYPE_MAKERS = {"Array", "UniTuple", "Tuple", "List", "ListType", "Set", "DictType", "Optional"}
NUMBERS = {f"{m}.{n}" for m in ("numpy", "math") for n in ("nan", "inf")}
# Has no quotes and needs "->", which is not Python: whatever reads it, it cannot be run as code.
_LAYOUT = re.compile(r"[\w\s,()>-]*->[\w\s,()>-]*")


def is_type(name: str) -> bool:
    """Is 'numba.float64' or 'numba.types.Array' a Numba type, or something that makes one?"""
    module, _, member = name.rpartition(".")
    if module not in ("numba", "numba.types"):
        return False
    return (module == "numba.types" and member in TYPE_MAKERS) or isinstance(
        getattr(numba if module == "numba" else numba.types, member, None), numba.types.Type)


def _own_functions(tree: ast.AST) -> set[str]:
    """Names that can only be a function defined here: never assigned, imported or used as a parameter."""
    defined, other = set(), set()
    for n in ast.walk(tree):
        if isinstance(n, ast.FunctionDef):
            defined.add(n.name)
        elif isinstance(n, ast.arg):
            other.add(n.arg)
        elif isinstance(n, ast.Name) and not isinstance(n.ctx, ast.Load):
            other.add(n.id)
        elif isinstance(n, ast.ExceptHandler) and n.name:
            other.add(n.name)
        elif isinstance(n, ast.Import | ast.ImportFrom):
            other |= {a.asname or a.name for a in n.names}
    return defined - other


def _plain(node: ast.AST | None, member: Callable[[ast.AST], str | None], functions: set[str]) -> bool:
    """Is this argument harmless, whatever Numba does with it?"""
    def ok(n: ast.AST | None) -> bool:
        return _plain(n, member, functions)

    match node:
        case ast.Constant(value=str(text)):
            return text.isidentifier() or bool(_LAYOUT.fullmatch(text))
        case ast.Constant(value=value):
            return not isinstance(value, bytes)
        case ast.Tuple(elts=parts) | ast.List(elts=parts):
            return all(map(ok, parts))
        case ast.Dict(keys=keys, values=values):
            return None not in keys and all(map(ok, [*keys, *values]))
        case ast.UnaryOp(op=ast.USub() | ast.UAdd(), operand=inner):
            return ok(inner)
        case ast.Slice(lower=a, upper=b, step=c):
            return all(part is None or ok(part) for part in (a, b, c))
        case ast.Subscript(value=value, slice=index):
            return ok(value) and ok(index)
        case ast.Call(func=func, args=args, keywords=keywords):
            return is_type(member(func) or "") and all(map(ok, args)) and all(k.arg and ok(k.value) for k in keywords)
        case ast.Lambda():      # its body is scanned like the rest of the code
            return True
        case ast.Name(id=name) if name in functions:
            return True
    full = member(node) or ""
    return full in NUMBERS or is_type(full)


def problems(tree: ast.AST, member: Callable[[ast.AST], str | None]) -> Iterator[str]:
    """Every use of a compile function that is not a plain decorator or call. `member` gives the full
    name an expression stands for ('numba.njit'), or None."""
    functions = _own_functions(tree)
    direct = {id(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)}
    direct |= {id(d) for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) for d in n.decorator_list}
    for n in ast.walk(tree):
        if isinstance(n, ast.Name | ast.Attribute) and member(n) in COMPILERS and id(n) not in direct:
            yield f"line {n.lineno}: '{member(n)[6:]}' may only be used as a decorator or called directly"
        if isinstance(n, ast.Call) and member(n.func) in COMPILERS:
            args = [*n.args, *(k.value if k.arg else None for k in n.keywords)]     # None: **options
            if not all(a is not None and _plain(a, member, functions) for a in args):
                yield (f"line {n.lineno}: '{member(n.func)[6:]}' accepts only options written out in full "
                       "(parallel=True), numba types and functions defined here: no signature as text, "
                       "no variables, no **options")
