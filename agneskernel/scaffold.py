"""`cli new-op`: create a new operator from one NumPy expression, as exactly two files.

    python -m agneskernel.cli new-op swish --expr "x / (1.0 + np.exp(-x))"

writes
    agneskernel/specs/swish.yaml        the spec (dtypes, shapes, tolerances, notes)
    agneskernel/operators/swish.py      reference, hidden cases, cost model, RELATIONS = []

and the operator is usable at once (`cli run swish`, the web UI, the board): the registry
finds it with no list to edit. That is the M9 promise: a new operator needs two new
files and nothing else. It is also the plan for a judge's live suggestion (M21).

The expression is a function of a 2D float array `x` and may use `np` and `math`, e.g.
"np.maximum(x, 0)" or "x - x.max(axis=-1, keepdims=True)". It must return an array of the
same shape and dtype as x. The scaffold checks that on generated cases before keeping the
files, and removes them again if it fails, so a bad expression leaves nothing behind.

Generic edge cases are generated (large, tiny, mixed sign, constant rows, non-contiguous,
NaN/inf). Things the scaffold cannot know are left for a person, and the command says so:
operator-specific edge cases, metamorphic relations, and `exact()` (without it, float64
cases on this Mac get a tolerance check only, and the report says so).
"""

from __future__ import annotations

import ast
import importlib
import importlib.util
import keyword
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

import numpy as np

from agneskernel.config import SPECS_DIR
from agneskernel.registry import OPERATORS_DIR, contract_problems
from agneskernel.spec import load_spec

NAME_RE = re.compile(r"^[a-z][a-z0-9_]{0,39}$")
ALLOWED_NAMES = {"x", "np", "math"}
DEFAULT_SHAPES = [[1, 7], [16, 384], [512, 4096]]


@dataclass(frozen=True)
class Scaffold:
    name: str
    spec_path: Path
    module_path: Path
    checked_cases: int


def check_name(name: str, specs_dir: Path = SPECS_DIR, operators_dir: Path = OPERATORS_DIR) -> None:
    """A usable, new operator name, or ValueError saying why not."""
    if not NAME_RE.match(name) or keyword.iskeyword(name):
        raise ValueError(f"operator name {name!r} must be lower case letters, digits and _, start with a "
                         "letter and be at most 40 characters (it becomes a Python module name)")
    for path in (specs_dir / f"{name}.yaml", operators_dir / f"{name}.py"):
        if path.exists():
            raise ValueError(f"{path.parent.name}/{path.name} already exists: pick another name "
                             "(new-op never overwrites an operator)")


def check_expr(expr: str) -> None:
    """The expression must be one Python expression over x, np and math. ValueError if not.
    This is a typo guard, not a sandbox: the person running new-op is writing code for
    their own operator, which they could edit directly."""
    try:
        tree = ast.parse(expr.strip(), mode="eval")
    except SyntaxError as e:
        raise ValueError(f"--expr is not a valid Python expression: {e.msg}") from None
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id not in ALLOWED_NAMES:
            raise ValueError(f"--expr uses `{node.id}`; it may only use x, np and math "
                             "(write numbers as literals, e.g. 0.5)")
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            raise ValueError(f"--expr uses `.{node.attr}`; private attributes are not allowed")
        if isinstance(node, (ast.Lambda, ast.NamedExpr, ast.Await, ast.Yield, ast.YieldFrom)):
            raise ValueError("--expr must be a plain expression (no lambda, :=, await or yield)")
    if not any(isinstance(n, ast.Name) and n.id == "x" for n in ast.walk(tree)):
        raise ValueError("--expr must use the input `x`")


def _q(text: str) -> str:
    """A YAML double-quoted string."""
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def spec_text(name: str, expr: str, description: str) -> str:
    shapes = ", ".join(f"[{r}, {c}]" for r, c in DEFAULT_SHAPES)
    return f"""\
name: {name}
reference: agneskernel.operators.{name}:reference
signature: "def kernel(x: np.ndarray) -> np.ndarray"
description: {_q(description)}
dtypes: [float32, float64]
shape_names: [rows, cols]
# Made by `cli new-op`. 1x7 and 16x384 are small enough for the mpmath oracle (if you add
# exact() to the module); 512x4096 is the benchmark size.
shapes: [{shapes}]
# Used where no higher-precision answer exists (float64 on this Mac without exact()), and
# as a secondary metric everywhere. Tighten or loosen them with a reason written here.
tolerances:
  float32: {{rtol: 1.0e-5, atol: 1.0e-6}}
  float64: {{rtol: 1.0e-10, atol: 1.0e-12}}
allowed_backends: [numba]
notes: |
  The reference computes, on a 2D array x: {expr}
  Match it exactly, including NaN and inf positions. The output has the same shape and
  dtype as x. x may be a transposed (Fortran-ordered) view.
"""


def module_text(name: str, expr: str, description: str, flops_per_element: int) -> str:
    return f'''\
"""{name}: {description}

Made by `cli new-op` from the expression

    {expr}

Everything the contract needs is here, so the operator works as it is. To make it
better (see EXTENDING.md):
  * add edge cases specific to this operator to CASE_KINDS / _make (keep "normal" first:
    it is the benchmark input);
  * add metamorphic relations to RELATIONS (see operators/softmax.py);
  * add exact(x) in mpmath, so small float64 cases are checked in ULPs on machines
    without a wider long double (see operators/gelu.py).
"""

from __future__ import annotations

import math  # noqa: F401  (available to the expression)

import numpy as np

from agneskernel.types import Case, Relation

SIGNATURE = "def kernel(x: np.ndarray) -> np.ndarray"


def reference(x: np.ndarray) -> np.ndarray:
    """{description}"""
    with np.errstate(all="ignore"):
        return {expr}


# Order matters: the random stream is drawn in this order, so a seed reproduces a run.
# The first case is also the benchmark input, so it must be an ordinary input.
CASE_KINDS = (
    "normal",          # ~N(0, 1)
    "large",           # ~1e4 * N(0, 1)
    "tiny",            # ~1e-30 * N(0, 1)
    "mixed_sign",      # uniform in [-50, 50]
    "constant_rows",   # every element of a row equal
    "non_contiguous",  # a transposed view (Fortran strides)
    "with_nan_inf",    # one NaN, one +inf, one -inf
)


def _make(kind: str, shape: tuple[int, int], dtype: np.dtype, rng: np.random.Generator) -> np.ndarray:
    rows, cols = shape
    if kind == "non_contiguous":
        return rng.standard_normal((cols, rows)).astype(dtype).T
    x = rng.standard_normal(shape)
    if kind == "large":
        x = 1e4 * x
    elif kind == "tiny":
        x = 1e-30 * x
    elif kind == "mixed_sign":
        x = rng.uniform(-50.0, 50.0, shape)
    elif kind == "constant_rows":
        x = np.repeat(rng.uniform(-10.0, 10.0, (rows, 1)), cols, axis=1)
    elif kind == "with_nan_inf":
        flat = x.reshape(-1)
        picks = rng.choice(flat.size, size=min(3, flat.size), replace=False)
        for p, v in zip(picks, (np.nan, np.inf, -np.inf), strict=False):
            flat[p] = v
    return np.ascontiguousarray(x, dtype=dtype)


def make_cases(dtype: np.dtype, shape: tuple, rng: np.random.Generator) -> list[Case]:
    """The hidden cases for one dtype and spec shape [rows, cols]."""
    if len(shape) != 2:
        raise ValueError(f"{name} expects a 2D shape [rows, cols], got {{list(shape)}}")
    shape = (int(shape[0]), int(shape[1]))
    return [Case(kind, (_make(kind, shape, np.dtype(dtype), rng),)) for kind in CASE_KINDS]


def bytes_moved(x: np.ndarray) -> int:
    """Read x once, write an output of the same size once."""
    return 2 * x.nbytes


def flops(x: np.ndarray) -> int:
    """{flops_per_element} floating-point operation(s) per element (given to new-op; transcendental
    functions such as exp count as 1)."""
    return {flops_per_element} * x.size


# Metamorphic relations: none yet. Add Relation(...) objects here (see operators/softmax.py).
RELATIONS: list[Relation] = []
'''


def _load_module(name: str, path: Path) -> ModuleType:
    """Import the new module from its file, under its real package name, without caching it."""
    mod_name = f"agneskernel.operators.{name}"
    spec = importlib.util.spec_from_file_location(mod_name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # Not loader.exec_module: that also writes a __pycache__ file, which would outlive a refused operator.
    exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), module.__dict__)
    return module


def smoke_check(name: str, module: ModuleType, specs_dir: Path) -> int:
    """Load the spec, check the contract, and run the reference on every case of the two
    small shapes in both dtypes. Returns the number of cases checked; ValueError on a problem."""
    spec = load_spec(name, specs_dir)
    problems = contract_problems(spec, module)
    if problems:
        raise ValueError("the new operator does not meet the contract:\n- " + "\n- ".join(problems))
    rng = np.random.default_rng(0)
    checked = 0
    for dtype in spec.dtypes:
        for shape in spec.shapes[:2]:
            for case in module.make_cases(np.dtype(dtype), tuple(shape), rng):
                (x,) = case.args
                try:
                    out = module.reference(x)
                except Exception as e:
                    raise ValueError(f"the expression fails on the {dtype} case '{case.name}': "
                                     f"{type(e).__name__}: {e}") from None
                if not isinstance(out, np.ndarray) or out.shape != x.shape:
                    got = out.shape if isinstance(out, np.ndarray) else f"a single {type(out).__name__} value"
                    raise ValueError(f"the expression must return an array shaped like x {x.shape}; "
                                     f"on the {dtype} case '{case.name}' it returned {got}")
                if out.dtype != x.dtype:
                    raise ValueError(f"the expression turns {dtype} into {out.dtype}: the output must keep "
                                     "the input dtype (write constants as plain numbers like 0.5, not "
                                     "np.float64(0.5))")
                checked += 1
    return checked


def new_operator(name: str, expr: str, description: str | None = None, flops_per_element: int = 1,
                 specs_dir: Path = SPECS_DIR, operators_dir: Path = OPERATORS_DIR) -> Scaffold:
    """Write the two files, check them, and remove them again if the check fails."""
    check_name(name, specs_dir, operators_dir)
    expr = " ".join(expr.split())
    check_expr(expr)
    if flops_per_element < 1:
        raise ValueError("--flops must be at least 1 per element")
    description = (description or f"Computes {expr} on a 2D array x.").strip()
    if '"""' in description or "\n" in description:
        raise ValueError("--description must be one line without triple quotes")
    spec_path = specs_dir / f"{name}.yaml"
    module_path = operators_dir / f"{name}.py"
    spec_path.write_text(spec_text(name, expr, description))
    module_path.write_text(module_text(name, expr, description, flops_per_element))
    try:
        checked = smoke_check(name, _load_module(name, module_path), specs_dir)
    except BaseException:
        spec_path.unlink(missing_ok=True)
        module_path.unlink(missing_ok=True)
        raise
    finally:
        sys.modules.pop(f"agneskernel.operators.{name}", None)
        importlib.invalidate_caches()   # so the registry's import sees the new file
    return Scaffold(name, spec_path, module_path, checked)
