"""Automatic mutation testing of the gate.

Take a CORRECT kernel per operator (kernels/external/example/<operator>.py), make many
small one-place changes to it with `ast` and run every mutant through the real checks.
A good gate rejects ("kills") almost all of them. The mutation score is killed / total.

Mutation operators (each applied at one place at a time):
  swap + and -, * and /         a + b      -> a - b
  delete a term in a sum         a + b      -> a        and  -> b
  += becomes =, += becomes -=    s += t     -> s = t
  comparison boundaries          a < b      -> a <= b   (and >, >=, <=, >=)
  range bounds +-1               range(a,b) -> range(a, b + 1), range(a, b - 1), ...
  numeric constants              0.25 -> 0.5, 1 -> 2, 0.0 -> 1.0

A mutant that survives is not automatically a gate weakness: some mutants are
equivalent (e.g. `x > m` -> `x >= m` when finding a maximum gives the same answer), and
some change the output but stay inside the accuracy contract (ULP error <= k x NumPy's).
Each survivor is triaged by a person in redteam/survivors.yaml as `equivalent`,
`within_tolerance` or `weakness`, with a reason; the report lists any survivor nobody has
triaged yet.

Every mutant of one operator sees the same hidden inputs (one seed, recorded), so the
score is reproducible; survivors are re-checked on two more fresh seeds before they are
reported, so a mutant is not called a survivor because of one lucky draw.
"""

from __future__ import annotations

import ast
import copy
import hashlib
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from agneskernel.config import PACKAGE_DIR
from agneskernel.inputs import generate_cases, new_seed
from agneskernel.pipeline import evaluate_code
from agneskernel.registry import get_operator

EXAMPLES_DIR = PACKAGE_DIR.parent / "kernels" / "external" / "example"
TRIAGE_FILE = PACKAGE_DIR / "redteam" / "survivors.yaml"
EXTRA_SEEDS = 2
VERDICTS = ("equivalent", "within_tolerance", "weakness")

_SWAP_BIN = {ast.Add: ast.Sub, ast.Sub: ast.Add, ast.Mult: ast.Div, ast.Div: ast.Mult}
_SWAP_CMP = {ast.Lt: ast.LtE, ast.LtE: ast.Lt, ast.Gt: ast.GtE, ast.GtE: ast.Gt}
_SYM = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/", ast.Lt: "<", ast.LtE: "<=",
        ast.Gt: ">", ast.GtE: ">="}


@dataclass(frozen=True)
class Mutant:
    operator: str
    index: int          # position in the enumeration (stable for a given source file)
    line: int
    description: str    # e.g. "line 23: `+` -> `-` in `s + y`"
    code: str

    @property
    def id(self) -> str:
        """Stable across runs while the example kernel is unchanged: the triage file uses it."""
        return f"{self.operator}:{hashlib.sha256(self.code.encode()).hexdigest()[:10]}"


@dataclass
class MutantResult:
    mutant: Mutant
    killed: bool
    failure_type: str | None
    seeds: list[int] = field(default_factory=list)


@dataclass
class MutationReport:
    operator: str
    seed: int
    results: list[MutantResult]

    @property
    def total(self) -> int:
        return len(self.results)

    @property
    def killed(self) -> int:
        return sum(r.killed for r in self.results)

    @property
    def score(self) -> float:
        return self.killed / self.total if self.total else 1.0

    @property
    def survivors(self) -> list[MutantResult]:
        return [r for r in self.results if not r.killed]


# --- generating mutants ---------------------------------------------------------------

def _skip_nodes(tree: ast.AST) -> set[int]:
    """ids of nodes we never mutate: decorators (njit options) and imports."""
    skip: set[int] = set()
    for node in ast.walk(tree):
        roots: list[ast.AST] = []
        if isinstance(node, ast.FunctionDef):
            roots = list(node.decorator_list)
        elif isinstance(node, ast.Import | ast.ImportFrom):
            roots = [node]
        for r in roots:
            skip.update(id(n) for n in ast.walk(r))
    return skip


def _is_range(node: ast.AST) -> bool:
    return isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("range", "prange")


def _sites(tree: ast.AST) -> Iterator[tuple[int, str, str]]:
    """(node index in ast.walk order, mutation kind, argument) for every mutation site."""
    skip = _skip_nodes(tree)
    for i, node in enumerate(ast.walk(tree)):
        if id(node) in skip:
            continue
        if isinstance(node, ast.BinOp) and type(node.op) in _SWAP_BIN:
            yield i, "swap_binop", ""
            if isinstance(node.op, ast.Add):
                yield i, "drop_term", "right"
                yield i, "drop_term", "left"
        elif isinstance(node, ast.AugAssign) and isinstance(node.op, ast.Add | ast.Sub):
            yield i, "aug_to_assign", ""
            yield i, "swap_aug", ""
        elif isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in _SWAP_CMP:
            yield i, "swap_cmp", ""
        elif _is_range(node):
            for a in range(len(node.args)):
                yield i, "range_arg", f"{a}:+1"
                yield i, "range_arg", f"{a}:-1"
        elif (isinstance(node, ast.Constant) and isinstance(node.value, int | float)
              and not isinstance(node.value, bool)):
            yield i, "constant", ""


def _parents(tree: ast.AST) -> dict[int, tuple[ast.AST, str, int | None]]:
    out = {}
    for parent in ast.walk(tree):
        for name, value in ast.iter_fields(parent):
            if isinstance(value, ast.AST):
                out[id(value)] = (parent, name, None)
            elif isinstance(value, list):
                for k, v in enumerate(value):
                    if isinstance(v, ast.AST):
                        out[id(v)] = (parent, name, k)
    return out


def _replace(tree: ast.AST, node: ast.AST, new: ast.AST) -> None:
    parent, name, k = _parents(tree)[id(node)]
    if k is None:
        setattr(parent, name, new)
    else:
        getattr(parent, name)[k] = new


def _new_constant(v: int | float) -> int | float:
    if isinstance(v, int):
        return v + 1
    return 1.0 if v == 0 else v * 2


def _apply(tree: ast.AST, index: int, kind: str, arg: str) -> str:
    """Mutate the node at `index` (ast.walk order) in place; return what changed."""
    node = list(ast.walk(tree))[index]
    if kind == "swap_binop":
        old = type(node.op)
        node.op = _SWAP_BIN[old]()
        what = f"`{_SYM[old]}` -> `{_SYM[type(node.op)]}`"
    elif kind == "drop_term":
        keep = node.left if arg == "right" else node.right
        _replace(tree, node, keep)
        what = f"drop the {arg} term"
    elif kind == "aug_to_assign":
        _replace(tree, node, ast.Assign(targets=[node.target], value=node.value, lineno=node.lineno))
        what = f"`{_SYM[type(node.op)]}=` -> `=`"
    elif kind == "swap_aug":
        old = type(node.op)
        node.op = _SWAP_BIN[old]()
        what = f"`{_SYM[old]}=` -> `{_SYM[type(node.op)]}=`"
    elif kind == "swap_cmp":
        old = type(node.ops[0])
        node.ops = [_SWAP_CMP[old]()]
        what = f"`{_SYM[old]}` -> `{_SYM[type(node.ops[0])]}`"
    elif kind == "range_arg":
        a, delta = arg.split(":")
        op = ast.Add() if delta == "+1" else ast.Sub()
        node.args[int(a)] = ast.BinOp(left=node.args[int(a)], op=op, right=ast.Constant(1))
        what = f"range bound {int(a) + 1} {delta}"
    elif kind == "constant":
        old = node.value
        node.value = _new_constant(old)
        what = f"constant {old!r} -> {node.value!r}"
    else:
        raise ValueError(kind)
    return what


def generate_mutants(operator: str, source: str | None = None) -> list[Mutant]:
    source = source if source is not None else (EXAMPLES_DIR / f"{operator}.py").read_text()
    tree = ast.parse(source)
    lines = source.splitlines()
    seen: set[str] = {ast.unparse(tree)}
    mutants = []
    for index, kind, arg in _sites(tree):
        t = copy.deepcopy(tree)
        line = getattr(list(ast.walk(t))[index], "lineno", 0)
        where = lines[line - 1].strip() if 0 < line <= len(lines) else ""
        description = f"line {line}: {_apply(t, index, kind, arg)} in `{where[:70]}`"
        code = ast.unparse(ast.fix_missing_locations(t))
        if code in seen:  # two mutations that produce the same program are one mutant
            continue
        seen.add(code)
        mutants.append(Mutant(operator, len(mutants), line, description, code))
    return mutants


# --- running them ---------------------------------------------------------------------

def _check(code: str, operator: str, seed: int, timeout_s: int) -> str | None:
    """None if the code passes the gate (survives), else the failure type."""
    spec = get_operator(operator).spec
    ev = evaluate_code(code, spec, generate_cases(spec, seed), timeout_s=timeout_s, seed=seed)
    return None if ev.passed else (ev.failure_type or "rejected")


def run_mutants(operator: str, mutants: list[Mutant] | None = None, seed: int | None = None,
                workers: int = 4, timeout_s: int = 30) -> MutationReport:
    """Run every mutant through the safety scan, sandbox, accuracy gate and metamorphic
    relations. Mutants that change performance only are not the gate's job (no benchmark)."""
    mutants = generate_mutants(operator) if mutants is None else mutants
    seed = new_seed() if seed is None else seed

    def one(m: Mutant) -> MutantResult:
        seeds = [seed]
        failure = _check(m.code, operator, seed, timeout_s)
        for _ in range(EXTRA_SEEDS if failure is None else 0):  # survivors: two more fresh draws
            s = new_seed()
            seeds.append(s)
            failure = _check(m.code, operator, s, timeout_s)
            if failure:
                break
        return MutantResult(m, failure is not None, failure, seeds)

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:  # each check is its own subprocess
        results = list(pool.map(one, mutants))
    return MutationReport(operator, seed, results)


# --- triage of survivors ----------------------------------------------------------------

def load_triage(path: Path = TRIAGE_FILE) -> dict[str, dict]:
    """mutant id -> {verdict: equivalent | within_tolerance | weakness, reason, description}."""
    if not path.exists():
        return {}
    data = yaml.safe_load(path.read_text()) or {}
    for mid, entry in data.items():
        if entry.get("verdict") not in VERDICTS:
            raise ValueError(f"{path.name}: {mid}: verdict must be one of {', '.join(VERDICTS)}")
        if not str(entry.get("reason", "")).strip():
            raise ValueError(f"{path.name}: {mid}: every verdict needs a reason")
    return data
