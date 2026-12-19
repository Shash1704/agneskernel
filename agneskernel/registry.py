"""Operator registry: finds every operator automatically.

An operator is a pair of files with the same name:
    agneskernel/specs/<name>.yaml        what it is (signature, dtypes, shapes, tolerances)
    agneskernel/operators/<name>.py      how to compute and test it (the module contract)

Dropping those two files in is all it takes: `cli run <name>` and the server find it
here, with no list to edit. That is what lets teammates add operators without touching
core files. A broken pair is reported with a plain-English reason instead of crashing.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

from agneskernel.config import PACKAGE_DIR, SPECS_DIR
from agneskernel.spec import OperatorSpec, load_spec
from agneskernel.types import REQUIRED_EXPORTS, Relation

OPERATORS_DIR = PACKAGE_DIR / "operators"


@dataclass(frozen=True)
class Operator:
    spec: OperatorSpec
    module: ModuleType

    @property
    def relations(self) -> list[Relation]:
        return list(getattr(self.module, "RELATIONS", []))


def contract_problems(spec: OperatorSpec, module: ModuleType) -> list[str]:
    """Everything wrong with an operator module, as sentences. Empty list = OK."""
    problems = [f"operators/{spec.name}.py must define `{n}`" for n in REQUIRED_EXPORTS
                if not hasattr(module, n)]
    for n in REQUIRED_EXPORTS[1:]:
        if hasattr(module, n) and not callable(getattr(module, n)):
            problems.append(f"`{n}` in operators/{spec.name}.py must be a function")
    sig = getattr(module, "SIGNATURE", None)
    if sig is not None and sig != spec.signature:
        problems.append(f"SIGNATURE in operators/{spec.name}.py ({sig!r}) differs from "
                        f"the signature in specs/{spec.name}.yaml ({spec.signature!r})")
    if spec.reference.split(":")[0] != module.__name__:
        problems.append(f"specs/{spec.name}.yaml `reference` must point into {module.__name__}, "
                        f"e.g. '{module.__name__}:reference'")
    for r in getattr(module, "RELATIONS", []):
        if not isinstance(r, Relation):
            problems.append(f"RELATIONS in operators/{spec.name}.py must contain Relation objects")
    return problems


def get_operator(name: str, specs_dir: Path = SPECS_DIR) -> Operator:
    """Load and check one operator. Raises ValueError with every problem listed."""
    spec = load_spec(name, specs_dir)
    module_name = f"agneskernel.operators.{name}"
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError as e:
        if e.name == module_name:
            raise ValueError(f"specs/{name}.yaml exists but operators/{name}.py does not") from None
        raise
    problems = contract_problems(spec, module)
    if problems:
        raise ValueError(f"Operator '{name}' is not usable:\n- " + "\n- ".join(problems))
    return Operator(spec, module)


def discover(specs_dir: Path = SPECS_DIR, operators_dir: Path = OPERATORS_DIR) -> tuple[list[str], dict[str, str]]:
    """(usable operator names, {name: problem}) for every spec or module found on disk."""
    spec_names = {p.stem for p in specs_dir.glob("*.yaml")}
    module_names = {p.stem for p in operators_dir.glob("*.py") if not p.stem.startswith("_")}
    ok: list[str] = []
    problems: dict[str, str] = {}
    for name in sorted(spec_names | module_names):
        if name not in spec_names:
            problems[name] = f"operators/{name}.py has no matching specs/{name}.yaml"
            continue
        try:
            get_operator(name, specs_dir)
            ok.append(name)
        except Exception as e:  # report, never crash the listing
            problems[name] = str(e)
    return ok, problems
