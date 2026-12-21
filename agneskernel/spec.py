"""OperatorSpec: the typed description of one operator, loaded from specs/<name>.yaml.

Every other component receives an OperatorSpec, never a raw dict, so a typo in a YAML
file fails loudly here (pydantic validation) instead of deep inside the pipeline.

Pydantic's own messages are written for programmers ("extra_forbidden", "loc"). A spec is
often written by a teammate in a browser chat, so `load_spec` turns them into sentences
that name the file, the key and the fix (SpecError), e.g.
    specs/relu.yaml: unknown key `tolerance`; did you mean `tolerances`?
"""

from __future__ import annotations

import difflib
import importlib
import inspect
from collections.abc import Callable
from pathlib import Path
from typing import Literal

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from agneskernel.config import SPECS_DIR

DType = Literal["float32", "float64"]


class Tolerance(BaseModel):
    model_config = ConfigDict(frozen=True)
    rtol: float
    atol: float


class OperatorSpec(BaseModel):
    # extra="forbid": a misspelt key in a YAML file is an error, not silently ignored.
    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    reference: str  # "package.module:function"
    signature: str
    description: str
    dtypes: list[DType]
    shapes: list[list[int]]
    tolerances: dict[DType, Tolerance]
    allowed_backends: list[Literal["numba"]]
    shape_names: list[str] = ["rows", "cols"]   # what each number in a shape means
    notes: str = ""                              # operator-specific guidance for the model prompt
    baseline: str = "NumPy"                      # what the reference is, as shown to people
    # Accuracy rule (M12): worst ULP error <= ulp_k x max(the reference's own worst ULP error, 1).
    ulp_k: float = Field(default=2.0, ge=1.0)
    # ...where the reference's error is counted as at least ulp_floor ULP. 1 per CLAUDE.md; an
    # operator whose every output passes through several roundings (softmax: exp, sum,
    # divide) may set more, so that rounding luck on tiny inputs does not decide the verdict.
    ulp_floor: float = Field(default=1.0, gt=0.0)

    @field_validator("reference")
    @classmethod
    def _reference_format(cls, v: str) -> str:
        if ":" not in v:
            raise ValueError("reference must look like 'module.path:function_name'")
        return v

    @model_validator(mode="after")
    def _every_dtype_has_tolerance(self) -> OperatorSpec:
        missing = [d for d in self.dtypes if d not in self.tolerances]
        if missing:
            raise ValueError(f"no tolerance given for dtypes: {missing}")
        return self

    @model_validator(mode="after")
    def _shapes_match_names(self) -> OperatorSpec:
        bad = [s for s in self.shapes if len(s) != len(self.shape_names)]
        if bad:
            raise ValueError(f"every shape needs {len(self.shape_names)} numbers "
                             f"({', '.join(self.shape_names)}); these do not: {bad}")
        return self

    def tolerance_for(self, dtype: np.dtype | str) -> Tolerance:
        return self.tolerances[np.dtype(dtype).name]  # type: ignore[index]

    def reference_fn(self) -> Callable[..., np.ndarray]:
        module_name, fn_name = self.reference.split(":")
        return getattr(importlib.import_module(module_name), fn_name)

    def reference_source(self) -> str:
        """Source code of the reference — this is what the write prompt shows the model."""
        return inspect.getsource(self.reference_fn())

    @property
    def largest_shape(self) -> list[int]:
        return max(self.shapes, key=lambda s: int(np.prod(s)))


class SpecError(ValueError):
    """A spec file that cannot be used, explained in plain English (one problem per line)."""


# What each key is for, shown when it is missing.
_KEY_HINTS = {
    "name": "the operator name, the same as the file name",
    "reference": "where the reference lives, e.g. 'agneskernel.operators.<name>:reference'",
    "signature": "the kernel signature, e.g. \"def kernel(x: np.ndarray) -> np.ndarray\"",
    "description": "one sentence for the model",
    "dtypes": "e.g. [float32, float64]",
    "shapes": "e.g. [[1, 7], [16, 384], [512, 4096]]",
    "tolerances": "e.g. {float32: {rtol: 1.0e-5, atol: 1.0e-6}, float64: {rtol: 1.0e-10, atol: 1.0e-12}}",
    "allowed_backends": "[numba]",
}


def _where(loc: tuple) -> str:
    return ".".join(str(p) for p in loc)


def _sentence(err: dict) -> str:
    loc, kind, msg = tuple(err.get("loc", ())), err.get("type", ""), str(err.get("msg", ""))
    where = _where(loc)
    if kind == "extra_forbidden":
        known = list(OperatorSpec.model_fields) if len(loc) == 1 else []
        close = difflib.get_close_matches(str(loc[-1]), known, n=1)
        hint = f"; did you mean `{close[0]}`?" if close else (
            f"; the allowed keys are: {', '.join(known)}" if known else "")
        return f"unknown key `{where}`{hint}"
    if kind == "missing":
        hint = _KEY_HINTS.get(str(loc[-1])) if len(loc) == 1 else None
        return f"missing key `{where}`" + (f" ({hint})" if hint else "")
    if "input" in err and kind not in ("value_error", "assertion_error"):
        return f"`{where}` is {err['input']!r}: {msg[0].lower() + msg[1:]}" if where else msg
    msg = msg.removeprefix("Value error, ")
    return f"`{where}`: {msg}" if where else msg


def friendly_errors(e: ValidationError) -> list[str]:
    """Pydantic validation errors as plain sentences, one per problem."""
    return [_sentence(err) for err in e.errors()]


def parse_spec(data: object, label: str, expected_name: str | None = None) -> OperatorSpec:
    """Validate a spec already read from YAML. `label` names it in messages."""
    if not isinstance(data, dict):
        raise SpecError(f"{label}: must be a set of `key: value` lines, got {type(data).__name__}")
    try:
        spec = OperatorSpec.model_validate(data)
    except ValidationError as e:
        problems = friendly_errors(e)
        raise SpecError(f"{label} has {len(problems)} problem(s):\n- " + "\n- ".join(problems)) from None
    if expected_name is not None and spec.name != expected_name:
        raise SpecError(f"{label}: `name` is {spec.name!r} but the file is called {expected_name}.yaml; "
                        f"they must match")
    return spec


def load_spec(name: str, specs_dir: Path = SPECS_DIR) -> OperatorSpec:
    path = specs_dir / f"{name}.yaml"
    if not path.exists():
        available = ", ".join(sorted(p.stem for p in specs_dir.glob("*.yaml"))) or "none"
        raise FileNotFoundError(f"Unknown operator '{name}'. Available operators: {available}.")
    label = f"specs/{name}.yaml"
    try:
        with path.open() as f:
            data = yaml.safe_load(f)
    except yaml.YAMLError as e:
        mark = getattr(e, "problem_mark", None)
        at = f" (line {mark.line + 1}, column {mark.column + 1})" if mark else ""
        problem = getattr(e, "problem", None) or str(e)
        raise SpecError(f"{label} is not valid YAML{at}: {problem}") from None
    return parse_spec(data, label, expected_name=name)
