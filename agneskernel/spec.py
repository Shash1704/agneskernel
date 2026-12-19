"""OperatorSpec: the typed description of one operator, loaded from specs/<name>.yaml.

Every other component receives an OperatorSpec, never a raw dict, so a typo in a YAML
file fails loudly here (pydantic validation) instead of deep inside the pipeline.
"""

from __future__ import annotations

import importlib
import inspect
from collections.abc import Callable
from pathlib import Path
from typing import Literal

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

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


def load_spec(name: str, specs_dir: Path = SPECS_DIR) -> OperatorSpec:
    path = specs_dir / f"{name}.yaml"
    if not path.exists():
        available = ", ".join(sorted(p.stem for p in specs_dir.glob("*.yaml"))) or "none"
        raise FileNotFoundError(f"Unknown operator '{name}'. Available operators: {available}.")
    with path.open() as f:
        return OperatorSpec.model_validate(yaml.safe_load(f))
