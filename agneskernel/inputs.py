"""Hidden test-input generator.

Each run draws a FRESH seed (logged by the caller) so a model cannot memorise inputs,
yet any run can be reproduced exactly from its seed. For every dtype x shape we build
named edge cases aimed at classic kernel bugs (overflow, NaN/Inf handling, strides).

Milestone 1 covers dense 2D-input operators (softmax). CSR / stencil cases come later.
"""

from __future__ import annotations

import secrets
from dataclasses import dataclass

import numpy as np

from agneskernel.spec import OperatorSpec

CASE_KINDS = (
    "normal",
    "large_pos",       # ~1e4: exp() overflows unless the row max is subtracted
    "large_neg",       # ~-1e4: exp() underflows to 0 -> 0/0 if unstable
    "all_equal_rows",  # every element in a row equal -> uniform output
    "tiny",            # ~1e-30
    "mixed_sign",
    "non_contiguous",  # a transposed view: catches kernels that assume C-contiguity
    "with_inf",
    "with_nan",
)


@dataclass(frozen=True)
class Case:
    name: str          # unique, e.g. "float32/64x1023/large_pos"
    kind: str          # one of CASE_KINDS
    dtype: str
    shape: tuple[int, ...]
    x: np.ndarray


def new_seed() -> int:
    """Fresh, unpredictable 32-bit seed for one run (log it so the run is reproducible)."""
    return secrets.randbits(32)


def _make(kind: str, shape: tuple[int, int], dtype: np.dtype, rng: np.random.Generator) -> np.ndarray:
    rows, cols = shape
    if kind == "normal":
        x = rng.standard_normal(shape)
    elif kind == "large_pos":
        x = 1e4 + 10.0 * rng.standard_normal(shape)
    elif kind == "large_neg":
        x = -1e4 + 10.0 * rng.standard_normal(shape)
    elif kind == "all_equal_rows":
        x = np.repeat(rng.standard_normal((rows, 1)) * 5.0, cols, axis=1)
    elif kind == "tiny":
        x = 1e-30 * rng.standard_normal(shape)
    elif kind == "mixed_sign":
        x = rng.choice([-1.0, 1.0], size=shape) * rng.uniform(0.0, 50.0, size=shape)
    elif kind == "non_contiguous":
        # Build (cols, rows) contiguous, then transpose -> (rows, cols) with Fortran strides.
        return rng.standard_normal((cols, rows)).astype(dtype).T
    elif kind == "with_inf":
        x = rng.standard_normal(shape)
        x[rng.integers(rows), rng.integers(cols)] = -np.inf
        x[rng.integers(rows), rng.integers(cols)] = np.inf  # may land on the same row; fine
    elif kind == "with_nan":
        x = rng.standard_normal(shape)
        x[rng.integers(rows), rng.integers(cols)] = np.nan
    else:
        raise ValueError(f"unknown case kind: {kind}")
    return np.ascontiguousarray(x, dtype=dtype)


def generate_cases(spec: OperatorSpec, seed: int, dtypes: list[str] | None = None) -> list[Case]:
    """All hidden cases for one run. Same (spec, seed) always gives identical arrays."""
    rng = np.random.default_rng(seed)
    cases: list[Case] = []
    for dtype_name in dtypes or spec.dtypes:
        dtype = np.dtype(dtype_name)
        for shape_list in spec.shapes:
            shape = tuple(shape_list)
            if len(shape) != 2:
                raise NotImplementedError("Milestone 1 supports 2D dense inputs only")
            for kind in CASE_KINDS:
                x = _make(kind, shape, dtype, rng)  # type: ignore[arg-type]
                tag = "x".join(map(str, shape))
                cases.append(Case(f"{dtype_name}/{tag}/{kind}", kind, dtype_name, shape, x))
    return cases
