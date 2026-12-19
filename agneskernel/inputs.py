"""Hidden test-input generator, for any registered operator.

Each run draws a FRESH seed (logged by the caller) so a model cannot memorise inputs,
yet any run can be reproduced exactly from its seed. For every dtype x shape in the spec
we ask the operator module for its named edge cases (`make_cases`), then label each one
"dtype/shape/kind", e.g. "float32/64x1023/large_pos".
"""

from __future__ import annotations

import secrets
from dataclasses import replace

import numpy as np

from agneskernel.registry import get_operator
from agneskernel.spec import OperatorSpec
from agneskernel.types import Case

__all__ = ["Case", "new_seed", "generate_cases", "benchmark_args"]


def new_seed() -> int:
    """Fresh, unpredictable 32-bit seed for one run (log it so the run is reproducible)."""
    return secrets.randbits(32)


def _label(case: Case, dtype_name: str, shape: tuple[int, ...]) -> Case:
    tag = "x".join(map(str, shape))
    return replace(case, name=f"{dtype_name}/{tag}/{case.name}", kind=case.name,
                   dtype=dtype_name, shape=shape)


def generate_cases(spec: OperatorSpec, seed: int, dtypes: list[str] | None = None) -> list[Case]:
    """All hidden cases for one run. Same (spec, seed) always gives identical arrays."""
    module = get_operator(spec.name).module
    rng = np.random.default_rng(seed)
    cases: list[Case] = []
    for dtype_name in dtypes or spec.dtypes:
        for shape_list in spec.shapes:
            shape = tuple(shape_list)
            made = module.make_cases(np.dtype(dtype_name), shape, rng)
            names = [c.name for c in made]
            if len(set(names)) != len(names):
                raise ValueError(f"{spec.name}.make_cases returned duplicate case names: {names}")
            cases.extend(_label(c, dtype_name, shape) for c in made)
    return cases


def benchmark_args(spec: OperatorSpec, dtype_name: str, shape: list[int], rng: np.random.Generator) -> tuple:
    """Benchmark input: the operator's FIRST case (by contract an ordinary input)."""
    module = get_operator(spec.name).module
    return module.make_cases(np.dtype(dtype_name), tuple(shape), rng)[0].args
