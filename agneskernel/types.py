"""Shared types every operator, gate and teammate add-on agrees on.

`Case` is one hidden test input. It holds a tuple of arguments (`args`) so operators
can take several inputs: softmax takes one array, sparse MatMul takes six values.

`Relation` is a metamorphic relation: a property the kernel's outputs must satisfy
without needing a reference (e.g. softmax(x + c) == softmax(x)). Relations are split
into "make extra inputs" and "check the outputs" because the kernel runs in a sandboxed
subprocess: the gate runs the kernel on the extra inputs there, then checks here.

The operator-module contract (what every file in `operators/` exports) is described in
`OperatorModule` below; `registry.py` checks it when an operator is loaded.

GateResult, BenchResult and ResultRow from CLAUDE.md section 5 are added in M12, M13 and
M11, when the fields they hold (ULP errors, confidence intervals, board rows) exist.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class Case:
    """One hidden test input.

    Operators build cases with just `name` and `args`. `inputs.generate_cases` then
    fills in `kind`, `dtype` and `shape` and prefixes the name, e.g.
    "float32/64x1023/large_pos".
    """

    name: str
    args: tuple
    kind: str = ""                         # the operator's own case name, e.g. "large_pos"
    dtype: str = ""
    shape: tuple[int, ...] = field(default=())

    @property
    def x(self) -> np.ndarray:
        """The first input array (convenient for one-input operators such as softmax)."""
        return self.args[0]


@dataclass(frozen=True)
class Relation:
    """A metamorphic relation over a kernel f.

    inputs(args, rng) -> list of extra argument tuples to run f on.
    check(args, outs) -> (got, expected), where outs[0] = f(*args) and outs[i] is f on the
        i-th extra input. The gate compares got with expected.
    exact: True if got must equal expected bit for bit (e.g. scaling by 2, a permutation);
        False if they must agree within the operator's accuracy bound.
    """

    name: str
    description: str
    inputs: Callable[[tuple, np.random.Generator], list[tuple]]
    check: Callable[[tuple, list[np.ndarray]], tuple[np.ndarray, np.ndarray]]
    exact: bool = False


class OperatorModule(Protocol):
    """What every `operators/<name>.py` must export (checked by registry.py)."""

    SIGNATURE: str

    def reference(self, *args) -> np.ndarray: ...
    def make_cases(self, dtype: np.dtype, shape: tuple, rng: np.random.Generator) -> list[Case]: ...
    def bytes_moved(self, *args) -> int: ...
    def flops(self, *args) -> int: ...
    # Optional: RELATIONS: list[Relation]


REQUIRED_EXPORTS = ("SIGNATURE", "reference", "make_cases", "bytes_moved", "flops")
