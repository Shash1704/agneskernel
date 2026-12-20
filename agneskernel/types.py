"""Shared types every operator, gate and teammate add-on agrees on.

`Case` is one hidden test input. It holds a tuple of arguments (`args`) so operators
can take several inputs: softmax takes one array, sparse MatMul takes six values.

`Relation` is a metamorphic relation: a property the kernel's outputs must satisfy
without needing a reference (e.g. softmax(x + c) == softmax(x)). Relations are split
into "make extra inputs" and "check the outputs" because the kernel runs in a sandboxed
subprocess: the gate runs the kernel on the extra inputs there, then checks here.

The operator-module contract (what every file in `operators/` exports) is described in
`OperatorModule` below; `registry.py` checks it when an operator is loaded.

`ResultRow` is one line of the results board (M11): one operator x dtype x source. The
gate and benchmark results themselves live in `gate.GateReport` and `bench.BenchResult`
(the section 5 GateResult and BenchResult, with the fields M12 and M13 added).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
from pydantic import BaseModel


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


class ResultRow(BaseModel):
    """One line of the results board: the newest finished result for operator x dtype x source.

    The first block is the CLAUDE.md section 5 contract. `speedup` is set only when the kernel
    passed the gate AND the sanity check AND its 95% CI is above 1x, in the same run (working
    rule 5); otherwise it is None and `note` says why. The fields after it are extras the
    board shows (CI, ULP errors, roofline position)."""

    operator: str
    dtype: str
    source: str                    # "agnes", or an external source (kernels/external/<source>/)
    status: str
    first_try_pass: bool           # the writer's first kernel was accepted with no repair
    repair_rounds: int
    speedup: float | None
    max_abs: float | None
    rel_l2: float | None
    energy_saving_pct: float | None
    tokens: int
    cost_usd: float
    run_id: int                    # 0 for external kernels (they are not runs)
    machine: str

    speedup_ci95: tuple[float, float] | None = None
    max_ulp_cand: float | None = None
    max_ulp_base: float | None = None
    pct_of_roofline: float | None = None    # kernel's GFLOP/s vs the DRAM roof at its intensity
    roof: dict | None = None                # {"baseline": {intensity, gflops}, "kernel": {...}} for the plot
    note: str = ""                          # why there is no speedup, or other caveats
    created_at: str = ""
