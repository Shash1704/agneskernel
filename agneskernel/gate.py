"""Accuracy gate: is a candidate's output verified within tolerance against the reference?

Pure functions, no I/O. A case passes only if shape and dtype match, NaN and +/-Inf
positions are identical, and np.allclose(out, ref, rtol, atol, equal_nan=True) holds.
We also compute max-abs and relative-L2 error on finite elements so the repair prompt
can tell the model *how* wrong it was without ever seeing the hidden arrays.

Wording rule: a pass means "verified within tolerance on the test suite", never "proven".
"""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel

from agneskernel.spec import Tolerance


class CaseResult(BaseModel):
    name: str
    passed: bool
    reason: str = ""                 # empty when passed
    bad_fraction: float = 0.0        # share of elements not within tolerance (NaN/Inf mismatch counts)
    max_abs: float | None = None     # over elements finite in both arrays
    rel_l2: float | None = None
    worst_index: list[int] | None = None
    worst_out: float | None = None
    worst_ref: float | None = None


class GateReport(BaseModel):
    passed: bool
    cases: list[CaseResult]
    worst_case: CaseResult | None    # first-priority failed case, else largest error

    @property
    def failed(self) -> list[CaseResult]:
        return [c for c in self.cases if not c.passed]


def _metrics(out: np.ndarray, ref: np.ndarray) -> dict:
    """Error metrics on positions where both arrays are finite (computed in float64)."""
    finite = np.isfinite(out) & np.isfinite(ref)
    if not finite.any():
        return {"max_abs": 0.0, "rel_l2": 0.0}
    o = np.where(finite, out.astype(np.float64), 0.0)   # zero out non-finite slots first,
    r = np.where(finite, ref.astype(np.float64), 0.0)   # so inf - inf never produces warnings
    diff = np.abs(o - r)
    idx = np.unravel_index(int(np.argmax(diff)), diff.shape)
    # tiny = smallest normal of the reference dtype, avoids divide-by-zero on all-zero refs
    # Scale before the norm: squaring values near 1e200 (float64 extreme cases) overflows.
    scale = max(float(np.max(np.abs(r))), float(np.max(diff)), float(np.finfo(ref.dtype).tiny))
    denom = max(float(np.linalg.norm(r / scale)) * scale, float(np.finfo(ref.dtype).tiny))
    return {
        "max_abs": float(diff[idx]),
        "rel_l2": float(np.linalg.norm(diff / scale) * scale / denom),
        "worst_index": [int(i) for i in idx],
        "worst_out": float(o[idx]),
        "worst_ref": float(r[idx]),
    }


def check_case(name: str, out: np.ndarray, ref: np.ndarray, tol: Tolerance) -> CaseResult:
    out = np.asarray(out)
    if out.shape != ref.shape:
        return CaseResult(name=name, passed=False, bad_fraction=1.0,
                          reason=f"shape {out.shape} != expected {ref.shape}")
    if out.dtype != ref.dtype:
        return CaseResult(name=name, passed=False, bad_fraction=1.0,
                          reason=f"dtype {out.dtype} != expected {ref.dtype}")

    m = _metrics(out, ref)
    # isclose treats NaN==NaN (equal_nan) and inf==inf of the same sign as close.
    bad = ~np.isclose(out, ref, rtol=tol.rtol, atol=tol.atol, equal_nan=True)
    m["bad_fraction"] = float(bad.mean()) if bad.size else 0.0
    if not np.array_equal(np.isnan(out), np.isnan(ref)):
        n = int(np.sum(np.isnan(out) != np.isnan(ref)))
        return CaseResult(name=name, passed=False, reason=f"NaN positions differ ({n} elements)", **m)
    for sign, label in ((1, "+Inf"), (-1, "-Inf")):
        if not np.array_equal(np.isinf(out) & (np.sign(out) == sign), np.isinf(ref) & (np.sign(ref) == sign)):
            return CaseResult(name=name, passed=False, reason=f"{label} positions differ", **m)

    if np.allclose(out, ref, rtol=tol.rtol, atol=tol.atol, equal_nan=True):
        return CaseResult(name=name, passed=True, **m)
    return CaseResult(
        name=name, passed=False,
        reason=f"outside tolerance (rtol={tol.rtol:g}, atol={tol.atol:g})", **m,
    )


def evaluate(results: list[CaseResult]) -> GateReport:
    """Combine per-case results into one verdict and pick the case to report to the model.

    Worst = the failed case with the largest share of wrong elements, then the largest
    finite error. Ranking by max_abs alone misleads: a row of NaNs has no finite error.
    """
    failed = [c for c in results if not c.passed]
    pool = failed or results
    worst = max(pool, key=lambda c: (c.bad_fraction, c.max_abs or 0.0), default=None)
    return GateReport(passed=not failed and bool(results), cases=results, worst_case=worst)
