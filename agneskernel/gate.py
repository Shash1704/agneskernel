"""Accuracy gate: is a candidate as accurate as the reference, measured, on every case?

Pure functions, no I/O. For each hidden case:
  1. same shape and dtype as the reference, and NaN / +Inf / -Inf in exactly the same places;
  2. if an oracle exists (oracle.py), the kernel's worst ULP error must be at most
     k x max(NumPy's own worst ULP error, floor), with k and floor from the spec (default 2
     and 1): "as accurate as NumPy, measured". For sums that cancel, ULPs are taken at the
     size of the terms (the operator's error_scale);
  3. if there is no oracle (float64 on a machine without a wider long double, outputs too
     big for mpmath), the case falls back to np.allclose with the spec tolerance, and the
     case says so (check == "tolerance"). Never silently skipped.
np.allclose is always computed and reported (`allclose_ok`) as a secondary metric.

Metamorphic relations (metamorphic.py) are judged separately and added to the report; a
broken relation fails the gate and is named.

We also compute max-abs and relative-L2 error on finite elements so the repair prompt can
tell the model *how* wrong it was without ever seeing the hidden arrays.

Wording rule: a pass means "verified within tolerance on the test suite", never "proven".
"""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel

from agneskernel.oracle import Oracle, max_ulp_error
from agneskernel.spec import Tolerance

DEFAULT_K = 2.0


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
    # M12. Defaults keep runs stored before M12 readable.
    check: str = "tolerance"         # "ulp" (vs an oracle) or "tolerance" (allclose only)
    oracle: str = "none"             # float64 | longdouble | mpmath | none
    oracle_note: str = ""            # why there is no oracle
    max_ulp_cand: float | None = None
    max_ulp_base: float | None = None   # NumPy's (the reference's) own worst ULP error
    ulp_ratio: float | None = None      # max_ulp_cand / max(max_ulp_base, 1)
    k: float | None = None
    floor: float | None = None       # the reference's error is counted as at least this many ULP
    allclose_ok: bool | None = None
    used: float | None = None        # share of the allowed error used: ulp_ratio/k, or tolerance share


class GateReport(BaseModel):
    passed: bool
    cases: list[CaseResult]
    worst_case: CaseResult | None    # first-priority failed case, else largest error
    metamorphic: dict[str, bool] = {}      # relation name -> held on every case it ran on
    metamorphic_notes: dict[str, str] = {}  # relation name -> description, or why it failed
    bounds_checked: int | None = None       # small inputs also run with index checking; None = before 25 Dec

    @property
    def failed(self) -> list[CaseResult]:
        return [c for c in self.cases if not c.passed]

    @property
    def broken_relations(self) -> list[str]:
        return [n for n, ok in self.metamorphic.items() if not ok]

    # CLAUDE.md section 5 calls this GateResult with per_case / reason fields:
    @property
    def per_case(self) -> dict[str, CaseResult]:
        return {c.name: c for c in self.cases}

    @property
    def reason(self) -> str | None:
        if self.passed:
            return None
        if self.broken_relations:
            return "metamorphic relation failed: " + ", ".join(self.broken_relations)
        return self.worst_case.reason if self.worst_case else "no cases evaluated"


GateResult = GateReport  # the name used in CLAUDE.md section 5


def _metrics(out: np.ndarray, ref: np.ndarray) -> dict:
    """Error metrics on positions where both arrays are finite (computed in float64)."""
    finite = np.isfinite(out) & np.isfinite(ref)
    if not finite.any():
        return {"max_abs": 0.0, "rel_l2": 0.0}
    o = np.where(finite, out.astype(np.float64), 0.0)   # zero out non-finite slots first,
    r = np.where(finite, ref.astype(np.float64), 0.0)   # so inf - inf never produces warnings
    with np.errstate(over="ignore"):  # two finite values far apart (e.g. +-1e300) can differ by inf
        diff = np.abs(o - r)
    idx = np.unravel_index(int(np.argmax(diff)), diff.shape)
    if not np.isfinite(diff[idx]):
        return {"max_abs": float("inf"), "rel_l2": float("inf"), "worst_index": [int(i) for i in idx],
                "worst_out": float(o[idx]), "worst_ref": float(r[idx])}
    # tiny = smallest normal of the reference dtype, avoids divide-by-zero on all-zero refs
    # Scale before the norm: squaring values near 1e200 (float64 extreme cases) overflows.
    scale = max(float(np.max(np.abs(r))), float(np.max(diff)), float(np.finfo(ref.dtype).tiny))
    # ||diff|| / ||ref||: the scale cancels, so divide the scaled norms directly. Multiplying
    # back by a scale near 1e308 first would overflow (float64 extreme-value cases).
    tiny = float(np.finfo(ref.dtype).tiny)
    n_ref, n_diff = float(np.linalg.norm(r / scale)), float(np.linalg.norm(diff / scale))
    with np.errstate(over="ignore"):
        rel_l2 = n_diff / n_ref if n_ref * scale >= tiny else n_diff * scale / tiny
    return {
        "max_abs": float(diff[idx]),
        "rel_l2": float(rel_l2),
        "worst_index": [int(i) for i in idx],
        "worst_out": float(o[idx]),
        "worst_ref": float(r[idx]),
    }


def check_case(name: str, out: np.ndarray, ref: np.ndarray, tol: Tolerance,
               oracle: Oracle | None = None, k: float = DEFAULT_K,
               scale: np.ndarray | None = None, floor: float = 1.0) -> CaseResult:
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

    allclose_ok = bool(np.allclose(out, ref, rtol=tol.rtol, atol=tol.atol, equal_nan=True))
    m["allclose_ok"] = allclose_ok
    m["used"] = _tolerance_used(out, ref, tol)
    if oracle is not None and oracle.kind != "none":
        return _ulp_verdict(name, out, ref, oracle, k, m, scale, floor)
    if oracle is not None:
        m["oracle_note"] = oracle.note
    if allclose_ok:
        return CaseResult(name=name, passed=True, **m)
    return CaseResult(
        name=name, passed=False,
        reason=f"outside tolerance (rtol={tol.rtol:g}, atol={tol.atol:g})", **m,
    )


def _tolerance_used(out: np.ndarray, ref: np.ndarray, tol: Tolerance) -> float:
    """Worst |out - ref| / (atol + rtol |ref|) over finite positions: 1.0 is the allclose line."""
    finite = np.isfinite(out) & np.isfinite(ref)
    if not finite.any():
        return 0.0
    o, r = out[finite].astype(np.float64), ref[finite].astype(np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        return float(np.max(np.abs(o - r) / (tol.atol + tol.rtol * np.abs(r))))


def _ulp_verdict(name: str, out: np.ndarray, ref: np.ndarray, oracle: Oracle, k: float, m: dict,
                 scale: np.ndarray | None, floor: float) -> CaseResult:
    cand, at = max_ulp_error(out, oracle, scale)
    base, _ = max_ulp_error(ref, oracle, scale)
    ratio = cand / max(base, floor)
    m.update(check="ulp", oracle=oracle.kind, max_ulp_cand=cand, max_ulp_base=base,
             ulp_ratio=ratio, k=k, floor=floor, used=ratio / k)
    if at is not None:  # report the element that is furthest from the oracle
        m.update(worst_index=at, worst_out=float(out[tuple(at)]), worst_ref=float(ref[tuple(at)]))
    if ratio <= k:
        return CaseResult(name=name, passed=True, **m)
    return CaseResult(name=name, passed=False, **m, reason=(
        f"less accurate than the reference: worst error {cand:.3g} ULP vs the reference's "
        f"{base:.3g} ULP (allowed: {k:g} x max(reference, {floor:g}) = {k * max(base, floor):.3g} ULP)"))


def evaluate(results: list[CaseResult], metamorphic: dict[str, bool] | None = None,
             notes: dict[str, str] | None = None) -> GateReport:
    """Combine per-case results (and relation verdicts) into one verdict, and pick the case
    to report to the model.

    Worst = among failed cases (else all), the largest share of the allowed error used,
    then the largest share of wrong elements. Ranking by max_abs alone misleads: a row of
    NaNs has no finite error, and 1e-14 on values near 1e200 is tiny.
    """
    failed = [c for c in results if not c.passed]
    pool = failed or results
    worst = max(pool, key=lambda c: (c.bad_fraction if not c.passed else 0.0,
                                     c.used if c.used is not None else 0.0, c.max_abs or 0.0), default=None)
    metamorphic = metamorphic or {}
    passed = not failed and bool(results) and all(metamorphic.values())
    return GateReport(passed=passed, cases=results, worst_case=worst,
                      metamorphic=metamorphic, metamorphic_notes=notes or {})


def coverage_lines(report: GateReport) -> list[str]:
    """Plain-English lines on HOW the cases were checked: which had a higher-precision
    oracle, which fell back to tolerance and why, and which properties held. Never hide a
    fallback (CLAUDE.md M12)."""
    ulp = [c for c in report.cases if c.check == "ulp"]
    tol = [c for c in report.cases if c.check != "ulp"]
    lines = []
    if ulp:
        k = ulp[0].k or DEFAULT_K
        floor = ulp[0].floor or 1.0
        worst = max(ulp, key=lambda c: c.ulp_ratio or 0.0)
        oracles = ", ".join(sorted({c.oracle for c in ulp}))
        lines.append(f"{len(ulp)} case(s) checked against a higher-precision answer ({oracles}): the kernel's worst "
                     f"error must be at most {k:g} x the reference's (counted as at least {floor:g} ULP). "
                     f"Worst: {worst.ulp_ratio:.2f} x on {worst.name} "
                     f"({worst.max_ulp_cand:.3g} vs {worst.max_ulp_base:.3g} ULP).")
    if tol:
        reasons = sorted({c.oracle_note for c in tol if c.oracle_note}) or ["no oracle"]
        groups = sorted({"/".join(c.name.split("/")[:2]) for c in tol})
        lines.append(f"{len(tol)} case(s) tolerance check only ({', '.join(groups)}): {'; '.join(reasons)}.")
    if report.metamorphic:
        props = ", ".join(f"{n} {'held' if ok else 'BROKEN'}" for n, ok in report.metamorphic.items())
        lines.append(f"Properties: {props}.")
    if report.bounds_checked is not None:
        lines.append("Every hidden input was run twice and gave the same answer both times. " + (
            f"It also ran on {report.bounds_checked} small inputs with index checking and never left its arrays."
            if report.bounds_checked else
            "Its indices could NOT be checked: this kernel does not run without Numba's compiler."))
    return lines
