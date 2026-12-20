"""Metamorphic relations: properties a correct kernel must satisfy, no reference needed.

Example: softmax(x + 2) must equal softmax(x). If a kernel breaks that, it is wrong, even
if it happened to match the reference on every hidden case. Each operator module may
export RELATIONS (see types.Relation); teammates can add more.

The kernel runs in a sandboxed subprocess, so this works in two steps:
  1. plan():  for chosen hidden cases, build the extra inputs each relation needs. They are
              added to the SAME sandbox run as the hidden cases.
  2. judge(): with the kernel's outputs on the original and extra inputs, check the relation.

How strict:
  * exact relations (scale by 2, reordering rows) must hold bit for bit, provided the
    reference itself holds exactly on that case (otherwise they are judged like the rest);
  * the others follow from the gate's own accuracy rule. If the reference is within e ULP
    of the truth and the kernel within k*max(e, 1), then at every element
        kernel gap <= reference gap + 2 (1 + k) max(e, floor)   ULP
    (each of the two outputs being compared can be off by its error bound, on both sides).
    e is the reference's worst ULP error on that case, measured by the gate against the
    oracle. Without an oracle (large float64 cases on this Mac) the slack is the spec
    tolerance instead: kernel gap <= reference gap + 2 (atol + rtol |expected|).
  * ULPs use the operator's error_scale when it has one (see oracle.py), passed through the
    relation's own check (relation_scale), so cancelling sums are judged fairly.
NaN/Inf must sit in the same places in "got" and "expected".

To keep sandbox time and disk use small, relations run on every case of the smaller
shapes and on the first (ordinary) case of the largest shape, per dtype.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from agneskernel.oracle import ulp_gaps
from agneskernel.spec import Tolerance
from agneskernel.types import Case, Relation


@dataclass(frozen=True)
class RelationRun:
    """One relation applied to one hidden case."""

    relation: Relation
    case_index: int            # index of the hidden case in the sandbox run
    extra_index: list[int]     # indices of the extra inputs in the sandbox run


def _chosen(cases: list[Case]) -> list[int]:
    largest = max((int(np.prod(c.shape)) for c in cases), default=0)
    picked, seen_largest = [], set()
    for i, c in enumerate(cases):
        if int(np.prod(c.shape)) < largest:
            picked.append(i)
        elif c.dtype not in seen_largest:
            seen_largest.add(c.dtype)
            picked.append(i)
    return picked


def plan(relations: list[Relation], cases: list[Case], seed: int) -> tuple[list[Case], list[RelationRun]]:
    """(extra cases to append to the sandbox run, the relation runs that use them).
    Extra-case indices count from len(cases)."""
    rng = np.random.default_rng(seed)
    extra: list[Case] = []
    runs: list[RelationRun] = []
    for i in _chosen(cases):
        case = cases[i]
        for rel in relations:
            idx = []
            for j, args in enumerate(rel.inputs(case.args, rng)):
                idx.append(len(cases) + len(extra))
                extra.append(replace(case, name=f"{case.name}~{rel.name}~{j}", args=tuple(args)))
            runs.append(RelationRun(rel, i, idx))
    return extra, runs


def relation_scale(relation: Relation, args: tuple, scales: list[np.ndarray]) -> np.ndarray:
    """Error scale for a relation's (got, expected): push each input's error_scale through the
    relation's own check, so it lands in the same shape and position as got and expected
    (a transpose stays a transpose), then add the two sides."""
    s_got, s_exp = relation.check(args, [np.abs(s) for s in scales])
    return np.abs(np.asarray(s_got, dtype=np.float64)) + np.abs(np.asarray(s_exp, dtype=np.float64))


def _positions_match(got: np.ndarray, expected: np.ndarray) -> bool:
    return (np.array_equal(np.isnan(got), np.isnan(expected))
            and np.array_equal(np.isposinf(got), np.isposinf(expected))
            and np.array_equal(np.isneginf(got), np.isneginf(expected)))


def judge(run: RelationRun, kernel_outs: list[np.ndarray], ref_outs: list[np.ndarray], *, args: tuple,
          k: float, e_ref: float | None, tol: Tolerance, scale: np.ndarray | None = None,
          floor: float = 1.0) -> tuple[bool, str]:
    """(held, explanation). outs[0] is the output on the original case, outs[i] on extra input i."""
    got, expected = (np.asarray(a) for a in run.relation.check(args, kernel_outs))
    rgot, rexp = (np.asarray(a) for a in run.relation.check(args, ref_outs))
    if got.shape != expected.shape:
        return False, f"shapes differ: {got.shape} vs {expected.shape}"
    if not _positions_match(got, expected):
        return False, "NaN/Inf land in different places"
    if run.relation.exact and np.array_equal(rgot, rexp, equal_nan=True):
        if np.array_equal(got, expected, equal_nan=True):
            return True, ""
        return False, f"should match bit for bit, but differs by up to {float(np.max(ulp_gaps(got, expected))):.3g} ULP"
    if got.shape != rgot.shape:
        return False, f"shape {got.shape} differs from the reference's {rgot.shape}"
    if e_ref is not None:
        slack = 2.0 * (1.0 + k) * max(e_ref, floor)
        excess = ulp_gaps(got, expected, scale) - ulp_gaps(rgot, rexp, scale)
        worst = float(np.max(excess)) if excess.size else 0.0
        if worst <= slack:
            return True, ""
        return False, (f"off by up to {worst:.3g} ULP more than the reference "
                       f"(allowed {slack:.3g} = 2 x (1 + k) x max(reference error {e_ref:.3g}, {floor:g}))")
    with np.errstate(over="ignore", invalid="ignore"):
        finite = np.isfinite(got) & np.isfinite(expected) & np.isfinite(rgot) & np.isfinite(rexp)
        gap = np.abs(got.astype(np.float64) - expected) - np.abs(rgot.astype(np.float64) - rexp)
        allowed = 2.0 * (tol.atol + tol.rtol * np.abs(expected.astype(np.float64)))
        bad = finite & (gap > allowed)
    if not bad.any():
        return True, ""
    return False, (f"{int(bad.sum())} element(s) off by more than the reference plus twice the tolerance "
                   f"(rtol={tol.rtol:g}, atol={tol.atol:g}; no higher-precision oracle for this case)")
