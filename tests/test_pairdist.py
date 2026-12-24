"""Pairwise distance, the backup operator for the live round: the reference agrees with an independent
formulation and with mpmath, the example kernel passes, and each trap is caught by its own case."""

from __future__ import annotations

import math
from pathlib import Path

import mpmath
import numpy as np
import pytest

from agneskernel.inputs import generate_cases
from agneskernel.oracle import compute_oracle, max_ulp_error
from agneskernel.pipeline import evaluate_code
from agneskernel.registry import discover, get_operator

ROOT = Path(__file__).resolve().parents[1]
BUGS = ROOT / "agneskernel" / "redteam" / "bugs"
EXAMPLE = (ROOT / "kernels" / "external" / "example" / "pairdist.py").read_text()


@pytest.fixture(scope="module")
def op():
    return get_operator("pairdist")


@pytest.fixture(scope="module")
def small(op):
    return op.spec.model_copy(update={"shapes": [[5, 7, 3], [12, 9, 16]]})


def test_it_is_discovered_with_no_problems():
    ok, problems = discover()
    assert "pairdist" in ok and "pairdist" not in problems


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_reference_matches_math_dist(op, small, dtype):
    """math.dist is an independent, scaled implementation (no overflow, no shortcut)."""
    for c in generate_cases(small, 1, [dtype]):
        A, B = c.args
        got = op.module.reference(A, B)
        assert got.shape == (len(A), len(B)) and got.dtype == A.dtype, c.name
        if c.kind in ("with_nan", "with_inf"):
            continue        # the next test
        want = np.array([[math.dist(a, b) for b in B.astype(np.float64)] for a in A.astype(np.float64)])
        assert np.allclose(got, want, rtol=1e-6 if dtype == "float32" else 1e-13, atol=0), c.name


def test_special_values(op):
    A = np.array([[0.0, 3.0], [np.nan, 0.0], [np.inf, 0.0]])
    B = np.array([[4.0, 0.0], [0.0, 3.0], [np.inf, 0.0]])
    want = [[5.0, 0.0, np.inf], [np.nan] * 3, [np.inf, np.inf, np.nan]]
    assert np.array_equal(op.module.reference(A, B), want, equal_nan=True)


def test_exact_agrees_with_the_reference(op, small):
    for c in generate_cases(small, 2, ["float64"]):
        ref = op.module.reference(*c.args)
        with mpmath.workdps(40):
            oracle = compute_oracle(op.module, c.args, ref, wider=False)
        assert oracle.kind == "mpmath"
        worst, _ = max_ulp_error(ref, oracle, None)
        assert worst is not None and worst < 4, (c.name, worst)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_reference_keeps_its_exact_relations(op, small, dtype):
    rng = np.random.default_rng(3)
    for c in generate_cases(small, 3, [dtype]):
        for rel in op.relations:
            outs = [op.module.reference(*a) for a in [c.args, *rel.inputs(c.args, rng)]]
            got, want = rel.check(c.args, outs)
            assert got.shape == want.shape, (rel.name, c.name)
            if rel.exact:
                assert np.array_equal(got, want, equal_nan=True), (rel.name, c.name)


def test_example_kernel_passes(small):
    ev = evaluate_code(EXAMPLE, small, generate_cases(small, 21), seed=21)
    assert ev.passed, ev.error
    assert len(ev.gate.metamorphic) == 3 and all(ev.gate.metamorphic.values())


@pytest.mark.parametrize("bug, dtype, caught_by, not_by", [
    ("dot_product_shortcut", "float64", "clustered", "normal"),
    ("float32_accumulation", "float32", "large", "normal"),
    ("float32_accumulation", "float32", "tiny", "clustered"),
])
def test_each_trap_is_caught_by_the_case_meant_for_it(small, bug, dtype, caught_by, not_by):
    code = (BUGS / f"pairdist_{bug}.py").read_text()
    ev = evaluate_code(code, small, generate_cases(small, 5, [dtype]), seed=5)
    failed = {c.name.split("/")[-1] for c in ev.gate.cases if not c.passed}
    assert not ev.passed and caught_by in failed and not_by not in failed, failed


def test_numba_float_does_not_widen(small):
    """float(x) stays float32 inside Numba: our own first example failed this way."""
    assert "np.float64(A[i, t])" in EXAMPLE
    ev = evaluate_code(EXAMPLE.replace("np.float64(", "float("), small, generate_cases(small, 5, ["float32"]), seed=5)
    assert not ev.passed and "large" in ev.error
