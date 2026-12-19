"""Tests for the spec loader, hidden-input generator and accuracy gate (Milestone 1).

Key property: the gate must accept a correct kernel and reject known-wrong ones —
an unstable softmax (no max subtraction) and a kernel that hides NaNs.
"""

import numpy as np
import pytest

from agneskernel.gate import CaseResult, GateReport, check_case, evaluate
from agneskernel.inputs import generate_cases
from agneskernel.operators.softmax import CASE_KINDS
from agneskernel.spec import Tolerance, load_spec

SEED = 12345


@pytest.fixture(scope="module")
def spec():
    return load_spec("softmax")


@pytest.fixture(scope="module")
def cases(spec):
    return generate_cases(spec, SEED)


def run_gate(kernel, spec, cases) -> GateReport:
    ref_fn = spec.reference_fn()
    results = []
    for c in cases:
        ref = ref_fn(c.x)
        with np.errstate(all="ignore"):
            out = kernel(c.x.copy(order="K"))
        results.append(check_case(c.name, out, ref, spec.tolerance_for(c.dtype)))
    return evaluate(results)


# --- candidate kernels used as test doubles ------------------------------------------

def softmax_wide_accum(x):
    """Correct, but computed differently: per-row loop, float64 internally, cast back."""
    out = np.empty_like(x)
    for i in range(x.shape[0]):
        row = x[i].astype(np.float64)
        e = np.exp(row - row.max())
        out[i] = (e / e.sum()).astype(x.dtype)
    return out


def softmax_logsumexp(x):
    """Subtle bug: exp(x - (m + log(sum))) loses precision in float32 when m ~ 1e4,
    because float32 spacing near 1e4 is ~1e-3. Looks fine on normal inputs."""
    m = np.max(x, axis=-1, keepdims=True)
    lse = m + np.log(np.sum(np.exp(x - m), axis=-1, keepdims=True))
    return np.exp(x - lse)


def softmax_unstable(x):
    """Textbook bug: no max subtraction, so exp(1e4) overflows to inf."""
    e = np.exp(x)
    return e / np.sum(e, axis=-1, keepdims=True)


def softmax_hides_nan(x):
    """Bug: silently turns NaN results into 0, so NaN positions no longer match."""
    return np.nan_to_num(softmax_wide_accum(x), nan=0.0)


def softmax_float64_always(x):
    return softmax_wide_accum(x.astype(np.float64))


# --- spec + inputs --------------------------------------------------------------------

def test_spec_loads(spec):
    assert spec.name == "softmax"
    assert spec.tolerance_for("float32").rtol == 1e-5
    assert spec.largest_shape == [512, 4096]
    assert "def reference" in spec.reference_source()


def test_inputs_cover_every_kind_dtype_shape(spec, cases):
    assert len(cases) == len(spec.dtypes) * len(spec.shapes) * len(CASE_KINDS)
    assert len({c.name for c in cases}) == len(cases)
    for c in cases:
        assert c.x.dtype == np.dtype(c.dtype) and c.x.shape == c.shape


def test_inputs_reproducible_from_seed(spec):
    a, b = generate_cases(spec, 7), generate_cases(spec, 7)
    c = generate_cases(spec, 8)
    assert all(np.array_equal(x.x, y.x, equal_nan=True) for x, y in zip(a, b, strict=True))
    assert not all(np.array_equal(x.x, y.x, equal_nan=True) for x, y in zip(a, c, strict=True))


def test_special_cases_are_special(cases):
    by_kind = lambda k: [c for c in cases if c.kind == k]
    assert all(not c.x.flags.c_contiguous for c in by_kind("non_contiguous") if min(c.shape) > 1)
    assert all(np.isnan(c.x).any() for c in by_kind("with_nan"))
    assert all(np.isinf(c.x).any() for c in by_kind("with_inf"))
    assert all(c.x.min() > 9_000 for c in by_kind("large_pos"))


# --- gate on whole kernels ------------------------------------------------------------

def test_reference_passes_itself(spec, cases):
    assert run_gate(spec.reference_fn(), spec, cases).passed


def test_correct_alternative_kernel_passes(spec, cases):
    report = run_gate(softmax_wide_accum, spec, cases)
    assert report.passed, [(c.name, c.reason) for c in report.failed]


def test_precision_losing_kernel_fails_only_on_large_float32(spec, cases):
    report = run_gate(softmax_logsumexp, spec, cases)
    assert not report.passed
    for c in report.failed:
        dtype, _, kind = c.name.split("/")
        assert dtype == "float32" and kind in {"large_pos", "large_neg"}, c.name


def test_unstable_softmax_fails_on_large_pos(spec, cases):
    report = run_gate(softmax_unstable, spec, cases)
    assert not report.passed
    failed_kinds = {c.name.split("/")[-1] for c in report.failed}
    assert "large_pos" in failed_kinds
    assert "normal" not in failed_kinds  # it is "right" on easy inputs — that's the trap
    assert any("NaN" in c.reason for c in report.failed if c.name.endswith("large_pos"))


def test_nan_hiding_kernel_fails_on_nan_case(spec, cases):
    report = run_gate(softmax_hides_nan, spec, cases)
    assert not report.passed
    assert {c.name.split("/")[-1] for c in report.failed} <= {"with_nan", "with_inf"}
    assert any(c.name.endswith("with_nan") and "NaN positions differ" in c.reason for c in report.failed)


def test_wrong_dtype_fails(spec, cases):
    report = run_gate(softmax_float64_always, spec, cases)
    assert not report.passed
    assert all(c.dtype == "float32" for c in cases if c.name in {f.name for f in report.failed})
    assert all("dtype" in c.reason for c in report.failed)


# --- gate unit tests on small arrays --------------------------------------------------

TOL = Tolerance(rtol=1e-5, atol=1e-6)


def test_shape_mismatch():
    r = check_case("t", np.zeros((2, 3), np.float32), np.zeros((3, 2), np.float32), TOL)
    assert not r.passed and "shape" in r.reason


def test_within_tolerance_passes_and_reports_metrics():
    ref = np.array([[0.25, 0.75]], np.float32)
    out = ref + np.float32(1e-7)
    r = check_case("t", out, ref, TOL)
    assert r.passed and 0 < r.max_abs < 1e-6 and r.rel_l2 is not None


def test_outside_tolerance_fails_with_worst_element():
    ref = np.array([[0.25, 0.75]], np.float64)
    out = np.array([[0.25, 0.76]], np.float64)
    r = check_case("t", out, ref, TOL)
    assert not r.passed and "tolerance" in r.reason
    assert r.worst_index == [0, 1] and r.worst_ref == 0.75
    assert r.max_abs == pytest.approx(0.01)


def test_inf_sign_mismatch_fails():
    ref = np.array([np.inf, 1.0])
    out = np.array([-np.inf, 1.0])
    r = check_case("t", out, ref, TOL)
    assert not r.passed and "Inf" in r.reason


def test_evaluate_picks_failed_case_as_worst():
    ok = CaseResult(name="a", passed=True, max_abs=1e-7)
    bad = CaseResult(name="b", passed=False, reason="x", max_abs=1e-9)
    report = evaluate([ok, bad])
    assert not report.passed and report.worst_case.name == "b"
    assert evaluate([]).passed is False  # an empty suite never counts as verified


def test_worst_case_prefers_more_wrong_elements_over_bigger_finite_error():
    # A case where every element is NaN has no finite error at all, but is clearly worse.
    all_nan = CaseResult(name="all_nan", passed=False, reason="NaN", bad_fraction=1.0, max_abs=0.0)
    one_off = CaseResult(name="one_off", passed=False, reason="tol", bad_fraction=0.01, max_abs=0.5)
    assert evaluate([one_off, all_nan]).worst_case.name == "all_nan"
