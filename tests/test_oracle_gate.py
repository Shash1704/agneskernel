"""M12: the oracle-based accuracy gate and metamorphic relations.

The point of these tests: the gate must reject kernels that `np.allclose` would wave
through (less accurate than NumPy, or breaking a property), and must still accept
correct kernels that merely add numbers in a different order.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import mpmath
import numpy as np
import pytest

from agneskernel import metamorphic
from agneskernel.gate import GateReport, check_case, coverage_lines, evaluate
from agneskernel.inputs import generate_cases
from agneskernel.metamorphic import RelationRun
from agneskernel.operators import softmax as sm
from agneskernel.operators import spmm_csr as sp
from agneskernel.oracle import Oracle, compute_oracle, error_scale, max_ulp_error, ulp_gaps
from agneskernel.pipeline import evaluate_code
from agneskernel.registry import get_operator
from agneskernel.spec import Tolerance

ROOT = Path(__file__).resolve().parents[1]
TOL32 = Tolerance(rtol=1e-5, atol=1e-6)


def _softmax_sequential_f32(x: np.ndarray) -> np.ndarray:
    """Stable softmax, but the row sum is accumulated one term at a time in float32
    (what a naive Numba loop does). NumPy sums pairwise, which is more accurate."""
    e = np.exp(x - x.max(axis=1, keepdims=True))
    s = np.cumsum(e, axis=1, dtype=np.float32)[:, -1:]  # cumsum is strictly sequential
    return (e / s).astype(np.float32)


def _gate_softmax(out: np.ndarray, x: np.ndarray) -> object:
    ref = sm.reference(x)
    return check_case("t", out, ref, TOL32, oracle=compute_oracle(sm, (x,), ref))


# --- ULP measurement ------------------------------------------------------------------

def test_ulp_error_counts_steps_of_the_number_line():
    exact = np.array([1.0, 2.0, 0.0])
    oracle = Oracle("float64", exact)
    one_ulp = np.array([np.nextafter(np.float32(1), np.float32(2)), 2.0, 0.0], dtype=np.float32)
    worst, at = max_ulp_error(one_ulp, oracle)
    assert worst == pytest.approx(1.0) and at == [0]
    # Zeros and subnormals do not explode: spacing is floored at the smallest normal's
    # spacing (one subnormal step, 1.4e-45), so 1e-44 vs 0 is 7 steps, not infinity.
    tiny = np.array([1.0, 2.0, np.float32(1e-44)], dtype=np.float32)
    assert max_ulp_error(tiny, oracle)[0] == pytest.approx(7.0)


def test_float64_oracle_falls_back_and_says_so():
    x = np.random.default_rng(0).standard_normal((64, 1023))
    ref = sm.reference(x)
    o = compute_oracle(sm, (x,), ref, wider=False)
    assert o.kind == "none" and "tolerance check only" in o.note  # too big for mpmath here
    small = x[:1, :7].copy()
    assert compute_oracle(sm, (small,), sm.reference(small), wider=False).kind == "mpmath"
    case = check_case("float64/64x1023/normal", ref.copy(), ref, Tolerance(rtol=1e-10, atol=1e-12), oracle=o)
    assert case.passed and case.check == "tolerance" and case.oracle_note
    assert any("tolerance check only" in line for line in coverage_lines(evaluate([case])))


@pytest.mark.parametrize("module", [sm, sp])
def test_mpmath_exact_agrees_with_a_float64_reference(module):
    """exact() is an independent implementation: on small float32 cases (inputs exactly
    representable in float64) it must agree with the float64 reference to float64 rounding.
    (Softmax on inputs near +/-1000 is ill-conditioned, so compare relative to the terms.)"""
    import mpmath

    spec = get_operator(module.__name__.rsplit(".", 1)[1]).spec
    for c in generate_cases(spec, 3, ["float32"]):
        args64 = tuple(a.astype(np.float64) if isinstance(a, np.ndarray) and a.dtype.kind == "f" else a
                       for a in c.args)
        ref = module.reference(*args64)
        if ref.size > 2000:
            continue
        with mpmath.workdps(40):
            ex = np.array([float(v) for v in module.exact(*args64).ravel()]).reshape(ref.shape)
        same = np.isnan(ex) == np.isnan(ref)
        assert same.all(), c.name
        fin = np.isfinite(ex) & np.isfinite(ref)
        scale = np.abs(ex)
        if hasattr(module, "error_scale"):
            scale = np.maximum(scale, module.error_scale(*args64))
        x = args64[0] if module is sm else 1.0
        bound = 1e-14 * np.maximum(scale, 1e-300) * np.max(np.abs(np.where(np.isfinite(x), x, 0)), initial=1.0)
        assert np.all(np.abs(ex[fin] - ref[fin]) <= bound[fin] + 1e-300), c.name


# --- the gate rule: no less accurate than NumPy ---------------------------------------

def test_sequential_float32_sum_fails_on_ulp_although_allclose_passes():
    """The bug the old gate missed (runs #5, #9 and #13 had it)."""
    x = np.random.default_rng(1).standard_normal((64, 4096)).astype(np.float32)
    case = _gate_softmax(_softmax_sequential_f32(x), x)
    assert case.allclose_ok is True       # within tolerance...
    assert not case.passed                # ...but measurably less accurate than NumPy
    assert case.max_ulp_cand > case.k * max(case.max_ulp_base, 1)
    assert "less accurate than the reference" in case.reason


def test_unstable_softmax_fails_on_ulp_error_not_just_nan():
    """No max subtraction: with inputs near 85, exp overflows in the sum, every output
    becomes 0. No NaN appears, so only the ULP check can catch it."""
    x = np.random.default_rng(2).uniform(80, 88, (4, 4096)).astype(np.float32)
    with np.errstate(over="ignore"):
        e = np.exp(x)
        out = (e / e.sum(axis=1, keepdims=True)).astype(np.float32)
    assert not np.isnan(out).any()
    case = _gate_softmax(out, x)
    assert not case.passed and case.check == "ulp"


def test_correct_kernel_passes_and_matches_numpy():
    x = np.random.default_rng(3).standard_normal((64, 1023)).astype(np.float32)
    good = (np.exp(x - x.max(axis=1, keepdims=True), dtype=np.float64))
    good = (good / good.sum(axis=1, keepdims=True)).astype(np.float32)  # float64 sum: more accurate
    case = _gate_softmax(good, x)
    assert case.passed and case.ulp_ratio <= 1.0


def test_error_scale_accepts_a_different_summation_order_on_cancelling_sums():
    """Large terms cancelling to a tiny result: reversed-order summation is just as correct,
    but differs by many ULPs *of the result*. Measured at the size of the terms it passes."""
    rng = np.random.default_rng(4)
    n_rows, n_cols, k = 50, 400, 4
    indptr = np.arange(0, n_rows * n_cols + 1, n_cols, dtype=np.int64)
    indices = np.tile(np.arange(n_cols, dtype=np.int64), n_rows)
    data = rng.standard_normal(n_rows * n_cols).astype(np.float32) * 1e3
    B = rng.standard_normal((n_cols, k)).astype(np.float32)
    args = (indptr, indices, data, n_rows, n_cols, B)
    A = data.reshape(n_rows, n_cols)
    out = np.zeros((n_rows, k), dtype=np.float32)
    for j in reversed(range(n_cols)):  # sequential, reversed order: a legitimate kernel
        out += A[:, j:j + 1] * B[j]
    ref = sp.reference(*args)
    oracle = compute_oracle(sp, args, ref)
    tol = Tolerance(rtol=1e-4, atol=5e-4)
    plain = check_case("t", out, ref, tol, oracle=oracle)
    scaled = check_case("t", out, ref, tol, oracle=oracle, scale=error_scale(sp, args))
    assert scaled.passed, scaled.reason
    assert (plain.max_ulp_cand or 0) > (scaled.max_ulp_cand or 0)


# --- metamorphic relations ------------------------------------------------------------

def _run_relation(module, name: str, f, args: tuple, e_ref: float = 1.0):
    rel = next(r for r in module.RELATIONS if r.name == name)
    extra = rel.inputs(args, np.random.default_rng(0))
    run = RelationRun(rel, 0, list(range(1, len(extra) + 1)))
    k_outs = [f(*args)] + [f(*a) for a in extra]
    r_outs = [module.reference(*args)] + [module.reference(*a) for a in extra]
    scale = None
    if hasattr(module, "error_scale"):
        scale = metamorphic.relation_scale(rel, args, [module.error_scale(*a) for a in [args, *extra]])
    return metamorphic.judge(run, k_outs, r_outs, args=args, k=2.0, e_ref=e_ref, tol=TOL32, scale=scale)


def _csr_args(dtype=np.float32):
    spec = get_operator("spmm_csr").spec
    return next(c for c in generate_cases(spec, 9, [np.dtype(dtype).name]) if c.name.endswith("/normal")).args


def test_correct_spmm_keeps_both_linearity_relations():
    args = _csr_args()
    assert _run_relation(sp, "scale_by_two", sp.reference, args) == (True, "")
    assert _run_relation(sp, "additivity", sp.reference, args)[0]


def test_affine_spmm_breaks_scale_by_two():
    """A kernel that adds a bias is not linear: A(2B) + c != 2(AB + c)."""
    def biased(*a):
        out = sp.reference(*a)
        return out + out.dtype.type(1e-3)

    held, why = _run_relation(sp, "scale_by_two", biased, _csr_args())
    assert not held and "bit for bit" in why


def test_leaky_softmax_breaks_shift_invariance():
    x = np.random.default_rng(5).standard_normal((16, 64)).astype(np.float32)

    def leaky(v):
        return (sm.reference(v) + np.float32(1e-4) * v).astype(np.float32)

    held, why = _run_relation(sm, "shift_invariance", leaky, (x,))
    assert not held and "ULP" in why
    assert _run_relation(sm, "shift_invariance", sm.reference, (x,))[0]


def test_row_dependent_softmax_breaks_row_permutation():
    x = np.random.default_rng(6).standard_normal((16, 64)).astype(np.float32)

    def row_bias(v):
        out = sm.reference(v)
        out[0] = out[0] * np.float32(1.5)  # treats the first row differently
        return out

    held, _ = _run_relation(sm, "row_permutation", row_bias, (x,))
    assert not held


def test_ulp_gaps_ignore_non_finite_positions():
    a = np.array([1.0, np.nan, np.inf], dtype=np.float32)
    assert ulp_gaps(a, a.copy()).max() == 0


# --- end to end through the sandbox ---------------------------------------------------

@pytest.mark.parametrize("op", ["softmax", "spmm_csr"])
def test_external_example_kernels_pass_every_check(op):
    spec = get_operator(op).spec
    code = (ROOT / "kernels" / "external" / "example" / f"{op}.py").read_text()
    ev = evaluate_code(code, spec, generate_cases(spec, 21), seed=21)
    assert ev.passed, ev.error
    assert ev.gate.metamorphic and all(ev.gate.metamorphic.values())
    assert any(c.check == "ulp" for c in ev.gate.cases)


def test_broken_relation_fails_the_gate_and_is_named(tmp_path):
    spec = get_operator("spmm_csr").spec
    code = (ROOT / "kernels" / "external" / "example" / "spmm_csr.py").read_text()
    # Same kernel plus a bias far below the tolerance on ordinary values: only linearity sees it.
    code = code.replace("    return out", "    return out + out.dtype.type(1e-30)")
    assert "1e-30" in code
    ev = evaluate_code(code, spec, generate_cases(spec, 22), seed=22)
    assert not ev.passed and ev.failure_type == "accuracy"
    assert "scale_by_two" in ev.gate.broken_relations
    assert "scale_by_two" in ev.error


def test_runs_stored_before_m12_still_load():
    old = {"passed": True, "worst_case": None,
           "cases": [{"name": "float32/1x7/normal", "passed": True, "max_abs": 0.0, "rel_l2": 0.0}]}
    report = GateReport.model_validate(old)
    assert report.metamorphic == {} and report.cases[0].check == "tolerance"
    assert report.reason is None


def test_spec_rejects_k_below_one():
    from pydantic import ValidationError

    from agneskernel.spec import OperatorSpec

    data = get_operator("softmax").spec.model_dump()
    data["ulp_k"] = 0.5
    with pytest.raises(ValidationError):
        OperatorSpec.model_validate(data)


def test_threads_never_lower_each_others_precision():
    """mpmath keeps one precision for the whole process: whichever thread finished first used to put it back
    to 15 digits while another was still calculating. The sleeps force exactly that overlap."""
    import time
    from concurrent.futures import ThreadPoolExecutor

    digits = {}

    def module(name: str, wait_before: float, wait_inside: float):
        def exact(x):
            time.sleep(wait_inside)
            digits[name] = mpmath.mp.dps
            return np.array([mpmath.mpf(1) / 3], dtype=object)
        return wait_before, SimpleNamespace(exact=exact, reference=lambda x: x)

    def run(job):
        wait, mod = job
        time.sleep(wait)
        return compute_oracle(mod, (np.array([1.0]),), np.array([1.0 / 3]), wider=False).values[0]

    with ThreadPoolExecutor(2) as pool:
        a, b = pool.map(run, [module("first", 0, 0.1), module("second", 0.05, 0.2)])
    assert digits == {"first": 40, "second": 40}
    with mpmath.workdps(40):
        assert abs(3 * a - 1) < 1e-39 and abs(3 * b - 1) < 1e-39


def test_an_exact_answer_is_reused_only_for_the_same_inputs():
    calls = []

    def exact(x):
        calls.append(1)
        return np.array([mpmath.mpf(float(v)) for v in x], dtype=object)

    mod = SimpleNamespace(exact=exact, reference=lambda x: x)
    x = np.array([1.0, 2.0])
    first = compute_oracle(mod, (x,), x, wider=False)
    assert compute_oracle(mod, (x.copy(),), x, wider=False).values is first.values and len(calls) == 1
    x[1] = np.nextafter(2.0, 3.0)                       # one bit different, and the same array object
    assert float(compute_oracle(mod, (x,), x, wider=False).values[1]) == x[1] and len(calls) == 2
    assert not first.values.flags.writeable
