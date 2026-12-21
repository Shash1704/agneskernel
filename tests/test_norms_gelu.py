"""M9: LayerNorm, RMSNorm and GELU. Each reference is checked against an independent
formulation and its own mpmath exact(); the example kernels pass; the classic mistakes
(wrong eps, unbiased or one-pass variance, erf instead of tanh) fail on the case meant to
catch them."""

from __future__ import annotations

import math
from pathlib import Path

import mpmath
import numpy as np
import pytest

from agneskernel.inputs import generate_cases
from agneskernel.oracle import compute_oracle, error_scale, max_ulp_error
from agneskernel.pipeline import evaluate_code
from agneskernel.prompts import write_messages
from agneskernel.registry import discover, get_operator

ROOT = Path(__file__).resolve().parents[1]
NEW = ("layernorm", "rmsnorm", "gelu")
BUGS = ROOT / "agneskernel" / "redteam" / "bugs"
SMALL = [[1, 7], [9, 50]]


def small(name: str):
    return get_operator(name).spec.model_copy(update={"shapes": SMALL})


def example(name: str) -> str:
    return (ROOT / "kernels" / "external" / "example" / f"{name}.py").read_text()


# --- independent formulations (float64, written differently from the references) ---

def layernorm_loops(x: np.ndarray) -> np.ndarray:
    out = np.empty(x.shape)
    for i, row in enumerate(x.astype(np.float64)):
        m = math.fsum(row) / len(row)
        var = math.fsum((v - m) ** 2 for v in row) / len(row)
        out[i] = [(v - m) / math.sqrt(var + 1e-5) for v in row]
    return out


def rmsnorm_loops(x: np.ndarray) -> np.ndarray:
    out = np.empty(x.shape)
    for i, row in enumerate(x.astype(np.float64)):
        r = math.sqrt(math.fsum(v * v for v in row) / len(row) + 1e-6)
        out[i] = [v / r for v in row]
    return out


def gelu_loops(x: np.ndarray) -> np.ndarray:
    c = math.sqrt(2.0 / math.pi)
    return np.vectorize(lambda v: 0.5 * v * (1.0 + math.tanh(c * (v + 0.044715 * v ** 3))))(x.astype(np.float64))


INDEPENDENT = {"layernorm": layernorm_loops, "rmsnorm": rmsnorm_loops, "gelu": gelu_loops}


def test_the_new_operators_are_discovered_with_no_problems():
    ok, problems = discover()
    assert set(NEW) <= set(ok) and not (set(NEW) & set(problems))


@pytest.mark.parametrize("name", NEW)
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_reference_matches_an_independent_formulation(name, dtype):
    op = get_operator(name).module
    for c in generate_cases(small(name), 1, [dtype]):
        (x,) = c.args
        if not np.isfinite(x).all() or c.kind in ("cube_overflow",):
            continue   # special values are checked by the gate against the reference itself
        got = op.reference(x)
        assert got.dtype == x.dtype and got.shape == x.shape, c.name
        want = INDEPENDENT[name](x)
        tol = 2e-5 if dtype == "float32" else 1e-12
        scale = np.maximum(np.abs(want), error_scale(op, (x,)) if hasattr(op, "error_scale") else 0)
        assert np.all(np.abs(got - want) <= tol * np.maximum(scale, 1e-30)), c.name


@pytest.mark.parametrize("name", NEW)
def test_exact_agrees_with_the_float64_reference(name):
    op = get_operator(name).module
    for c in generate_cases(small(name), 2, ["float64"]):
        (x,) = c.args
        ref = op.reference(x)
        with mpmath.workdps(40):
            oracle = compute_oracle(op, (x,), ref, wider=False)
        assert oracle.kind == "mpmath"
        worst, _ = max_ulp_error(ref, oracle, error_scale(op, (x,)))
        assert worst is not None and worst < 16, (c.name, worst)   # NumPy is a few ULPs off, not more


@pytest.mark.parametrize("name", NEW)
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_reference_satisfies_its_exact_relations(name, dtype):
    op = get_operator(name)
    rng = np.random.default_rng(3)
    for case in generate_cases(small(name), 3, [dtype]):
        for rel in op.relations:
            extra = rel.inputs(case.args, rng)
            outs = [op.module.reference(*case.args)] + [op.module.reference(*e) for e in extra]
            got, expected = rel.check(case.args, outs)
            assert got.shape == expected.shape, (rel.name, case.name)
            if rel.exact:
                assert np.array_equal(got, expected, equal_nan=True), (rel.name, case.name)


def test_special_values_follow_the_reference_rules():
    ln, rms, gelu = (get_operator(n).module for n in NEW)
    x = np.array([[1.0, 2.0, np.nan], [3.0, np.inf, 4.0], [5.0, 5.0, 5.0]])
    out = ln.reference(x)
    assert np.isnan(out[:2]).all() and np.array_equal(out[2], [0.0, 0.0, 0.0])
    out = rms.reference(x)
    assert np.isnan(out[0]).all() and np.array_equal(out[1], [0.0, np.nan, 0.0], equal_nan=True)
    out = gelu.reference(np.array([[np.inf, -np.inf, np.nan, 1e200, -1e200]]))
    assert out[0, 0] == np.inf and np.isnan(out[0, 1:3]).all() and out[0, 3] == 1e200
    assert out[0, 4] == 0.0 and math.copysign(1.0, out[0, 4]) == -1.0


def test_erf_and_tanh_gelu_differ_by_at_most_5e_4():
    """The teaching point behind gelu_erf_instead_of_tanh.py, measured, not assumed."""
    x = np.linspace(-8, 8, 20001)
    exact_gelu = np.array([0.5 * v * (1 + math.erf(v / math.sqrt(2))) for v in x])
    d = np.abs(get_operator("gelu").module.reference(x[None, :])[0] - exact_gelu)
    assert 4e-4 < d.max() < 5e-4


@pytest.mark.parametrize("name", NEW)
def test_example_kernel_passes_and_names_no_broken_relation(name):
    spec = small(name)
    ev = evaluate_code(example(name), spec, generate_cases(spec, 21), seed=21)
    assert ev.passed, ev.gate.reason if ev.gate else ev.error
    assert ev.gate.metamorphic and all(ev.gate.metamorphic.values())


@pytest.mark.parametrize("bug, caught_by", [
    ("layernorm_one_pass_variance", "large_offset"),
    ("layernorm_wrong_epsilon", "tiny"),
    ("layernorm_unbiased_variance", "normal"),
    ("rmsnorm_eps_outside_sqrt", "tiny"),
    ("gelu_erf_instead_of_tanh", "transition"),
])
def test_classic_mistakes_fail_on_the_case_meant_to_catch_them(bug, caught_by):
    name = bug.split("_")[0]
    spec = small(name)
    ev = evaluate_code((BUGS / f"{bug}.py").read_text(), spec, generate_cases(spec, 5), seed=5)
    assert not ev.passed and ev.failure_type == "accuracy"
    assert any(not c.passed for c in ev.gate.cases if c.name.endswith("/" + caught_by)), bug


def test_one_pass_variance_is_caught_in_float64_too():
    """E[x^2] - E[x]^2 cancels even with float64 accumulators, once the mean is 1e4."""
    spec = small("layernorm")
    ev = evaluate_code((BUGS / "layernorm_one_pass_variance.py").read_text(), spec,
                       generate_cases(spec, 6, ["float64"]), seed=6)
    offset = [c for c in ev.gate.cases if c.name.endswith("/large_offset")]
    assert offset and not any(c.passed for c in offset)
    assert all(c.check == "ulp" and c.max_ulp_cand > 100 * max(c.max_ulp_base, 1) for c in offset)


def test_the_prompt_carries_the_operator_traps():
    text = write_messages(get_operator("layernorm").spec, ["float32"])[1]["content"]
    assert "TWO passes" in text and "INSIDE the square root" in text and "layernorm(-x) == -layernorm(x)" in text
    text = write_messages(get_operator("gelu").spec, ["float32"])[1]["content"]
    assert "TANH approximation" in text and "0.044715" in text
