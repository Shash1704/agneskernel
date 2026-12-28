"""Approved kernels on array sizes that no spec lists. The gate always uses each operator's own few shapes, so an
unrolled loop that is wrong for a leftover of 1, 2 or 3 elements could pass there and fail for a user. Each
reference is also compared with a separate library or method, on random inputs from hypothesis."""

import json
import math
from pathlib import Path

import numpy as np
import pytest
import scipy.ndimage
import scipy.special
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from agneskernel.inputs import generate_cases
from agneskernel.pipeline import evaluate_code
from agneskernel.registry import get_operator

APPROVED = Path(__file__).parents[2] / "kernels" / "approved"
ROWS = [[1, 1], [1, 2], [2, 3], [3, 5], [5, 8], [1, 9], [17, 1], [2, 1025], [33, 127]]
SIZES = {
    "softmax": ROWS, "layernorm": ROWS, "rmsnorm": ROWS, "gelu": ROWS,
    "stencil5": [[3, 3], [3, 4], [4, 3], [3, 65], [66, 3], [5, 6], [31, 130]],
    "spmm_csr": [[1, 1, 1], [1, 9, 2], [9, 1, 3], [3, 4, 5], [17, 31, 1], [8, 65, 7]],
    "pairdist": [[1, 1, 1], [1, 2, 2], [2, 1, 3], [3, 5, 4], [6, 4, 5], [9, 7, 33], [1, 40, 7]],
    "filter3x3": [[1, 1], [1, 2], [2, 1], [2, 2], [1, 9], [17, 1], [3, 5], [31, 130]],
}


def kernel_files():
    found = [(p.parent.parent.name, p.parent.name, p) for p in sorted(APPROVED.glob("*/*/kernel.py"))]
    examples = Path(__file__).parents[2] / "kernels" / "external" / "example"
    return found + [(op, d, examples / f"{op}.py") for op in ("pairdist", "filter3x3")
                    for d in ("float32", "float64") if (op, d) not in {f[:2] for f in found}]


@pytest.mark.parametrize("op, dtype, path", kernel_files(), ids=lambda v: v if isinstance(v, str) else "")
def test_kernels_are_accurate_on_sizes_the_gate_never_uses(op, dtype, path):
    spec = get_operator(op).spec.model_copy(update={"shapes": SIZES[op]})
    ev = evaluate_code(path.read_text(), spec, generate_cases(spec, 2026, [dtype]), seed=2026)
    assert ev.passed, ev.error


def test_every_operator_has_unusual_sizes_here():
    ops = {json.loads((p.parent / "certificate.json").read_text())["certificate"]["operator"]
           for p in APPROVED.glob("*/*/kernel.py")}
    assert ops <= set(SIZES)


def grids(lo, hi, min_side=1):
    return arrays(np.float64, st.tuples(st.integers(min_side, 7), st.integers(min_side, 40)),
                  elements=st.floats(lo, hi, allow_nan=False, allow_infinity=False, allow_subnormal=False))


@settings(max_examples=150, deadline=None)
@given(grids(-600, 600))
def test_softmax_agrees_with_scipy(x):
    np.testing.assert_allclose(get_operator("softmax").module.reference(x), scipy.special.softmax(x, axis=-1),
                               rtol=1e-11, atol=1e-300)


@settings(max_examples=150, deadline=None)
@given(grids(-1e6, 1e6, min_side=3))
def test_stencil_agrees_with_a_convolution(u):
    out = get_operator("stencil5").module.reference(u)
    want = scipy.ndimage.convolve(u, np.array([[0, .25, 0], [.25, 0, .25], [0, .25, 0]]), mode="constant")
    np.testing.assert_allclose(out[1:-1, 1:-1], want[1:-1, 1:-1], rtol=1e-12, atol=1e-9)
    edge = np.ones(u.shape, bool)
    edge[1:-1, 1:-1] = False
    assert np.array_equal(out[edge], u[edge])


@settings(max_examples=150, deadline=None)
@given(grids(-1e3, 1e3))
def test_layernorm_output_has_the_promised_mean_and_variance(x):
    """Not a second formula but the purpose of the operator: mean 0, variance var / (var + eps)."""
    out = get_operator("layernorm").module.reference(x)
    var = np.array([math.fsum((v - math.fsum(r) / len(r)) ** 2 for v in r) / len(r) for r in x])
    np.testing.assert_allclose(out.mean(axis=-1), 0, atol=1e-9)
    np.testing.assert_allclose(np.mean(out * out, axis=-1), var / (var + 1e-5), rtol=1e-7, atol=1e-12)


@settings(max_examples=150, deadline=None)
@given(grids(-1e3, 1e3))
def test_rmsnorm_output_has_the_promised_size(x):
    out = get_operator("rmsnorm").module.reference(x)
    ms = np.mean(x * x, axis=-1)
    np.testing.assert_allclose(np.mean(out * out, axis=-1), ms / (ms + 1e-6), rtol=1e-9, atol=1e-12)


@settings(max_examples=150, deadline=None)
@given(grids(-30, 30))
def test_gelu_stays_close_to_the_exact_erf_form(x):
    exact = x * scipy.special.ndtr(x)
    assert np.all(np.abs(get_operator("gelu").module.reference(x) - exact) < 5e-4)
