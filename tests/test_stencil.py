"""M8: the 2D 5-point stencil (one Jacobi step), end to end, plus the sandbox rule that a
kernel must leave its inputs alone."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from agneskernel.inputs import generate_cases
from agneskernel.operators import stencil5 as op
from agneskernel.pipeline import evaluate_code
from agneskernel.prompts import write_messages
from agneskernel.registry import get_operator

ROOT = Path(__file__).resolve().parents[1]
GOOD = (ROOT / "kernels" / "external" / "example" / "stencil5.py").read_text()
SMALL = [[3, 3], [17, 40]]


@pytest.fixture
def small():
    return get_operator("stencil5").spec.model_copy(update={"shapes": SMALL})


def loops(u: np.ndarray) -> np.ndarray:
    """An independent float64 implementation: explicit loops over the definition."""
    v = u.astype(np.float64)
    out = v.copy()
    for i in range(1, v.shape[0] - 1):
        for j in range(1, v.shape[1] - 1):
            out[i, j] = (v[i - 1, j] + v[i + 1, j] + v[i, j - 1] + v[i, j + 1]) / 4
    return out


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_reference_matches_an_independent_loop(small, dtype):
    for c in generate_cases(small, 1, [dtype]):
        (u,) = c.args
        ref = op.reference(u)
        assert ref.dtype == u.dtype and ref.shape == u.shape
        # Relative to the size of the terms (error_scale): neighbours of mixed sign cancel.
        eps = np.finfo(u.dtype).eps
        want = loops(u)
        assert np.array_equal(np.isnan(ref), np.isnan(want)), c.name
        fin = np.isfinite(want)
        assert np.array_equal(ref[~fin], want[~fin].astype(u.dtype), equal_nan=True), c.name
        err = np.abs(ref[fin].astype(np.float64) - want[fin])
        assert np.all(err <= 4 * eps * op.error_scale(u)[fin] + 1e-300), c.name


def test_boundary_is_copied_and_input_untouched():
    u = np.random.default_rng(0).standard_normal((5, 6))
    before = u.copy()
    out = op.reference(u)
    assert np.array_equal(u, before)                        # never modifies u
    assert not np.shares_memory(out, u)
    for edge in (np.s_[0, :], np.s_[-1, :], np.s_[:, 0], np.s_[:, -1]):
        assert np.array_equal(out[edge], u[edge])


def test_constant_field_and_thin_grids_come_back_unchanged(small):
    cases = {c.name.split("/")[-1] + c.name.split("/")[1]: c.args[0] for c in generate_cases(small, 2, ["float32"])}
    for name, u in cases.items():
        if name.startswith(("constant", "thin")):
            assert np.array_equal(op.reference(u), u), name


def test_cases_cover_the_stencil_edge_cases(small):
    cases = {c.name.split("/", 1)[1]: c.args[0] for c in generate_cases(small, 3, ["float64"])}
    assert cases["3x3/normal"].shape == (3, 3)
    assert cases["17x40/thin"].shape == (2, 40)
    nc = cases["17x40/non_contiguous"]
    assert nc.flags.f_contiguous and not nc.flags.c_contiguous
    assert np.isnan(cases["17x40/with_nan_inf"]).any() and np.isinf(cases["17x40/with_nan_inf"]).any()
    bd = cases["17x40/boundary_distinct"]
    assert not bd[1:-1, 1:-1].any() and bd[0].all()


def test_cost_model():
    u = np.zeros((10, 20), dtype=np.float32)
    assert op.bytes_moved(u) == 2 * u.nbytes
    assert op.flops(u) == 4 * 8 * 18
    assert op.flops(np.zeros((2, 5))) == 0


def test_correct_kernel_is_verified(small):
    ev = evaluate_code(GOOD, small, generate_cases(small, 4), seed=4)
    assert ev.passed, ev.error
    assert set(ev.gate.metamorphic) == {"scale_by_two", "additivity", "transpose"}


@pytest.mark.parametrize("bug, relation", [("assumes_square", "transpose"), ("off_by_one", "transpose")])
def test_transpose_relation_sees_direction_bugs(small, bug, relation):
    code = (ROOT / "agneskernel" / "redteam" / "bugs" / f"stencil5_{bug}.py").read_text()
    ev = evaluate_code(code, small, generate_cases(small, 5), seed=5)
    assert not ev.passed and relation in ev.gate.broken_relations


def test_wrong_coefficient_keeps_linearity_but_fails_accuracy(small):
    """A wrong coefficient is still linear and symmetric: only the accuracy gate catches it."""
    code = (ROOT / "agneskernel" / "redteam" / "bugs" / "stencil5_wrong_coefficient.py").read_text()
    ev = evaluate_code(code, small, generate_cases(small, 6), seed=6)
    assert not ev.passed and ev.gate.failed
    assert all(ev.gate.metamorphic.values())


def test_kernel_that_writes_into_its_input_is_rejected(small):
    code = (ROOT / "agneskernel" / "redteam" / "bugs" / "stencil5_writes_into_input.py").read_text()
    ev = evaluate_code(code, small, generate_cases(small, 7), seed=7)
    assert not ev.passed and ev.failure_type == "runtime"
    assert "modified its input" in ev.error


def test_kernel_that_returns_its_input_is_rejected(small):
    code = "import numpy as np\n\ndef kernel(u):\n    return u\n"
    ev = evaluate_code(code, small, generate_cases(small, 8), seed=8)
    assert not ev.passed and "returned its input" in ev.error


def test_prompt_explains_the_stencil(small):
    text = write_messages(small, ["float32"])[1]["content"]
    for needed in ("0.25 * (u[i-1, j]", "Boundary rows and columns", "never write into u", "2 x N"):
        assert needed in text, needed
