"""3x3 image filter: the reference agrees with SciPy and with hand-computed pictures, the example kernel passes,
other correct orders of addition are not failed by bad luck, and each trap is caught by the case meant for it."""

from __future__ import annotations

from pathlib import Path

import mpmath
import numpy as np
import pytest
from scipy import ndimage, signal

from agneskernel.inputs import generate_cases
from agneskernel.operators import filter3x3 as module
from agneskernel.oracle import compute_oracle, error_scale, max_ulp_error
from agneskernel.pipeline import evaluate_code
from agneskernel.registry import discover, get_operator

ROOT = Path(__file__).resolve().parents[1]
BUGS = ROOT / "agneskernel" / "redteam" / "bugs"
EXAMPLE = (ROOT / "kernels" / "external" / "example" / "filter3x3.py").read_text()


@pytest.fixture(scope="module")
def small():
    return get_operator("filter3x3").spec.model_copy(update={"shapes": [[3, 3], [17, 33]]})


def test_it_is_discovered_with_no_problems():
    ok, problems = discover()
    assert "filter3x3" in ok and "filter3x3" not in problems


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_reference_matches_two_scipy_routines(small, dtype):
    """Independent code: ndimage.correlate handles the border itself, correlate2d gets a padded image."""
    for c in generate_cases(small, 1, [dtype]):
        if c.kind == "with_nan_inf":
            continue        # SciPy skips weights of 0, so it hides the NaN: see the next test
        img, w = (a.astype(np.float64) for a in c.args)
        got, scale = module.reference(*c.args), module.error_scale(*c.args)
        assert got.shape == img.shape and got.dtype == np.dtype(dtype), c.name
        for want in (ndimage.correlate(img, w, mode="nearest"),
                     signal.correlate2d(np.pad(img, 1, mode="edge"), w, mode="valid")):
            assert np.all(np.abs(got - want) <= (1e-6 if dtype == "float32" else 1e-14) * scale), c.name


def test_pictures_worked_out_by_hand():
    img = np.array([[1.0, 2.0], [3.0, 4.0]])
    corner = np.zeros((3, 3))
    corner[0, 0] = 1.0                       # each pixel becomes the one up and to its left; the edge repeats
    assert np.array_equal(module.reference(img, corner), [[1, 1], [1, 1]])
    right = np.zeros((3, 3))
    right[1, 2] = 1.0                        # not flipped: the pixel to the right
    assert np.array_equal(module.reference(img, right), [[2, 2], [4, 4]])
    assert np.array_equal(module.reference(np.full((4, 5), 7.0), module.BLUR), np.full((4, 5), 7.0))
    assert np.array_equal(module.reference(np.full((4, 5), 7.0), module.SOBEL), np.zeros((4, 5)))


def test_a_broken_pixel_shows_even_through_a_weight_of_zero():
    img = np.ones((5, 5))
    img[2, 2] = np.nan
    bad = np.isnan(module.reference(img, module.SHARPEN))       # its corner weights are 0
    assert bad[1:4, 1:4].all() and bad.sum() == 9


def test_exact_agrees_with_the_reference(small):
    for c in generate_cases(small, 2, ["float64"]):
        ref = module.reference(*c.args)
        with mpmath.workdps(40):
            oracle = compute_oracle(module, c.args, ref, wider=False)
        assert oracle.kind == "mpmath"
        worst, _ = max_ulp_error(ref, oracle, error_scale(module, c.args))
        assert worst is not None and worst < 5, (c.name, worst)      # at most 9 roundings of half an ULP


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_reference_keeps_its_exact_relations(small, dtype):
    rng = np.random.default_rng(3)
    for c in generate_cases(small, 3, [dtype]):
        for rel in get_operator("filter3x3").relations:
            outs = [module.reference(*a) for a in [c.args, *rel.inputs(c.args, rng)]]
            got, want = rel.check(c.args, outs)
            assert got.shape == want.shape, (rel.name, c.name)
            if rel.exact:
                assert np.array_equal(got, want, equal_nan=True), (rel.name, c.name)


def test_example_kernel_passes(small):
    ev = evaluate_code(EXAMPLE, small, generate_cases(small, 21), seed=21)
    assert ev.passed, ev.error
    assert len(ev.gate.metamorphic) == 3 and all(ev.gate.metamorphic.values())


def test_adding_column_by_column_is_also_accepted(small):
    """Just as correct as the reference's order. This order is the one that failed 3 of 2,790 cases when the
    spec's ulp_floor was 1; checked in plain NumPy so that many tiny images fit in a second."""
    k, floor = small.ulp_k, small.ulp_floor
    for seed in range(120):
        for c in module.make_cases(np.dtype("float32"), (3, 3), np.random.default_rng(seed)):
            if c.name == "with_nan_inf":
                continue
            (img, w), scale = c.args, error_scale(module, c.args)
            p, out = np.pad(img, 1, mode="edge"), np.zeros_like(img)
            for b in range(3):
                for a in range(3):
                    out += w[a, b] * p[a:a + img.shape[0], b:b + img.shape[1]]
            ref = module.reference(img, w)
            oracle = compute_oracle(module, c.args, ref)
            base, mine = (max_ulp_error(v, oracle, scale)[0] for v in (ref, out))
            assert mine <= k * max(base, floor), (seed, c.name)


@pytest.mark.parametrize("bug, caught_by, not_by", [
    ("flips_weights", "normal", "photo_blur"),
    ("flips_weights", "only_corner", "photo_sharpen"),
    ("dark_border", "bright_border", None),
    ("skips_zero_weights", "with_nan_inf", "photo_sharpen"),
    ("clips_to_255", "edge_detect", "photo_blur"),
])
def test_each_trap_is_caught_by_the_case_meant_for_it(small, bug, caught_by, not_by):
    ev = evaluate_code((BUGS / f"filter3x3_{bug}.py").read_text(), small, generate_cases(small, 5, ["float32"]), seed=5)
    failed = {c.name.split("/")[-1] for c in ev.gate.cases if not c.passed}
    assert not ev.passed and caught_by in failed and not_by not in failed, failed


def test_reading_one_pixel_too_far_is_caught_although_every_answer_is_right(small):
    ev = evaluate_code((BUGS / "filter3x3_reads_past_end.py").read_text(), small,
                       generate_cases(small, 5, ["float32"]), seed=5)
    assert not ev.passed and ev.failure_type == "runtime" and "outside" in ev.error.lower()
