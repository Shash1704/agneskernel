"""Tests for the benchmark harness: real timings on a mid-size shape, plus the pure
summarize() logic (speedup, min over dtypes, large-speedup flag)."""

import pytest

from agneskernel.bench import SUSPICIOUS_SPEEDUP, run_benchmark, summarize
from agneskernel.spec import load_spec
from tests.test_sandbox import GOOD_NUMBA

# Deliberately slow but correct: computes the softmax three times.
SLOW = """\
import numpy as np

def kernel(x):
    for _ in range(3):
        m = np.max(x, axis=-1, keepdims=True)
        e = np.exp(x - m)
        out = e / np.sum(e, axis=-1, keepdims=True)
    return out
"""


@pytest.fixture(scope="module")
def spec():
    return load_spec("softmax")


def test_real_benchmark_shape_and_stats(spec):
    r = run_benchmark(GOOD_NUMBA, spec, ["float32", "float64"], seed=1, threads=2,
                      warmup=2, repeats=7, shape=[128, 1024])
    assert r.ok, r.error
    assert [c.dtype for c in r.cases] == ["float32", "float64"]
    for c in r.cases:
        assert c.shape == [128, 1024]
        for t in (c.baseline, c.candidate):
            assert 0 < t.p10_ns <= t.median_ns <= t.p90_ns
        assert c.speedup == pytest.approx(c.baseline.median_ns / c.candidate.median_ns)
    assert r.speedup == min(c.speedup for c in r.cases)
    assert r.threads == 2 and r.repeats == 7
    # threads > 1 also measures a 1-thread run of both sides, for context
    st = r.single_thread
    assert st is not None and st.ok and st.threads == 1 and st.single_thread is None
    assert set(r.per_dtype_single()) == {"float32", "float64"}
    assert "With 1 thread:" in r.describe()


def test_slow_kernel_measures_below_one(spec):
    r = run_benchmark(SLOW, spec, ["float64"], seed=2, threads=1, warmup=2, repeats=9, shape=[256, 1024])
    assert r.ok and r.speedup < 1.0


def test_crashing_kernel_reports_error(spec):
    r = run_benchmark("def kernel(x):\n    raise RuntimeError('boom')\n", spec, ["float32"], seed=3,
                      warmup=1, repeats=1, shape=[4, 4])
    assert not r.ok and "boom" in r.error


def raw(base_ns, cand_ns, dtype="float32"):
    return {"dtype": dtype, "shape": [2, 2], "baseline_ns": base_ns, "candidate_ns": cand_ns}


def test_summarize_takes_min_over_dtypes_and_medians():
    r = summarize({"ok": True, "results": [raw([100] * 5, [10] * 5), raw([100] * 5, [50] * 5, "float64")]},
                  warmup=5, repeats=5, threads=4)
    assert r.speedup == pytest.approx(2.0) and not r.suspicious
    r2 = summarize({"ok": True, "results": [raw([10, 10, 1000], [5, 5, 5])]}, 5, 3, 1)
    assert r2.cases[0].baseline.median_ns == 10  # one outlier does not move the median


def test_summarize_flags_a_very_large_speedup_for_a_human_look():
    r = summarize({"ok": True, "results": [raw([1000 * SUSPICIOUS_SPEEDUP * 2] * 3, [1000] * 3)]}, 5, 3, 1)
    assert r.large_speedup
    assert not r.suspicious  # "physically impossible" needs a roofline (peaks), see test_stats_roofline


def test_summarize_failure():
    r = summarize({"ok": False, "error": "Traceback...\nValueError: x"}, 5, 30, 2)
    assert not r.ok and "ValueError" in r.describe()


def test_single_thread_run_is_not_repeated_when_threads_is_one(spec):
    r = run_benchmark(GOOD_NUMBA, spec, ["float32"], seed=4, threads=1, warmup=1, repeats=3, shape=[16, 64])
    assert r.ok and r.single_thread is None and r.per_dtype_single() == {}
    assert "With 1 thread" not in r.describe()
