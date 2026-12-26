"""The re-check: a kernel must pass the gate on several fresh input sets before a person sees it."""

from __future__ import annotations

import json
import time

import pytest

from agneskernel import pipeline
from agneskernel.budget import remaining, time_budget
from agneskernel.config import get_settings
from agneskernel.fake_client import FakeAgnesClient
from agneskernel.pipeline import CandidateEval, check_human_edit, recheck
from tests.test_pipeline_offline import fake_bench, reply, run, spec, store  # noqa: F401 (fixtures)
from tests.test_sandbox import GOOD_NUMBA, UNSTABLE_NUMBA

FAST, SLOW = GOOD_NUMBA + "\n# fast\n", GOOD_NUMBA + "\n# slow\n"
FRESH = 10_000      # re-check seeds are the run's seed + this, so they never repeat the run's own


@pytest.fixture
def flaky(monkeypatch):
    """Make kernels containing `marker` fail on the fresh seeds listed (offsets), as a real
    borderline kernel does; everything else goes through the real gate. Records seeds used."""
    real, seen = pipeline.evaluate_code, []

    def install(marker: str, offsets: set[int], run_seed: int = 42, kind: str = "accuracy"):
        def fake(code, sp, cases, timeout_s=60, seed=0, bounds=True):
            if seed < run_seed + FRESH:
                return real(code, sp, cases, timeout_s=timeout_s, seed=seed, bounds=bounds)
            seen.append(seed)
            bad = marker in code and seed - run_seed - FRESH in offsets
            return CandidateEval(passed=not bad, failure_type=kind if bad else None, error="4.78 ULP" if bad else "")
        monkeypatch.setattr(pipeline, "evaluate_code", fake)
        return seen
    return install


def test_real_gate_accepts_a_good_kernel_and_fails_a_bad_one(spec):  # noqa: F811
    good = recheck(GOOD_NUMBA, spec, ["float32"], 2, seed=7)
    assert (good.passed, good.failure) == (2, None)
    bad = recheck(UNSTABLE_NUMBA, spec, ["float32"], 2, seed=7)
    assert bad.passed == 0 and bad.failure.failure_type == "accuracy" and "seed 7" in bad.failure.error


def test_a_borderline_kernel_is_not_accepted_and_loses_its_speedup(spec, store, flaky):  # noqa: F811
    flaky("fast", {5})
    res = run(spec, FakeAgnesClient([reply(FAST)]), store, ["float32"], seed=42, max_repairs=0, rechecks=12,
              benchmark=fake_bench(3.0))
    assert res.status == "rejected" and res.final_code is None
    row = store.attempts(res.run_id)[0]
    assert row["failure_type"] == "accuracy" and "failed a fresh one" in row["error"]
    assert row["bench_json"] is None and "3.00x" not in " ".join(res.notes)     # rule 5


def test_the_next_fastest_is_tried_and_the_failed_ones_speedup_is_never_quoted(spec, store, flaky):  # noqa: F811
    flaky("fast", {0})
    res = run(spec, FakeAgnesClient([reply(FAST), reply(SLOW)]), store, ["float32"], seed=42, candidates=2,
              rechecks=4, benchmark=fake_bench(3.0, 2.0, 1.9))
    assert res.status == "awaiting_review" and res.final_code == SLOW
    assert res.final_eval.bench.speedup == 1.9 and "3.00x" not in " ".join(res.notes)
    assert "passed all 4 fresh sets" in " ".join(res.notes)


def test_a_failed_recheck_goes_to_repair_with_its_error(spec, store, flaky):  # noqa: F811
    flaky("fast", {1})
    fake = FakeAgnesClient([reply(FAST), reply(SLOW)])
    res = run(spec, fake, store, ["float32"], seed=42, rechecks=4)
    assert res.status == "awaiting_review" and res.final_code == SLOW
    prompt = fake.calls[1][1][-1]["content"]
    assert "Failure type: accuracy" in prompt and "4.78 ULP" in prompt


def test_seeds_are_fresh_reproducible_and_stop_after_a_failing_batch(spec, store, flaky):  # noqa: F811
    seen = flaky("fast", {2})
    out = recheck(FAST, spec, ["float32"], 12, 42 + FRESH)
    assert sorted(seen) == [42 + FRESH + i for i in range(4)] and out.passed == 3


def test_running_out_of_time_is_stated_not_hidden(spec, store, flaky):  # noqa: F811
    seen = flaky("nothing", set())
    with time_budget(pipeline.RECHECK_MIN_S - 1):
        out = recheck(FAST, spec, ["float32"], 12, 42 + FRESH)
    assert not seen and out.failure is None and "passed 0 of 12" in out.describe() and "NOT run" in out.describe()


def test_worker_threads_keep_the_runs_deadline(spec, monkeypatch):  # noqa: F811
    left = []
    monkeypatch.setattr(pipeline, "evaluate_code",
                        lambda *a, **k: left.append(remaining()) or CandidateEval(passed=True))
    start = time.monotonic()
    with time_budget(100):
        recheck(FAST, spec, ["float32"], 4, 1)
    assert len(left) == 4 and all(99 - (time.monotonic() - start) < x <= 100 for x in left)


def test_a_reviewers_edit_is_rechecked_too(spec, store, flaky):  # noqa: F811
    res = run(spec, FakeAgnesClient([reply(SLOW)]), store, ["float32"], seed=42)
    flaky("fast", {3}, run_seed=77)
    edit = check_human_edit(spec, store, res.run_id, FAST, benchmark=fake_bench(3.0), seed=77, rechecks=4)
    assert not edit.accepted and edit.eval.bench is None
    last = store.attempts(res.run_id)[-1]
    assert "failed on fresh hidden inputs" in json.loads(last["prompt"])[0]["content"]
    assert store.get_run(res.run_id)["final_attempt_id"] != last["id"]      # the old kernel stays


def test_on_by_default(monkeypatch):
    monkeypatch.delenv("AGNES_RECHECKS")
    assert get_settings().rechecks == 12
