"""R11: a full run on one operator finishes in under 5 minutes.

One deadline (budget.time_budget) bounds every slow step: the Agnes call, backoff waits, the
sandbox and the benchmark. No new repair round starts when too little time is left, and
every run records how long it took."""

import time
from types import SimpleNamespace

import pytest

from agneskernel import server
from agneskernel.bench import run_benchmark
from agneskernel.budget import bounded, remaining, time_budget
from agneskernel.config import get_settings
from agneskernel.fake_client import FakeAgnesClient
from agneskernel.pipeline import MIN_ROUND_S
from tests.test_agnes_client import FakeStatusError, fake_response, make_client
from tests.test_pipeline_offline import BAD_IMPORT, reply, run, spec, store  # noqa: F401 (fixtures)
from tests.test_sandbox import GOOD_NUMBA
from tests.test_server import isolated, page, start_and_finish, use_fake  # noqa: F401 (autouse)


def test_default_budget_is_five_minutes():
    assert get_settings().run_budget_s == 300


def test_bounded_cuts_each_step_to_the_deadline():
    assert remaining() is None and bounded(60) == 60          # outside a run: the step's own timeout
    with time_budget(10):
        assert 9 < remaining() <= 10
        assert 9 < bounded(60) <= 10 and bounded(5) == 5       # never longer than the run has left
    with time_budget(0.001):
        time.sleep(0.01)
        assert bounded(60) == 1.0                              # floor: a step always gets a moment
    assert remaining() is None                                 # the deadline does not leak out


class SlowFake(FakeAgnesClient):
    """Each reply takes a moment, like a real API call."""
    def chat(self, role, messages):
        time.sleep(1.5)
        return super().chat(role, messages)


def test_no_repair_round_starts_without_enough_time(spec, store):  # noqa: F811
    # Round 0 fails; with < MIN_ROUND_S left the run stops instead of overrunning the budget.
    res = run(spec, SlowFake([reply(BAD_IMPORT), reply(GOOD_NUMBA)]), store, ["float32"],
              budget_s=MIN_ROUND_S + 1)
    assert res.status == "rejected" and len(res.attempts) == 1
    assert "time budget" in res.error and store.get_run(res.run_id)["error"] == res.error
    assert res.elapsed_s < MIN_ROUND_S + 1


def test_run_within_budget_is_unchanged_and_timed(spec, store):  # noqa: F811
    res = run(spec, FakeAgnesClient([reply(BAD_IMPORT), reply(GOOD_NUMBA)]), store, ["float32"], budget_s=300)
    assert res.status == "awaiting_review" and len(res.attempts) == 2   # the repair still happens
    assert 0 < res.elapsed_s < 300
    assert store.get_run(res.run_id)["finished_at"] is not None


def test_backoff_never_waits_past_the_deadline():
    e = FakeStatusError(429)
    e.response = SimpleNamespace(headers={"retry-after": "30"})
    client, calls, sleeps = make_client([e, fake_response()])
    with time_budget(5), pytest.raises(FakeStatusError):
        client.chat("writer", [])
    assert sleeps == [] and len(calls) == 1          # gave up at once instead of sleeping 30 s


def test_benchmark_skips_the_optional_single_thread_pass_when_time_is_short(spec):  # noqa: F811
    with time_budget(12):
        r = run_benchmark(GOOD_NUMBA, spec, ["float32"], seed=1, threads=2, warmup=1, repeats=3, shape=[16, 33])
    assert r.ok and r.single_thread is None          # the required timing ran; the extra one did not


def test_duration_is_shown_on_the_pages(monkeypatch):
    use_fake(monkeypatch, [reply(GOOD_NUMBA)])
    run_id = start_and_finish()
    d = server.get_run(run_id)
    assert d["duration_s"] is not None and d["duration_s"] < 300 and d["budget_s"] == 300
    html = server.run_page(page(f"/runs/{run_id}/page"), run_id).body.decode()
    assert "took" in html and 'title="R11 target: under 5 min"' in html
    index = server.dashboard(page("/dashboard")).body.decode()
    rows = index.split('class="rows runlist"')[1].split("</section>")[0]
    assert 'title="R11 target: under 5 min"' in rows                         # and beside every run in the list


def test_duration_of_runs_recorded_before_finished_at_existed():
    run = {"created_at": "2026-12-06T15:10:35+00:00", "finished_at": None, "status": "awaiting_review"}
    attempts = [{"created_at": "2026-12-06T15:11:19+00:00"}]
    assert server.run_duration_s(run, attempts) == 44.0                      # run 10's real 44 s
    assert server.run_duration_s({**run, "status": "running"}, attempts) is None   # still going
