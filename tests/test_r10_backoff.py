"""R10: HTTP 429/503 are handled with bounded exponential backoff.

Offline: a scripted transport raises the errors and a fake sleep records every wait, so the
tests take milliseconds and check the exact policy (no network, no real waiting)."""

from types import SimpleNamespace

import pytest

from agneskernel.agnes_client import backoff_delay, is_retryable, retry_after_s
from agneskernel.fake_client import FakeAgnesClient
from agneskernel.store import Store
from tests.test_agnes_client import FakeStatusError, fake_response, make_client
from tests.test_pipeline_offline import reply, run, spec, store  # noqa: F401 (fixtures)
from tests.test_sandbox import GOOD_NUMBA


def status_error(code: int, **headers) -> FakeStatusError:
    e = FakeStatusError(code)
    e.response = SimpleNamespace(headers=headers)
    return e


class APIConnectionError(Exception):   # same class names the openai SDK uses
    pass


class APITimeoutError(APIConnectionError):
    pass


def test_backoff_grows_exponentially_and_is_capped():
    # Full jitter: each wait is uniform in [0, min(cap, 2^attempt)], so the ceiling doubles.
    for attempt, ceiling in [(0, 1), (1, 2), (2, 4), (3, 8), (4, 16), (5, 30), (12, 30)]:
        waits = [backoff_delay(attempt, cap_s=30.0) for _ in range(300)]
        assert 0 <= min(waits) and max(waits) <= ceiling
        assert max(waits) > ceiling * 0.6          # the ceiling is actually reached, not stuck low


def test_server_retry_after_is_honoured_but_bounded():
    client, calls, sleeps = make_client([status_error(429, **{"retry-after": "7"}), fake_response()])
    r = client.chat("writer", [])
    assert sleeps[0] >= 7 and r.retries == 1 and r.retry_wait_s == pytest.approx(sleeps[0])
    client, _, sleeps = make_client([status_error(503, **{"retry-after": "3600"}), fake_response()])
    client.chat("writer", [])
    assert sleeps == [client.settings.backoff_cap_s]   # a huge Retry-After never exceeds the cap


@pytest.mark.parametrize("headers, expected", [
    ({"retry-after": "2.5"}, 2.5), ({"retry-after-ms": "1500"}, 1.5),
    ({"retry-after": "Wed, 21 Oct 2026 07:28:00 GMT"}, None), ({}, None),
])
def test_retry_after_header_parsing(headers, expected):
    assert retry_after_s(status_error(429, **headers)) == expected


def test_worst_case_wait_is_bounded():
    # Every call fails: 5 retries, each wait <= 30 s, so one call gives up within 150 s.
    client, calls, sleeps = make_client([status_error(429, **{"retry-after": "999"})] * 20)
    with pytest.raises(FakeStatusError):
        client.chat("writer", [])
    s = client.settings
    assert len(calls) == s.max_retries + 1 and len(sleeps) == s.max_retries
    assert sum(sleeps) <= s.max_retries * s.backoff_cap_s


@pytest.mark.parametrize("exc, retry", [
    (FakeStatusError(429), True), (FakeStatusError(503), True),     # the R10 pair
    (FakeStatusError(502), True), (FakeStatusError(504), True),     # gateway blips
    (APIConnectionError("reset"), True),                            # dropped connection
    (APITimeoutError("300 s"), False),     # already waited minutes; retrying would break R11
    (FakeStatusError(400), False), (FakeStatusError(401), False), (FakeStatusError(404), False),
    (FakeStatusError(500), False), (ValueError("bug"), False),
])
def test_only_temporary_failures_are_retried(exc, retry):
    assert is_retryable(exc) is retry


def test_retries_are_logged_with_the_attempt(spec, store):  # noqa: F811
    # The pipeline stores how often Agnes was busy, so R10 is visible per round (R7: log everything).
    class BusyThenOk(FakeAgnesClient):
        def chat(self, role, messages):
            r = super().chat(role, messages)
            return r.model_copy(update={"retries": 2, "retry_wait_s": 3.25})
    res = run(spec, BusyThenOk([reply(GOOD_NUMBA)]), store, ["float32"])
    a = store.attempts(res.run_id)[0]
    assert (a["retries"], a["retry_wait_s"]) == (2, 3.25)


def test_old_databases_gain_the_retry_columns(tmp_path):
    import sqlite3
    path = tmp_path / "old.db"
    con = sqlite3.connect(path)   # an attempts table from before R10 logging existed
    con.execute("CREATE TABLE attempts (id INTEGER PRIMARY KEY, run_id INTEGER, round INTEGER, model TEXT, "
                "prompt TEXT, response TEXT, code TEXT, failure_type TEXT, error TEXT, gate_json TEXT, "
                "bench_json TEXT, prompt_tokens INTEGER, completion_tokens INTEGER, cost_usd REAL, created_at TEXT)")
    con.commit()
    con.close()
    s = Store(path)
    cols = {r["name"] for r in s.conn.execute("PRAGMA table_info(attempts)")}
    s.close()
    assert {"retries", "retry_wait_s"} <= cols


def test_rounds_tab_shows_when_agnes_was_busy(monkeypatch, tmp_path):
    from agneskernel import server
    from tests.test_server import isolated as _iso  # noqa: F401
    from tests.test_server import page, start_and_finish, use_fake
    monkeypatch.setenv("AGNES_DB_PATH", str(tmp_path / "ui.db"))
    monkeypatch.setattr(server, "default_benchmark", lambda threads=None: __import__(
        "tests.test_pipeline_offline", fromlist=["fake_bench"]).fake_bench(3.0))
    use_fake(monkeypatch, [reply(GOOD_NUMBA)])
    run_id = start_and_finish()
    with server.closing(server.open_store()) as st:
        st.conn.execute("UPDATE attempts SET retries = 3, retry_wait_s = 4.5 WHERE run_id = ?", (run_id,))
        st.conn.commit()
    html = server.run_page(page(f"/runs/{run_id}/page"), run_id).body.decode()
    assert "Agnes busy: retried 3× · waited 4.5 s" in html
