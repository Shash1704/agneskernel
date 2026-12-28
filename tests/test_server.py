"""Server tests without network: fake Agnes client, fake benchmark, temp database.

FastAPI's TestClient needs the `httpx` package, which is not in our stack, so these tests
call the route functions directly and render the HTML pages with a minimal request.
"""

import json

import pytest
from fastapi import BackgroundTasks, HTTPException
from starlette.requests import Request

from agneskernel import server
from agneskernel.fake_client import FakeAgnesClient
from agneskernel.server import ReviewIn, StartRun
from tests.test_pipeline_offline import BAD_IMPORT, fake_bench, reply
from tests.test_sandbox import GOOD_NUMBA

SECRET = "sk-test-must-never-reach-the-browser"


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("AGNES_DB_PATH", str(tmp_path / "server.db"))
    monkeypatch.setenv("AGNES_API_KEY", SECRET)
    monkeypatch.setattr(server, "default_benchmark", lambda threads=None: fake_bench(3.0))
    # Small shapes keep the sandbox step fast.
    real_load = server.load_spec
    monkeypatch.setattr(server, "load_spec",
                        lambda name: real_load(name).model_copy(update={"shapes": [[1, 7], [16, 33]]}))


def use_fake(monkeypatch, replies):
    monkeypatch.setattr(server, "client_factory", lambda: FakeAgnesClient(replies))


def start_and_finish(dtype="float32") -> int:
    bg = BackgroundTasks()
    out = server.start_run(StartRun(operator="softmax", dtype=dtype), bg)
    assert out["status"] == "queued"
    for task in bg.tasks:  # what FastAPI does after sending the 202 response
        task.func(*task.args, **task.kwargs)
    return out["run_id"]


def page(path: str) -> Request:
    return Request({"type": "http", "method": "GET", "path": path, "headers": [], "query_string": b""})


def test_run_repaired_then_approved(monkeypatch):
    use_fake(monkeypatch, [reply(BAD_IMPORT), reply(GOOD_NUMBA)])
    run_id = start_and_finish()

    d = server.get_run(run_id)
    assert d["status"] == "awaiting_review" and d["dtypes"] == ["float32"]
    assert [a["failure_type"] for a in d["attempts"]] == ["compile", None]
    assert d["final_attempt"]["bench"]["speedup"] == 3.0
    assert d["totals"]["prompt_tokens"] == 200

    assert server.review_run(run_id, ReviewIn(decision="approve", note="ok", reviewer="Test"))["status"] == "approved"
    with pytest.raises(HTTPException) as e:
        server.review_run(run_id, ReviewIn(decision="reject"))
    assert e.value.status_code == 409
    assert server.get_run(run_id)["reviews"][0]["note"] == "ok"


def test_rejected_run_cannot_be_approved(monkeypatch):
    use_fake(monkeypatch, [reply(BAD_IMPORT)] * 4)
    run_id = start_and_finish()
    assert server.get_run(run_id)["status"] == "rejected"
    with pytest.raises(HTTPException) as e:
        server.review_run(run_id, ReviewIn(decision="approve"))
    assert e.value.status_code == 409


def test_missing_key_marks_run_as_error(monkeypatch):
    monkeypatch.setenv("AGNES_API_KEY", "")
    monkeypatch.setattr(server, "client_factory", lambda: server.AgnesClient(server.get_settings()))
    run_id = start_and_finish()
    d = server.get_run(run_id)
    assert d["status"] == "error" and "AGNES_API_KEY" in d["error"]


def test_unknown_operator_and_run_are_404():
    with pytest.raises(HTTPException) as e:
        server.start_run(StartRun(operator="nope"), BackgroundTasks())
    assert e.value.status_code == 404
    with pytest.raises(HTTPException) as e:
        server.get_run(999)
    assert e.value.status_code == 404


def test_pages_render_and_never_contain_the_key(monkeypatch):
    use_fake(monkeypatch, [reply(BAD_IMPORT), reply(GOOD_NUMBA)])
    run_id = start_and_finish()

    html = server.run_page(page(f"/runs/{run_id}/page"), run_id).body.decode()
    for expected in ("Verified within tolerance", "3.00×", "Approve", 'class="diff"',
                     "reference (NumPy)", "cgutils", "Human review"):
        assert expected in html, expected
    assert "proven" not in html.lower()

    index = server.dashboard(page("/dashboard")).body.decode()
    assert f"/runs/{run_id}/page" in index and "awaiting review" in index

    front = server.home_page(page("/")).body.decode()
    for text in (html, index, front, json.dumps(server.get_run(run_id)), json.dumps(server.list_runs())):
        assert SECRET not in text


def test_unbenchmarked_run_cannot_be_approved_but_can_be_rejected(monkeypatch):
    # Simulates runs recorded before Milestone 4: verified, but no bench_json.
    use_fake(monkeypatch, [reply(GOOD_NUMBA)])
    monkeypatch.setattr(server, "default_benchmark", lambda threads=None: None)
    monkeypatch.setattr(server, "run_pipeline", _pipeline_without_bench)
    run_id = start_and_finish()
    assert server.get_run(run_id)["status"] == "awaiting_review"
    html = server.run_page(page(f"/runs/{run_id}/page"), run_id).body.decode()
    assert "cannot be approved" in html and 'data-decision="approve"' not in html
    with pytest.raises(HTTPException) as e:
        server.review_run(run_id, ReviewIn(decision="approve"))
    assert e.value.status_code == 409 and "benchmark" in e.value.detail
    assert server.review_run(run_id, ReviewIn(decision="reject"))["status"] == "rejected_by_reviewer"


def _pipeline_without_bench(spec, client, store, dtypes, **kw):
    """A pipeline whose benchmark step is skipped, like the pre-benchmark runs in the DB."""
    import agneskernel.pipeline as p
    from agneskernel.pipeline import run_pipeline
    real_apply = p.apply_benchmark
    p.apply_benchmark = lambda ev, bench: ev
    try:
        kw["benchmark"] = lambda *a: None
        return run_pipeline(spec, client, store, dtypes, **kw)
    finally:
        p.apply_benchmark = real_apply


def test_page_shows_single_thread_speedup(monkeypatch):
    from agneskernel.bench import BenchResult

    def bench_with_single(*args):
        main = fake_bench(3.0)(*args)
        main.single_thread = fake_bench(0.9)(*args).model_copy(update={"threads": 1})
        return main

    monkeypatch.setattr(server, "default_benchmark", lambda threads=None: bench_with_single)
    use_fake(monkeypatch, [reply(GOOD_NUMBA)])
    run_id = start_and_finish()
    html = server.run_page(page(f"/runs/{run_id}/page"), run_id).body.decode()
    assert "speedup, 1 thr" in html and "0.90×" in html and "1 thread:" in html
    assert isinstance(BenchResult.model_validate(server.get_run(run_id)["final_attempt"]["bench"]).single_thread,
                      BenchResult)


def test_error_tracebacks_hide_local_paths(monkeypatch):
    crashing = "import numpy as np\n\ndef kernel(x):\n    raise ValueError('boom')\n"
    use_fake(monkeypatch, [reply(crashing), reply(GOOD_NUMBA)])
    run_id = start_and_finish()
    html = server.run_page(page(f"/runs/{run_id}/page"), run_id).body.decode()
    assert "ValueError: boom" in html and "&lt;sandbox&gt;/candidate.py" in html
    assert "agneskernel_" not in html  # sandbox temp-dir names are scrubbed for display


def test_featured_run_prefers_reviewable_runs():
    runs = [{"id": 3, "status": "rejected", "speedup": None},
            {"id": 2, "status": "awaiting_review", "speedup": None},     # no benchmark: cannot be approved
            {"id": 1, "status": "awaiting_review", "speedup": 2.0}]
    assert server.featured_run_id(runs) == 1
    assert server.featured_run_id(runs[:2]) == 3          # nothing reviewable -> newest run
    assert server.featured_run_id([]) is None
    newer = {"id": 4, "status": "approved", "speedup": 3.0}
    assert server.featured_run_id([newer, *runs]) == 4     # an old undecided run does not hide a newer finished one


def test_dashboard_is_the_featured_run(monkeypatch):
    empty = server.dashboard(page("/dashboard")).body.decode()
    assert "No runs yet" in empty and 'id="start-btn"' in empty        # first visit: start a run

    use_fake(monkeypatch, [reply(GOOD_NUMBA)])
    run_id = start_and_finish()
    html = server.dashboard(page("/dashboard")).body.decode()
    assert f"Run #{run_id} · softmax" in html and 'class="cell"' in html   # heat map on the dashboard
    assert 'href="#runs"' in html and 'id="run-pick"' in html and 'id="start-btn"' in html


def test_summary_puts_the_three_checks_and_the_decision_up_front(monkeypatch):
    use_fake(monkeypatch, [reply(GOOD_NUMBA)])
    run_id = start_and_finish()
    html = server.run_page(page(f"/runs/{run_id}/page"), run_id).body.decode()
    summary = html.split('data-view="overview"')[1].split('data-view="code"')[0]
    for expected in ('<div class="step">Accuracy<b>✓</b>', '<div class="step">Speed<b>✓</b>',
                     '<div class="step">Human review<b>3</b>',
                     'data-decision="approve"', 'data-decision="reject"', 'class="cell"'):
        assert expected in summary, expected                       # no tab-hopping to approve
    nav = html.split('aria-label="Sections"')[1].split("</nav>")[0]
    # Summary, Code, Rounds, Details, All runs, How it works. The other pages are in the main menu.
    assert nav.count("<a ") == 6
    assert 'href="/dashboard#start"' in html and "New run" in html


def test_a_run_benchmarked_before_m13_still_shows_as_faster(monkeypatch):
    """Old bench_json rows have no "significant" key at all; the page must treat that as a
    legacy run (no CI yet), not as "not significant"."""
    use_fake(monkeypatch, [reply(GOOD_NUMBA)])
    run_id = start_and_finish()
    with server.closing(server.open_store()) as store:
        final = store.get_run(run_id)["final_attempt_id"]
        bench = json.loads(store.conn.execute("SELECT bench_json FROM attempts WHERE id = ?", (final,)).fetchone()[0])
        for key in ("significant", "speedup_ci95", "mann_whitney_p", "large_speedup", "suspicious"):
            bench.pop(key, None)
        store.conn.execute("UPDATE attempts SET bench_json = ? WHERE id = ?", (json.dumps(bench), final))
        store.conn.commit()
    html = server.run_page(page(f"/runs/{run_id}/page"), run_id).body.decode()
    assert "not significant" not in html and "Benchmarked before confidence intervals were added" in html
