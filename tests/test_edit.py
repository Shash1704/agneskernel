"""Edit before approve: a reviewer's edited kernel is re-checked exactly like model code
(safety -> sandbox -> accuracy gate on FRESH hidden inputs -> benchmark) and only a verified,
faster edit becomes the kernel that approval applies to."""

import json

import pytest
from fastapi import HTTPException

from agneskernel import server
from agneskernel.fake_client import FakeAgnesClient
from agneskernel.pipeline import HUMAN_EDIT, check_human_edit
from agneskernel.server import EditIn, ReviewIn
from tests.test_pipeline_offline import BAD_IMPORT, fake_bench, reply, run, spec, store  # noqa: F401 (fixtures)
from tests.test_sandbox import GOOD_NUMBA, UNSTABLE_NUMBA
from tests.test_server import isolated, page, start_and_finish, use_fake  # noqa: F401 (autouse fixture)

# A reviewer cannot sneak in what the model may not do either.
USES_OS = "import os\n" + GOOD_NUMBA
# Same kernel, visibly edited (a comment), so it is a real change that still passes.
EDITED = GOOD_NUMBA.replace("import numpy as np", "import numpy as np  # reviewed by a person", 1)


@pytest.fixture
def awaiting(spec, store):  # noqa: F811
    res = run(spec, FakeAgnesClient([reply(GOOD_NUMBA)]), store, ["float32"], seed=7)
    assert res.status == "awaiting_review"
    return res.run_id


def test_passing_edit_becomes_the_kernel_to_approve(spec, store, awaiting):  # noqa: F811
    before = store.get_run(awaiting)["final_attempt_id"]
    res = check_human_edit(spec, store, awaiting, EDITED, benchmark=fake_bench(2.5))
    assert res.accepted and res.seed != 7                                 # fresh hidden inputs, not the run's
    run = store.get_run(awaiting)
    assert run["status"] == "awaiting_review" and run["final_attempt_id"] == res.attempt_id != before
    edit = store.attempts(awaiting)[-1]
    assert edit["model"] == HUMAN_EDIT and edit["round"] == 1 and edit["code"] == EDITED
    assert edit["cost_usd"] == 0 and json.loads(edit["bench_json"])["speedup"] == 2.5
    assert f"seed {res.seed}" in json.loads(edit["prompt"])[0]["content"]


@pytest.mark.parametrize("code, failure", [(UNSTABLE_NUMBA, "accuracy"), (USES_OS, "safety"),
                                           (BAD_IMPORT, "compile")])
def test_failing_edit_is_logged_but_changes_nothing(spec, store, awaiting, code, failure):  # noqa: F811
    before = store.get_run(awaiting)["final_attempt_id"]
    bench = fake_bench(2.5)
    res = check_human_edit(spec, store, awaiting, code, benchmark=bench)
    assert not res.accepted and res.eval.failure_type == failure
    assert bench.seen == []                                               # a failed edit is never timed
    run = store.get_run(awaiting)
    assert run["status"] == "awaiting_review" and run["final_attempt_id"] == before
    assert store.attempts(awaiting)[-1]["failure_type"] == failure


def test_slower_edit_is_not_accepted(spec, store, awaiting):  # noqa: F811
    res = check_human_edit(spec, store, awaiting, EDITED, benchmark=fake_bench(0.8))
    assert not res.accepted and res.eval.failure_type == "slower"


# --- through the server -----------------------------------------------------------------

@pytest.mark.parametrize("decision", ["approved", "rejected_by_reviewer"])
def test_an_edit_that_finishes_after_the_decision_changes_nothing(spec, store, awaiting, decision):  # noqa: F811
    """Checking an edit takes a minute. If the run is decided meanwhile (another tab), the decision and
    the kernel it was about must stand: an approved kernel has already been signed."""
    before = store.get_run(awaiting)["final_attempt_id"]

    def decided_meanwhile(*args):
        assert store.decide(awaiting, decision, before)
        return fake_bench(2.5)(*args)
    res = check_human_edit(spec, store, awaiting, EDITED, benchmark=decided_meanwhile)
    run = store.get_run(awaiting)
    assert (run["status"], run["final_attempt_id"]) == (decision, before)
    assert not res.accepted and "already" in res.eval.error
    assert store.attempts(awaiting)[-1]["code"] == EDITED                 # still logged


def test_approval_applies_only_to_the_kernel_the_reviewer_saw(monkeypatch):
    use_fake(monkeypatch, [reply(GOOD_NUMBA)])
    run_id = start_and_finish()
    seen = server.get_run(run_id)["final_attempt_id"]
    html = server.run_page(page(f"/runs/{run_id}/page"), run_id).body.decode()
    assert f"attempt: {seen}, note:" in html                              # the page says which kernel it shows
    monkeypatch.setattr(server, "default_benchmark", lambda threads: fake_bench(2.5))
    edit = server.edit_kernel(run_id, EditIn(code=EDITED))
    assert edit["accepted"] and edit["attempt_id"] != seen
    with pytest.raises(HTTPException) as e:                               # an old tab, still showing the first kernel
        server.review_run(run_id, ReviewIn(decision="approve", reviewer="R", attempt=seen))
    assert e.value.status_code == 409 and "reload" in e.value.detail.lower()
    assert server.get_run(run_id)["status"] == "awaiting_review"
    assert server.review_run(run_id, ReviewIn(decision="approve", reviewer="R",
                                              attempt=edit["attempt_id"]))["status"] == "approved"


def test_edit_then_approve_through_the_server(monkeypatch):
    use_fake(monkeypatch, [reply(GOOD_NUMBA)])
    run_id = start_and_finish()
    html = server.run_page(page(f"/runs/{run_id}/page"), run_id).body.decode()
    assert 'data-tab="edit"' in html and 'id="edit-code"' in html        # editor offered while awaiting review

    out = server.edit_kernel(run_id, EditIn(code=EDITED))
    assert out["accepted"] and out["speedup"] == 3.0
    d = server.get_run(run_id)
    assert d["final_attempt"]["model"] == HUMAN_EDIT and d["final_attempt"]["code"] == EDITED

    bad = server.edit_kernel(run_id, EditIn(code=UNSTABLE_NUMBA))
    assert not bad["accepted"] and bad["failure_type"] == "accuracy"
    assert server.get_run(run_id)["final_attempt"]["code"] == EDITED      # the failed edit did not replace it

    assert server.review_run(run_id, ReviewIn(decision="approve", reviewer="Test"))["status"] == "approved"
    with pytest.raises(HTTPException) as e:                              # decided runs cannot be edited
        server.edit_kernel(run_id, EditIn(code=EDITED))
    assert e.value.status_code == 409
    html = server.run_page(page(f"/runs/{run_id}/page"), run_id).body.decode()
    assert 'id="edit-code"' not in html and "Edited by a person" in html


def test_edit_is_refused_while_another_job_runs(monkeypatch):
    use_fake(monkeypatch, [reply(GOOD_NUMBA)])
    run_id = start_and_finish()
    assert server._run_lock.acquire(blocking=False)
    try:
        with pytest.raises(HTTPException) as e:
            server.edit_kernel(run_id, EditIn(code=EDITED))
        assert e.value.status_code == 409 and "Try again" in e.value.detail
    finally:
        server._run_lock.release()
