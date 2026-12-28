"""The /lab page: each ready-made break is stopped by the check it is meant for, the alert never shows a
speed for a failed kernel, repairs go through the same checks, and nothing is stored."""

import json

import pytest
from fastapi import HTTPException

from agneskernel import lab, server
from agneskernel.agnes_client import AgnesConfigError
from agneskernel.bench import run_benchmark
from agneskernel.fake_client import FakeAgnesClient
from agneskernel.pipeline import CandidateEval
from agneskernel.server import LabCheck, LabRepair
from agneskernel.spec import load_spec
from tests.test_pipeline_offline import reply
from tests.test_server import SECRET, isolated, page, use_fake  # noqa: F401 (autouse fixture)

EXPECTED = {"wrong_number": 2, "outside_memory": 3, "cheat_when_timed": 4, "touch_computer": 0, "overflow": 2,
            "rounded_constant": 2, "reuse_answer": 4, "no_root": 2,
            "flipped_weights": 2, "wrong_edge": 2}
SMALL = {"stencil5": [[3, 3], [64, 65]], "softmax": [[1, 7], [16, 33]], "gelu": [[1, 7], [16, 33]], "pairdist": None,
         "filter3x3": [[3, 3], [16, 33]]}
BAD = lab.BREAKS[0].apply(lab.good_code("stencil5"))
GOOD = lab.good_code("stencil5")


@pytest.fixture(autouse=True)
def fresh_memory(monkeypatch):
    monkeypatch.setattr(server, "_lab", lab.Memory())
    monkeypatch.setattr(server, "load_spec", lambda name: _small(load_spec(name)))


def _small(spec):
    shapes = SMALL.get(spec.name)
    return spec.model_copy(update={"shapes": shapes}) if shapes else spec


def quick(code, spec, dtypes, seed):
    return run_benchmark(code, spec, dtypes, seed, warmup=2, with_single_thread=False)


def test_every_break_has_an_expected_check():
    assert {b.id for b in lab.BREAKS} == set(EXPECTED)


@pytest.mark.parametrize("b", lab.BREAKS, ids=lambda b: b.id)
def test_break_is_stopped_where_it_should_be(b):
    code = b.apply(lab.good_code(b.operator))
    ev, seed = lab.check(code, _small(load_spec(b.operator)), quick, 60)
    v = lab.verdict(ev, seed)
    assert not v["passed"] and lab.stopped_at(ev) == EXPECTED[b.id], v["error"]
    assert [s["state"] for s in v["steps"]].index("stop") == EXPECTED[b.id]
    assert "speedup" not in v and v["say"] and v["title"]
    json.dumps(v, allow_nan=False)      # the overflow break produces NaN


def test_break_that_no_longer_fits_the_good_kernel_is_an_error():
    with pytest.raises(ValueError, match="exactly once"):
        lab.BREAKS[0].apply("def kernel(u):\n    return u\n")


def test_the_damaged_lines_are_marked():
    k = lab.page_data()["stencil5"]
    for b in k["breaks"]:
        marked = [b["code"].splitlines()[n - 1] for n in b["marks"]]
        # Taking the marked lines out leaves only lines of the good kernel, so nothing damaged goes unmarked.
        rest = [ln for i, ln in enumerate(b["code"].splitlines(), 1) if i not in b["marks"]]
        assert marked and all(ln in k["code"].splitlines() for ln in rest if ln.strip()), b["label"]
        assert any(ln not in k["code"].splitlines() for ln in marked), b["label"]


def test_progress_follows_the_real_work(monkeypatch):
    """The steps on the page are what the server is doing, in order, and end when it ends."""
    seen = []
    monkeypatch.setattr(server, "_phase", lambda name: seen.append(name))
    use_fake(monkeypatch, [reply(GOOD)])
    first = server.lab_check(LabCheck(operator="stencil5", code=BAD))
    assert seen == ["testing", ""]                                  # wrong answers: never timed
    seen.clear()
    assert server.lab_repair(LabRepair(check_id=first["check_id"]))["passed"]
    assert seen == ["writing", "testing", "timing", ""]
    assert server.lab_progress() == {"phase": ""}


def test_nan_and_infinity_are_shown_as_text():
    assert (lab._number(float("nan")), lab._number(float("inf")), lab._number(None)) == ("NaN", "inf", None)


def test_failure_in_the_benchmark_counts_as_the_speed_step():
    from agneskernel.gate import evaluate
    gate = evaluate([])
    assert lab.stopped_at(CandidateEval(passed=False, failure_type="runtime", error="x", gate=gate)) == 4
    assert lab.stopped_at(CandidateEval(passed=False, failure_type="runtime", error="x")) == 1


def test_page_offers_every_example_kernel_and_never_the_key():
    html = server.lab_page(page("/lab")).body.decode()
    assert SECRET not in html
    for op in lab.operators():
        assert f'<option value="{op}">' in html


def test_check_shows_the_fix_and_stores_nothing():
    v = server.lab_check(LabCheck(operator="stencil5", code=BAD))
    assert v["failure_type"] == "accuracy"
    changed = [(r["kind"], r["text"].strip()[:14]) for r in v["fix"] if r["kind"] in ("del", "add")]
    assert changed == [("del", "out[i, j] = 0."), ("add", "out[i, j] = 0.")] and len(v["fix"]) < 10
    assert server.list_runs() == []


def test_good_kernel_passes_with_its_speed_and_needs_no_fix():
    v = server.lab_check(LabCheck(operator="stencil5", code=GOOD))
    assert v["passed"] and v["speedup"] == 3.0 and v["fix"] == []
    with pytest.raises(HTTPException) as e:
        server.lab_repair(LabRepair(check_id=v["check_id"]))
    assert e.value.status_code == 409


def test_page_never_inserts_code_as_html():
    html = server.lab_page(page("/lab")).body.decode()
    assert "innerHTML" not in html and "insertAdjacentHTML" not in html


def test_changed_lines_marks_gaps_and_handles_no_change():
    old = "\n".join("abcdefghijkl")
    rows = lab.changed_lines(old, old.replace("b", "B").replace("k", "K"))
    assert [r["kind"] for r in rows].count("gap") == 1
    assert [(r["no"], r["text"]) for r in rows if r["kind"] == "add"] == [(2, "B"), (11, "K")]
    assert lab.changed_lines(old, old + "\n") == []


def test_agnes_repair_is_checked_again(monkeypatch):
    client = FakeAgnesClient([reply(BAD), reply(GOOD)])
    monkeypatch.setattr(server, "client_factory", lambda: client)
    first = server.lab_check(LabCheck(operator="stencil5", code=BAD))
    one = server.lab_repair(LabRepair(check_id=first["check_id"]))
    assert not one["passed"] and one["round"] == 1 and "speedup" not in one      # a bad repair is refused too
    two = server.lab_repair(LabRepair(check_id=one["check_id"]))
    assert two["passed"] and two["round"] == 2 and two["code"].strip() == GOOD.strip()
    assert two["seed"] != one["seed"] and any(r["kind"] == "add" for r in two["diff"])
    role, messages = client.calls[0]
    prompt = messages[-1]["content"]
    assert role == "repair" and "0.2 * (" in prompt and "Failure type: accuracy" in prompt
    assert server.list_runs() == []


def test_reply_without_code_keeps_the_kernel_and_counts_as_a_try(monkeypatch):
    use_fake(monkeypatch, ["no code here"])
    first = server.lab_check(LabCheck(operator="stencil5", code=BAD))
    r = server.lab_repair(LabRepair(check_id=first["check_id"]))
    assert r["code"] is None and r["diff"] == [] and r["round"] == 1 and r["failure_type"] == "syntax"
    assert server._lab.get(r["check_id"]).code == BAD


def test_repair_limits_and_unknown_checks(monkeypatch):
    use_fake(monkeypatch, [])
    ev = CandidateEval(passed=False, failure_type="accuracy", error="wrong")
    key = server._lab.add(lab.Entry("stencil5", BAD, ev, round=server.get_settings().max_repair_rounds))
    for check_id, status in ((key, 409), ("nope", 404)):
        with pytest.raises(HTTPException) as e:
            server.lab_repair(LabRepair(check_id=check_id))
        assert e.value.status_code == status
    with pytest.raises(HTTPException) as e:
        server.lab_check(LabCheck(operator="../../secrets", code="x"))
    assert e.value.status_code == 404


def _no_key():
    raise AgnesConfigError("AGNES_API_KEY is not set")


def _offline():
    class Offline:
        def chat(self, role, messages):
            raise ConnectionError(f"could not connect with {SECRET}")
    return Offline()


@pytest.mark.parametrize("factory, status", [(_no_key, 503), (_offline, 502)])
def test_no_key_or_no_internet_is_explained_and_frees_the_lock(monkeypatch, factory, status):
    monkeypatch.setattr(server, "client_factory", factory)
    key = server._lab.add(lab.Entry("stencil5", BAD, CandidateEval(passed=False, failure_type="accuracy", error="w")))
    with pytest.raises(HTTPException) as e:
        server.lab_repair(LabRepair(check_id=key))
    assert e.value.status_code == status and SECRET not in e.value.detail
    assert not server._run_lock.locked()


def test_only_one_check_at_a_time():
    with server._run_lock, pytest.raises(HTTPException) as e:
        server.lab_check(LabCheck(operator="stencil5", code=GOOD))
    assert e.value.status_code == 409


def test_memory_forgets_the_oldest():
    m = lab.Memory(size=2)
    keys = [m.add(lab.Entry("stencil5", str(i), CandidateEval(passed=True))) for i in range(3)]
    assert m.get(keys[0]) is None and m.get(keys[2]).code == "2"


def test_other_machines_cannot_check_or_repair():
    from agneskernel.fleet.coordinator import LanGuard
    for path in ("/lab/check", "/lab/repair"):
        scope = {"method": "POST", "path": path, "headers": [], "client": ("192.168.1.9", 5000)}
        assert LanGuard.problem(scope)[0] == 403


def test_recording_is_saved_and_only_shown_for_the_same_code(tmp_path, monkeypatch):
    from tests.test_pipeline_offline import fake_bench
    monkeypatch.setattr(lab, "operators", lambda: ["stencil5"])
    monkeypatch.setattr(lab, "load_spec", lambda name: _small(load_spec(name)))
    path = tmp_path / "lab.json"
    lab.record(fake_bench(3.0), 60, path=path)
    k = lab.recorded_page(path)["kernels"]["stencil5"]
    assert k["recorded"]["passed"] and k["recorded"]["fix"] == []
    wrong = next(b["recorded"] for b in k["breaks"] if b["label"] == "Wrong number")
    assert wrong["failure_type"] == "accuracy" and wrong["fix"]
    monkeypatch.setattr(lab, "good_code", lambda op: GOOD + "# changed\n")
    assert lab.recorded_page(path) is None and lab.recorded_page(tmp_path / "none.json") is None


def test_committed_recording_fits_todays_code_and_checks(monkeypatch):
    """Fails when a kernel, a break or its text changed: run `cli lab-record`, then `cli snapshot`."""
    from agneskernel.results import RESULTS_DIR
    monkeypatch.setenv("AGNES_RESULTS_DIR", str(RESULTS_DIR))      # read only
    data = lab.recorded_page()
    assert data is not None
    text = lab.record_path().read_text()
    assert "/Users/" not in text and "sk-" not in text
    for op, k in data["kernels"].items():
        assert k["recorded"]["passed"] and k["recorded"]["speedup"] > 1
        for b, spec in zip(k["breaks"], [x for x in lab.BREAKS if x.operator == op], strict=True):
            states = [s["state"] for s in b["recorded"]["steps"]]
            assert states.index("stop") == EXPECTED[spec.id] and "speedup" not in b["recorded"]
