"""Milestone 5: replay/export (offline demo backup) and friendly error messages."""

import json
from contextlib import closing

import pytest

from agneskernel import cli
from agneskernel.agnes_client import explain_api_error
from agneskernel.fake_client import FakeAgnesClient
from agneskernel.pipeline import run_pipeline
from agneskernel.store import Store
from tests.test_pipeline_offline import BAD_IMPORT, fake_bench, reply
from tests.test_sandbox import GOOD_NUMBA


def flat(capsys) -> str:
    """Captured stdout with line wraps undone (rich wraps at the test terminal's width)."""
    return " ".join(capsys.readouterr().out.split())


@pytest.fixture
def db(tmp_path, monkeypatch):
    """Temp DB, small shapes, fake benchmark, and an API client that must never be built."""
    path = tmp_path / "runs.db"
    monkeypatch.setenv("AGNES_DB_PATH", str(path))
    real_load = cli.load_spec
    monkeypatch.setattr(cli, "load_spec",
                        lambda name: real_load(name).model_copy(update={"shapes": [[1, 7], [16, 33]]}))
    monkeypatch.setattr(cli, "default_benchmark", lambda threads=None: fake_bench(2.0))

    def no_network(*a, **k):
        raise AssertionError("replay must not create an API client")
    monkeypatch.setattr(cli, "AgnesClient", no_network)
    return path


def record_run(path, replies) -> int:
    """Record a run the normal way (with a fake model) into the temp DB."""
    spec = cli.load_spec("softmax")
    with closing(Store(path)) as store:
        return run_pipeline(spec, FakeAgnesClient(replies), store, ["float32"], seed=42,
                            benchmark=fake_bench(2.0)).run_id


def test_replay_from_db_matches_recording(db, capsys):
    run_id = record_run(db, [reply(BAD_IMPORT), reply(GOOD_NUMBA)])
    assert cli.main(["replay", str(run_id)]) == 0
    out = flat(capsys)
    assert "REPLAY" in out and "No API calls" in out
    assert "Replay matches the recorded run" in out and "compile -> verified" in out
    assert "replay:fake:" in out          # replayed attempts are labelled
    assert len(Store(db).list_runs()) == 1  # a replay does not add a run to the log


@pytest.mark.parametrize("recorded, expect", [
    ("timeout", "Same decisions as the recorded run"),      # refused then and now, by another check
    (None, "Replay differs from the recorded run"),         # accepted then, refused now: say so plainly
])
def test_replay_tells_a_moved_check_from_a_changed_decision(db, capsys, recorded, expect):
    run_id = record_run(db, [reply(BAD_IMPORT), reply(GOOD_NUMBA)])
    with closing(Store(db)) as store:
        store.conn.execute("UPDATE attempts SET failure_type = ? WHERE run_id = ? AND round = 0", (recorded, run_id))
        store.conn.commit()
    assert cli.main(["replay", str(run_id)]) == 0
    out = flat(capsys)
    assert expect in out and ("attempt 1: timeout, now compile" in out) == (recorded is not None)


def test_export_then_replay_file_without_key(db, tmp_path, monkeypatch, capsys):
    run_id = record_run(db, [reply(GOOD_NUMBA)])
    out_file = tmp_path / "demo" / f"run_{run_id}.json"
    assert cli.main(["export", str(run_id), "-o", str(out_file)]) == 0
    data = json.loads(out_file.read_text())
    assert data["format"] == "agneskernel-run/1" and len(data["attempts"]) == 1
    from pathlib import Path
    assert str(Path.home()) not in out_file.read_text()  # exports are shared: no local paths

    monkeypatch.setenv("AGNES_API_KEY", "")
    monkeypatch.setenv("AGNES_DB_PATH", str(tmp_path / "empty.db"))  # file alone is enough
    assert cli.main(["replay", str(out_file)]) == 0
    assert "Replay matches the recorded run" in flat(capsys)


def test_replay_bad_inputs_are_friendly(db, tmp_path, capsys):
    assert cli.main(["replay", "999"]) == 2
    assert "Run #999 is not in" in flat(capsys)
    bogus = tmp_path / "x.json"
    bogus.write_text("{}")
    assert cli.main(["replay", str(bogus)]) == 2
    assert "not an AgnesKernel run export" in flat(capsys)
    assert cli.main(["run", "nope"]) == 2
    assert "Available operators:" in (out := flat(capsys)) and "softmax" in out


def test_ctrl_c_closes_the_run(db, monkeypatch):
    monkeypatch.setattr(cli, "AgnesClient", lambda settings: FakeAgnesClient([]))

    def interrupted(*a, **k):
        raise KeyboardInterrupt
    monkeypatch.setattr(cli, "_drive", interrupted)
    assert cli.main(["run", "softmax"]) == 130
    run = Store(db).list_runs()[0]
    assert run["status"] == "error" and "Ctrl-C" in run["error"]


def test_server_restart_closes_stale_runs(tmp_path):
    s = Store(tmp_path / "s.db")
    a = s.create_run("softmax", 1, ["float32"], status="running")
    b = s.create_run("softmax", 2, ["float32"], status="queued")
    c = s.create_run("softmax", 3, ["float32"], status="running")
    s.finish_run(c, "awaiting_review")
    assert s.mark_interrupted("server stopped") == 2
    assert [s.get_run(i)["status"] for i in (a, b, c)] == ["error", "error", "awaiting_review"]


class StatusErr(Exception):
    def __init__(self, code):
        super().__init__(f"HTTP {code}")
        self.status_code = code


class APIConnectionError(Exception):
    pass


class APITimeoutError(Exception):
    pass


@pytest.mark.parametrize("exc, expected", [
    (StatusErr(401), "rejected the API key"),
    (StatusErr(404), "model name or base URL is wrong"),
    (StatusErr(429), "rate limit"),
    (StatusErr(503), "server error"),
    (APIConnectionError("boom"), "Could not reach Agnes"),
    (APITimeoutError("slow"), "did not answer in time"),
])
def test_api_errors_are_explained(exc, expected):
    msg = explain_api_error(exc)
    assert expected in msg
    if not isinstance(exc, StatusErr) or exc.status_code in (429, 503):
        assert "replay" in msg  # points at the offline fallback when the network is the problem
