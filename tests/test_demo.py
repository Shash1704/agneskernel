"""The demo database is complete and clean, and demoing never touches the real data."""

import hashlib
import json
import sqlite3
from pathlib import Path

import pytest

from agneskernel import demo
from agneskernel.registry import discover
from agneskernel.store import Store

REPO = Path(__file__).parent.parent
EXPORTS = sorted((REPO / "demo").glob("run_*.json"))
digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()


def test_committed_demo_db_has_a_good_run_per_operator_and_a_repaired_one():
    runs = {}
    before = digest(demo.DEMO_DB)
    db = sqlite3.connect(f"file:{demo.DEMO_DB}?mode=ro", uri=True)   # read-only: never alter the committed file
    for run_id, op, status in db.execute("SELECT id, operator, status FROM runs"):
        rounds, = db.execute("SELECT MAX(round) FROM attempts WHERE run_id = ?", (run_id,)).fetchone()
        runs[run_id] = (op, status, rounds)
    db.close()
    assert set(runs) == {int(e.stem.split("_")[1]) for e in EXPORTS}      # rebuild it after an export
    approved = {op for op, status, _ in runs.values() if status == "approved"}
    signed = {f.name for f in (demo.DEMO_DB.parents[1] / "kernels" / "approved").iterdir() if f.is_dir()}
    assert approved == signed <= set(discover()[0])
    assert signed >= {"softmax", "spmm_csr", "stencil5", "layernorm", "gelu", "rmsnorm", "filter3x3"}
    assert any(rounds >= 1 for _, _, rounds in runs.values())
    assert any(status == "awaiting_review" for _, status, _ in runs.values())   # something to approve live
    assert digest(demo.DEMO_DB) == before
    raw = demo.DEMO_DB.read_bytes()
    assert b"/Users/" not in raw and b"PRIVATE KEY" not in raw


def test_a_key_in_an_export_is_refused_and_the_old_file_kept(tmp_path, monkeypatch):
    secret = "sk-test-demo-db-must-refuse-this-0123456789"
    monkeypatch.setenv("AGNES_API_KEY", secret)
    data = json.loads(EXPORTS[0].read_text())
    data["attempts"][0]["error"] = f"401 for {secret}"
    bad, out = tmp_path / "run_1.json", tmp_path / "demo.db"
    bad.write_text(json.dumps(data))
    out.write_text("old")
    with pytest.raises(ValueError, match="looks like an API key"):
        demo.build_demo_db([bad], out)
    assert out.read_text() == "old"


def test_prepare_works_on_copies_and_starts_fresh(tmp_path, monkeypatch):
    monkeypatch.setenv("AGNES_APPROVED_DIR", str(REPO / "kernels" / "approved"))
    env = demo.prepare(tmp_path / "scratch")
    copy = Path(env["AGNES_DB_PATH"])
    real = digest(demo.DEMO_DB)
    with_change = Store(copy)
    with_change.conn.execute("DELETE FROM runs")
    with_change.conn.commit()
    with_change.close()
    assert digest(demo.DEMO_DB) == real
    kernel = Path(env["AGNES_APPROVED_DIR"]) / "softmax" / "float32" / "kernel.py"
    assert kernel.read_bytes() == (REPO / "kernels/approved/softmax/float32/kernel.py").read_bytes()
    assert not kernel.is_relative_to(REPO / "kernels")
    demo.prepare(tmp_path / "scratch")                    # the next start forgets the last demo
    s = Store(copy)
    assert len(s.list_runs()) == len(EXPORTS)
    s.close()
