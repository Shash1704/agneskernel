"""SQLite run log: every run, every attempt (including failures), and human reviews.

Why log failures too: the repair story ("attempt 1 failed to compile, attempt 2 was
verified within tolerance") is the demo, and `replay` (Milestone 5) rebuilds a run from
these rows without calling the API.

Plain `sqlite3`, one file, no ORM. Small additions beyond the spec'd columns:
runs.dtypes (needed to replay a run), runs.error (why a run stopped, e.g. API down), and
attempts.finish_reason / reasoning_tokens (to spot replies cut off at the token limit).
"""

from __future__ import annotations

import json
import os
import platform
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from agneskernel.redact import redact, storable
from agneskernel.types import ResultRow

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    operator TEXT NOT NULL,
    created_at TEXT NOT NULL,
    seed INTEGER NOT NULL,
    machine_info_json TEXT NOT NULL,
    status TEXT NOT NULL,
    final_attempt_id INTEGER,
    dtypes TEXT NOT NULL,
    error TEXT,
    finished_at TEXT,
    notes TEXT
);
CREATE TABLE IF NOT EXISTS attempts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id INTEGER NOT NULL REFERENCES runs(id),
    round INTEGER NOT NULL,
    model TEXT NOT NULL,
    prompt TEXT NOT NULL,
    response TEXT NOT NULL,
    code TEXT,
    failure_type TEXT,
    error TEXT,
    gate_json TEXT,
    bench_json TEXT,
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    cost_usd REAL NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    finish_reason TEXT,
    reasoning_tokens INTEGER NOT NULL DEFAULT 0,
    retries INTEGER NOT NULL DEFAULT 0,
    retry_wait_s REAL NOT NULL DEFAULT 0,
    author TEXT NOT NULL DEFAULT '',
    candidate INTEGER NOT NULL DEFAULT 0,
    base_id INTEGER,
    kind TEXT NOT NULL DEFAULT '',
    memory_json TEXT
);
CREATE TABLE IF NOT EXISTS repairs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id INTEGER NOT NULL,
    from_attempt INTEGER NOT NULL UNIQUE,
    to_attempt INTEGER NOT NULL,
    operator TEXT NOT NULL,
    failure_type TEXT NOT NULL,
    error TEXT NOT NULL,
    residual TEXT NOT NULL,
    diff TEXT NOT NULL,
    outcome TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS reviews (
    run_id INTEGER NOT NULL REFERENCES runs(id),
    decision TEXT NOT NULL CHECK (decision IN ('approve', 'reject')),
    reviewer TEXT,
    note TEXT,
    created_at TEXT NOT NULL
);
"""


EXPORT_FORMAT = "agneskernel-run/1"


def load_export(path: str | Path) -> dict:
    data = json.loads(Path(path).read_text())
    if data.get("format") != EXPORT_FORMAT:
        raise ValueError(f"{path} is not an AgnesKernel run export (expected format {EXPORT_FORMAT}).")
    return data


class AttemptRecord(BaseModel):
    round: int
    model: str
    prompt: str            # JSON-encoded chat messages
    response: str
    code: str | None
    failure_type: str | None
    error: str
    gate_json: str | None = None
    bench_json: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    finish_reason: str | None = None
    reasoning_tokens: int = 0
    retries: int = 0              # API calls retried after 429/503/... before this reply (R10)
    retry_wait_s: float = 0.0     # total seconds spent backing off
    author: str = ""              # for a human edit: the reviewer's name, as typed (M14 certificates)
    # M16. Attempts recorded before it are candidate 0 with no base, kind or memory.
    candidate: int = 0            # 0..N-1 within the round (best-of-N)
    base_id: int | None = None    # the failed attempt this one repairs
    kind: str = ""                # write | repair | speed (correct but slow: make it faster)
    memory_json: str | None = None  # past repairs shown in the prompt: [{id, run_id, operator, ...}]


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def machine_info() -> dict[str, Any]:
    """What a judge needs to interpret timings: CPU, cores, OS, library versions."""
    import numba
    import numpy

    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
        "numpy": numpy.__version__,
        "numba": numba.__version__,
    }


class Store:
    def __init__(self, path: str | Path) -> None:
        self.path = str(path)
        # check_same_thread=False: the FastAPI server (Milestone 4) writes from a background thread.
        self.conn = sqlite3.connect(self.path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)
        self._migrate()

    def _migrate(self) -> None:
        """Add columns introduced after a DB file was first created (keeps old runs)."""
        have = {r["name"] for r in self.conn.execute("PRAGMA table_info(attempts)")}
        for col, ddl in (("finish_reason", "TEXT"), ("reasoning_tokens", "INTEGER NOT NULL DEFAULT 0"),
                         ("retries", "INTEGER NOT NULL DEFAULT 0"), ("retry_wait_s", "REAL NOT NULL DEFAULT 0"),
                         ("author", "TEXT NOT NULL DEFAULT ''"), ("candidate", "INTEGER NOT NULL DEFAULT 0"),
                         ("base_id", "INTEGER"), ("kind", "TEXT NOT NULL DEFAULT ''"), ("memory_json", "TEXT")):
            if col not in have:
                self.conn.execute(f"ALTER TABLE attempts ADD COLUMN {col} {ddl}")
        runs = {r["name"] for r in self.conn.execute("PRAGMA table_info(runs)")}
        if "finished_at" not in runs:  # R11: run duration = finished_at - created_at
            self.conn.execute("ALTER TABLE runs ADD COLUMN finished_at TEXT")
        if "notes" not in runs:  # M16: JSON list of things worth knowing about a run that did not stop it
            self.conn.execute("ALTER TABLE runs ADD COLUMN notes TEXT")
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    # --- writes ---------------------------------------------------------------------

    def create_run(self, operator: str, seed: int, dtypes: list[str], info: dict | None = None,
                   status: str = "running") -> int:
        cur = self.conn.execute(
            "INSERT INTO runs (operator, created_at, seed, machine_info_json, status, dtypes) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (operator, _now(), seed, json.dumps(info or machine_info()), status, json.dumps(dtypes)),
        )
        self.conn.commit()
        return int(cur.lastrowid)

    def add_attempt(self, run_id: int, a: AttemptRecord) -> int:
        cols = list(AttemptRecord.model_fields)
        # Last line of defence for R9: nothing key-shaped is ever written to the database.
        a = a.model_copy(update={"error": redact(a.error), "response": redact(a.response),
                                 "code": a.code and storable(a.code)})
        cur = self.conn.execute(
            f"INSERT INTO attempts (run_id, {', '.join(cols)}, created_at) "
            f"VALUES (?, {', '.join('?' for _ in cols)}, ?)",
            (run_id, *(getattr(a, c) for c in cols), _now()),
        )
        self.conn.commit()
        return int(cur.lastrowid)

    def update_check(self, attempt_id: int, failure_type: str | None, error: str, bench_json: str | None,
                     gate_json: str | None) -> None:
        """Replace an attempt's verdict (the kernel to be kept is re-checked and may be timed again)."""
        self.conn.execute(
            "UPDATE attempts SET failure_type = ?, error = ?, bench_json = ?, gate_json = ? WHERE id = ?",
            (failure_type, redact(error), bench_json, gate_json, attempt_id))
        self.conn.commit()

    def add_note(self, run_id: int, note: str) -> None:
        row = self.conn.execute("SELECT notes FROM runs WHERE id = ?", (run_id,)).fetchone()
        notes = json.loads(row["notes"] or "[]") + [redact(note)]
        self.conn.execute("UPDATE runs SET notes = ? WHERE id = ?", (json.dumps(notes), run_id))
        self.conn.commit()

    def add_repair(self, row: dict) -> int:
        """Remember a repair (memory.py). Returns 1, or 0 if this failed attempt is already there."""
        cur = self.conn.execute(
            f"INSERT OR IGNORE INTO repairs ({', '.join(row)}) VALUES ({', '.join('?' for _ in row)})",
            list(row.values()))
        self.conn.commit()
        return cur.rowcount

    def repairs(self, limit: int = 1000) -> list[dict]:
        """Newest first, without those from runs a reviewer rejected after they were learned."""
        return [dict(r) for r in self.conn.execute(
            "SELECT * FROM repairs WHERE run_id NOT IN (SELECT id FROM runs WHERE status = 'rejected_by_reviewer') "
            "ORDER BY id DESC LIMIT ?", (limit,)).fetchall()]

    def finish_run(self, run_id: int, status: str, final_attempt_id: int | None = None,
                   error: str | None = None) -> None:
        self.conn.execute(
            "UPDATE runs SET status = ?, final_attempt_id = ?, error = ?, finished_at = ? WHERE id = ?",
            (status, final_attempt_id, redact(error) if error else error, _now(), run_id),
        )
        self.conn.commit()

    def set_status(self, run_id: int, status: str) -> None:
        self.conn.execute("UPDATE runs SET status = ? WHERE id = ?", (status, run_id))
        self.conn.commit()

    def decide(self, run_id: int, status: str, attempt_id: int, new_attempt_id: int | None = None) -> bool:
        """Move a run on from "awaiting_review", only if it still is and its kernel is still `attempt_id`.
        One statement, so of two people (or tabs) acting at once exactly one succeeds. False = too late."""
        cur = self.conn.execute(
            "UPDATE runs SET status = ?, final_attempt_id = ? "
            "WHERE id = ? AND status = 'awaiting_review' AND final_attempt_id IS ?",
            (status, new_attempt_id or attempt_id, run_id, attempt_id))
        self.conn.commit()
        return cur.rowcount == 1

    def add_review(self, run_id: int, decision: str, reviewer: str | None, note: str | None) -> None:
        self.conn.execute(
            "INSERT INTO reviews (run_id, decision, reviewer, note, created_at) VALUES (?, ?, ?, ?, ?)",
            (run_id, decision, reviewer, note, _now()),
        )
        self.conn.commit()

    # --- reads ----------------------------------------------------------------------

    def get_run(self, run_id: int) -> dict | None:
        row = self.conn.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
        return dict(row) if row else None

    def list_runs(self, limit: int = 50) -> list[dict]:
        rows = self.conn.execute("SELECT * FROM runs ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [dict(r) for r in rows]

    def attempts(self, run_id: int) -> list[dict]:
        rows = self.conn.execute(
            "SELECT * FROM attempts WHERE run_id = ? ORDER BY round, id", (run_id,)
        ).fetchall()
        return [dict(r) for r in rows]

    def export_run(self, run_id: int) -> dict | None:
        """Everything needed to show or replay a run, as plain JSON-able data.
        The .db file is git-ignored, so an export is how a demo run travels with the repo."""
        from agneskernel.prompts import scrub_paths  # local import: prompts is a higher layer

        run = self.get_run(run_id)
        if run is None:
            return None
        # Exports get committed and shared: strip home-folder and sandbox temp paths that
        # tracebacks contain. Tokens, code and replies are kept as they were.
        clean = lambda row: {k: scrub_paths(v) if isinstance(v, str) else v for k, v in row.items()}
        return {"format": EXPORT_FORMAT, "run": clean(run),
                "attempts": [clean(a) for a in self.attempts(run_id)],
                "reviews": [clean(r) for r in self.reviews(run_id)]}

    def import_run(self, data: dict) -> int:
        """Load an export back in with its original ids (so 'Run #10' stays run 10).
        Used by the static snapshot; columns the export does not have keep their defaults."""
        def insert(table: str, row: dict) -> None:
            cols = [c["name"] for c in self.conn.execute(f"PRAGMA table_info({table})") if c["name"] in row]
            self.conn.execute(f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({', '.join('?' for _ in cols)})",
                              [row[c] for c in cols])
        insert("runs", data["run"])
        for a in data["attempts"]:
            insert("attempts", a)
        for r in data.get("reviews", []):
            insert("reviews", r)
        self.conn.commit()
        return int(data["run"]["id"])

    def mark_interrupted(self, reason: str) -> int:
        """Runs left 'queued'/'running' by a crash or restart can never finish: say so."""
        cur = self.conn.execute(
            "UPDATE runs SET status = 'error', error = ? WHERE status IN ('queued', 'running')", (reason,))
        self.conn.commit()
        return cur.rowcount

    def reviews(self, run_id: int) -> list[dict]:
        rows = self.conn.execute(
            "SELECT * FROM reviews WHERE run_id = ? ORDER BY created_at", (run_id,)
        ).fetchall()
        return [dict(r) for r in rows]

    # --- results board (M11) --------------------------------------------------------

    def latest_results(self) -> list[ResultRow]:
        """One board row per operator x dtype and writer ("agnes", or "local" for the backup model on this
        laptop, which must never pass for Agnes): the newest approved run, because that is
        the kernel in use, or the newest finished run when none is approved. A newer run that ended
        differently is named in the row's note, so a later rejection is never hidden.

        Runs still going, and runs that ended in "error" (API down, budget, crash), say nothing
        about a kernel and are skipped. Human-edit attempts do not count as repair rounds.
        A run is a "first-try pass" if one of the writer's round-0 kernels was accepted as it was."""
        from agneskernel.local_client import is_local
        from agneskernel.results import FINISHED_SKIP, make_row  # results builds on this layer's data

        rows: dict[tuple[str, str, str], ResultRow] = {}
        for run in self.conn.execute("SELECT * FROM runs ORDER BY status = 'approved' DESC, id DESC").fetchall():
            run = dict(run)
            if run["status"] in FINISHED_SKIP:
                continue
            tested, attempts = json.loads(run["dtypes"]), self.attempts(run["id"])
            source = "local" if any(is_local(a["model"]) for a in attempts) else "agnes"
            for row in (rows[(run["operator"], d, source)] for d in tested if (run["operator"], d, source) in rows):
                if run["id"] > row.run_id and not row.note:      # the row shows an older, approved run
                    row.note = f"newer run #{run['id']}: {run['status'].replace('_', ' ')}"
            dtypes = [d for d in tested if (run["operator"], d, source) not in rows]
            if not dtypes:
                continue
            final = next((a for a in attempts if a["id"] == run["final_attempt_id"]), None)
            gated = final if final and final["gate_json"] else next(
                (a for a in reversed(attempts) if a["gate_json"]), None)
            gate = json.loads(gated["gate_json"]) if gated else None
            bench = json.loads(final["bench_json"]) if final and final["bench_json"] else None
            model_rounds = [a["round"] for a in attempts if a["model"] != "human edit"]
            info = json.loads(run["machine_info_json"] or "{}")
            for dtype in dtypes:
                rows[(run["operator"], dtype, source)] = make_row(
                    operator=run["operator"], dtype=dtype, source=source, status=run["status"],
                    gate=gate, bench=bench,
                    first_try_pass=any(a["round"] == 0 and a["code"] and a["failure_type"] is None for a in attempts),
                    repair_rounds=max(model_rounds, default=0),
                    tokens=sum(a["prompt_tokens"] + a["completion_tokens"] for a in attempts),
                    cost_usd=sum(a["cost_usd"] for a in attempts), run_id=run["id"],
                    machine=(bench or {}).get("machine") or info.get("platform", ""),
                    created_at=run["created_at"])
        return sorted(rows.values(), key=lambda r: (r.operator, r.dtype, r.source))
