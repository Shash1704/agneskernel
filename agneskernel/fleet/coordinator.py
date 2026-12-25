"""Server side of the fleet: workers, a job queue, results, and who may call what.

Workers PULL: a worker asks for a job every 2 s, so teammates' laptops need no open port.
Each worker gets one job per approved kernel, on its own queue. A job is leased: if the
laptop sleeps or leaves, it goes back in the queue after LEASE_S, at most MAX_TRIES times.
Only kernels whose certificate checks out here are handed out.

    POST /fleet/api/register | next | result    for workers; need the X-Fleet-Token header
    POST /fleet/queue | /fleet/upload           for the person at this laptop only

LanGuard: serving workers means listening on the network (uvicorn --host 0.0.0.0), and the
rest of the app has no login: anyone on the same Wi-Fi could approve a run or submit code
to /runs/{id}/edit. So other machines may only read pages and use the token-protected worker
API. Everything else that changes state answers 403 unless it comes from this laptop.
Limits: the token and results travel over plain HTTP, so use a network you trust.
"""

from __future__ import annotations

import hmac
import ipaddress
import json
import os
import secrets
import socket
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import APIRouter, Header, HTTPException
from pydantic import Field

from agneskernel.certify import approved_folders, sha256_text, verify_dir
from agneskernel.config import get_settings
from agneskernel.fleet.protocol import (
    Bundle,
    FleetResult,
    OfflineResults,
    Strict,
    WorkerId,
    WorkerInfo,
    load_bundle,
)
from agneskernel.roofline import CACHE_DIR
from agneskernel.store import _now

LEASE_S = 15 * 60          # a job takes 1-3 minutes; a laptop silent for longer is gone
MAX_TRIES = 3
ONLINE_S = 15              # an idle worker calls every 2 s
MAX_WORKERS = 50
MAX_BODY = 1_000_000       # bytes, for any request from another machine

SCHEMA = """
CREATE TABLE IF NOT EXISTS fleet_workers (
    id TEXT PRIMARY KEY, info_json TEXT NOT NULL, source TEXT NOT NULL,
    registered_at TEXT NOT NULL, last_seen REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS fleet_jobs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    worker_id TEXT NOT NULL REFERENCES fleet_workers(id),
    operator TEXT NOT NULL, dtype TEXT NOT NULL, kernel_sha256 TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('queued', 'running', 'done', 'lost')),
    tries INTEGER NOT NULL DEFAULT 0, lease TEXT, leased_at REAL,
    created_at TEXT NOT NULL, finished_at TEXT, result_json TEXT
);
CREATE INDEX IF NOT EXISTS fleet_jobs_worker ON fleet_jobs (worker_id, status);
"""
OPEN = ("queued", "running")
Key = tuple[str, str, str]      # (operator, dtype, kernel SHA-256)


def fleet_token(create: bool = True) -> str | None:
    """The shared secret workers send. From AGNES_FLEET_TOKEN, else a random one made once
    and kept in .agneskernel_cache/ (gitignored, readable by this user only)."""
    if env := os.environ.get("AGNES_FLEET_TOKEN"):
        return env
    path = CACHE_DIR / "fleet_token"
    if not path.exists():
        if not create:
            return None
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:      # another process made it a moment ago
            pass
        else:
            with os.fdopen(fd, "w") as f:
                f.write(secrets.token_urlsafe(24))
    return path.read_text().strip()


def lan_ip() -> str | None:
    """This machine's address on the local network. Connecting a UDP socket sends nothing;
    it only makes the OS choose the network interface."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("192.0.2.1", 9))
            return s.getsockname()[0]
        except OSError:
            return None


def approved_bundles(root: Path | None = None) -> tuple[dict[Key, Bundle], list[dict]]:
    """(bundles that may be sent, approved folders that may not and why)."""
    good: dict[Key, Bundle] = {}
    bad: list[dict] = []
    for folder in approved_folders(root):
        name = f"{folder.parent.name}/{folder.name}"
        check = verify_dir(folder)
        if not check.ok:
            bad.append({"name": name, "problems": check.problems})
            continue
        try:
            b = load_bundle(folder)
        except Exception as e:      # e.g. the operator was renamed since
            bad.append({"name": name, "problems": [str(e)[:300]]})
            continue
        good[(b.operator, b.dtype, sha256_text(b.kernel))] = b
    return good, bad


class FleetStore:
    """Fleet tables, in the same SQLite file as the runs."""

    def __init__(self, path: str | Path) -> None:
        # isolation_level=None: explicit transactions, so handing out a job is atomic.
        self.conn = sqlite3.connect(str(path), timeout=10, isolation_level=None)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> FleetStore:
        self.conn.execute("BEGIN IMMEDIATE")
        return self

    def __exit__(self, exc_type, *_: object) -> None:
        self.conn.execute("ROLLBACK" if exc_type else "COMMIT")

    def register(self, worker_id: str, info: WorkerInfo, source: str) -> None:
        with self:
            known = self.conn.execute("SELECT 1 FROM fleet_workers WHERE id = ?", (worker_id,)).fetchone()
            if not known:
                n = self.conn.execute("SELECT COUNT(*) FROM fleet_workers").fetchone()[0]
                if n >= MAX_WORKERS:
                    raise HTTPException(409, f"The fleet is full ({MAX_WORKERS} machines).")
            self.conn.execute(
                "INSERT INTO fleet_workers VALUES (?, ?, ?, ?, ?) ON CONFLICT (id) DO UPDATE SET "
                "info_json = excluded.info_json, source = excluded.source, last_seen = excluded.last_seen",
                (worker_id, info.model_dump_json(), source, _now(), time.time()))
            # A worker that registers has just started: whatever it was doing before is lost.
            self.conn.execute("UPDATE fleet_jobs SET status = 'queued', lease = NULL "
                              "WHERE worker_id = ? AND status = 'running'", (worker_id,))

    def _sync(self, worker_id: str, keys: set[Key]) -> None:
        """Queue a job for every approved kernel this worker has never been asked about; drop open
        jobs for kernels that are no longer approved; take back expired leases."""
        self.conn.execute("UPDATE fleet_jobs SET status = 'queued', lease = NULL "
                          "WHERE status = 'running' AND leased_at < ?", (time.time() - LEASE_S,))
        self.conn.execute("UPDATE fleet_jobs SET status = 'lost', finished_at = ? "
                          "WHERE status = 'queued' AND tries >= ?", (_now(), MAX_TRIES))
        rows = self.conn.execute("SELECT id, operator, dtype, kernel_sha256, status FROM fleet_jobs "
                                 "WHERE worker_id = ?", (worker_id,)).fetchall()
        seen = set()
        for r in rows:
            key = (r["operator"], r["dtype"], r["kernel_sha256"])
            seen.add(key)
            if r["status"] == "queued" and key not in keys:
                self.conn.execute("DELETE FROM fleet_jobs WHERE id = ?", (r["id"],))
        for key in sorted(keys - seen):
            self._add(worker_id, key)

    def _add(self, worker_id: str, key: Key) -> None:
        self.conn.execute("INSERT INTO fleet_jobs (worker_id, operator, dtype, kernel_sha256, status, created_at) "
                          "VALUES (?, ?, ?, ?, 'queued', ?)", (worker_id, *key, _now()))

    def next_job(self, worker_id: str, keys: set[Key]) -> dict | None:
        """Lease this worker's oldest queued job, or None when there is nothing to do."""
        with self:
            n = self.conn.execute("UPDATE fleet_workers SET last_seen = ?, source = 'live' WHERE id = ?",
                                  (time.time(), worker_id)).rowcount
            if not n:
                raise HTTPException(404, "Unknown worker: register first.")
            self._sync(worker_id, keys)
            row = self.conn.execute("SELECT * FROM fleet_jobs WHERE worker_id = ? AND status = 'queued' "
                                    "ORDER BY id LIMIT 1", (worker_id,)).fetchone()
            if row is None:
                return None
            lease = secrets.token_hex(16)
            self.conn.execute("UPDATE fleet_jobs SET status = 'running', lease = ?, leased_at = ?, tries = tries + 1 "
                              "WHERE id = ?", (lease, time.time(), row["id"]))
            return {"id": row["id"], "lease": lease, "key": (row["operator"], row["dtype"], row["kernel_sha256"])}

    def finish(self, worker_id: str, job_id: int, lease: str, result: FleetResult) -> None:
        with self:
            row = self.conn.execute("SELECT * FROM fleet_jobs WHERE id = ? AND worker_id = ?",
                                    (job_id, worker_id)).fetchone()
            if row is None:
                raise HTTPException(404, "No such job for this worker.")
            if row["status"] != "running" or not hmac.compare_digest(row["lease"] or "", lease):
                raise HTTPException(409, "This job is no longer leased to you (it expired or was answered).")
            if (row["operator"], row["dtype"], row["kernel_sha256"]) != (
                    result.operator, result.dtype, result.kernel_sha256):
                raise HTTPException(409, "The result is for a different kernel than the job.")
            self.conn.execute("UPDATE fleet_jobs SET status = 'done', lease = NULL, finished_at = ?, result_json = ? "
                              "WHERE id = ?", (_now(), result.model_dump_json(), job_id))
            self.conn.execute("UPDATE fleet_workers SET last_seen = ? WHERE id = ?", (time.time(), worker_id))

    def requeue_all(self, keys: set[Key]) -> int:
        """Ask every live worker to check every approved kernel again (fresh seeds)."""
        n = 0
        with self:
            for w in self.conn.execute("SELECT id FROM fleet_workers WHERE source = 'live'").fetchall():
                for key in sorted(keys):
                    is_open = self.conn.execute(
                        "SELECT 1 FROM fleet_jobs WHERE worker_id = ? AND operator = ? AND dtype = ? AND "
                        "kernel_sha256 = ? AND status IN (?, ?)", (w["id"], *key, *OPEN)).fetchone()
                    if not is_open:
                        self._add(w["id"], key)
                        n += 1
        return n

    def add_offline(self, data: OfflineResults, keys: set[Key]) -> tuple[int, int]:
        """Store an uploaded file. Returns (accepted, ignored: not a currently approved kernel)."""
        ok = [r for r in data.results if (r.operator, r.dtype, r.kernel_sha256) in keys]
        if ok:
            self.register(data.worker_id, data.worker, "offline")
            with self:
                for r in ok:
                    self.conn.execute(
                        "INSERT INTO fleet_jobs (worker_id, operator, dtype, kernel_sha256, status, created_at, "
                        "finished_at, result_json) VALUES (?, ?, ?, ?, 'done', ?, ?, ?)",
                        (data.worker_id, r.operator, r.dtype, r.kernel_sha256, _now(), _now(), r.model_dump_json()))
        return len(ok), len(data.results) - len(ok)

    def workers(self) -> list[dict]:
        rows = self.conn.execute("SELECT * FROM fleet_workers ORDER BY registered_at, id").fetchall()
        return [{**dict(r), "info": json.loads(r["info_json"])} for r in rows]

    def jobs(self) -> list[dict]:
        return [dict(r) for r in self.conn.execute("SELECT * FROM fleet_jobs ORDER BY id").fetchall()]


def open_fleet() -> FleetStore:
    return FleetStore(get_settings().db_path)


def fleet_context() -> dict:
    """What /fleet shows: one row per approved kernel, one column per machine."""
    bundles, bad = approved_bundles()
    with closing(open_fleet()) as fs:
        workers, jobs = fs.workers(), fs.jobs()
    now = time.time()
    open_by_worker: dict[str, set[str]] = {}
    newest: dict[tuple, dict] = {}      # newest finished job per (worker, kernel)
    pending: dict[tuple, str] = {}
    for j in jobs:
        key = (j["operator"], j["dtype"], j["kernel_sha256"])
        if key not in bundles:
            continue        # an older kernel: its results say nothing about today's
        if j["status"] in OPEN:
            pending[(j["worker_id"], key)] = j["status"]
            open_by_worker.setdefault(j["worker_id"], set()).add(j["status"])
        else:
            newest[(j["worker_id"], key)] = j
    for w in workers:
        mine = open_by_worker.get(w["id"], set())
        if w["source"] == "offline":
            w["state"] = "offline file"
        elif "running" in mine:
            w["state"] = "running"
        else:
            w["state"] = "online" if now - w["last_seen"] < ONLINE_S else "away"
    rows = []
    for key, b in sorted(bundles.items()):
        cert = b.certificate["certificate"]
        perf = cert.get("performance") or {}
        cells = []
        for w in workers:
            done = newest.get((w["id"], key))
            cells.append({"result": json.loads(done["result_json"]) if done and done["result_json"] else None,
                          "lost": bool(done and done["status"] == "lost"),
                          "at": done["finished_at"] if done else None, "pending": pending.get((w["id"], key))})
        rows.append({"operator": key[0], "dtype": key[1], "sha": key[2], "certified": perf.get("speedup"),
                     "certified_ci": perf.get("speedup_ci95"), "certified_on": (cert.get("machine") or {}).get("name"),
                     "cells": cells})
    results = [c["result"] for r in rows for c in r["cells"] if c["result"]]
    counts = {s: sum(x["status"] == s for x in results) for s in ("verified", "not_faster", "accurate", "failed",
                                                                 "refused", "error")}
    active = any(w["state"] in ("online", "running") for w in workers)
    return {"nav": "fleet", "workers": workers, "rows": rows, "bad": bad, "counts": counts, "n_results": len(results),
            "n_timed": len(results) - counts["accurate"],
            "refresh": bool(pending) and active}


# --- routes -------------------------------------------------------------------------------

router = APIRouter()


class RegisterIn(Strict):
    worker_id: WorkerId
    info: WorkerInfo


class NextIn(Strict):
    worker_id: WorkerId


class ResultIn(Strict):
    worker_id: WorkerId
    job_id: int = Field(ge=1)
    lease: str = Field(max_length=64)
    result: FleetResult


def require_token(token: str | None) -> None:
    if not token or not hmac.compare_digest(token.encode(), (fleet_token() or "").encode()):
        raise HTTPException(401, "Wrong or missing fleet token. On the coordinator, run "
                                 "`python -m agneskernel.cli fleet-token`.")


@router.post("/fleet/api/register")
def register_worker(body: RegisterIn, x_fleet_token: str | None = Header(default=None)) -> dict:
    require_token(x_fleet_token)
    with closing(open_fleet()) as fs:
        fs.register(body.worker_id, body.info, "live")
    return {"ok": True}


@router.post("/fleet/api/next")
def next_job(body: NextIn, x_fleet_token: str | None = Header(default=None)) -> dict:
    require_token(x_fleet_token)
    bundles, _ = approved_bundles()
    with closing(open_fleet()) as fs:
        job = fs.next_job(body.worker_id, set(bundles))
    if job is None:
        return {"job": None}
    return {"job": {"id": job["id"], "lease": job["lease"], "bundle": bundles[job["key"]].model_dump()}}


@router.post("/fleet/api/result")
def submit_result(body: ResultIn, x_fleet_token: str | None = Header(default=None)) -> dict:
    require_token(x_fleet_token)
    with closing(open_fleet()) as fs:
        fs.finish(body.worker_id, body.job_id, body.lease, body.result)
    return {"ok": True}


@router.post("/fleet/queue")
def requeue() -> dict:
    with closing(open_fleet()) as fs:
        return {"queued": fs.requeue_all(set(approved_bundles()[0]))}


@router.post("/fleet/upload")
def upload_results(body: OfflineResults) -> dict:
    with closing(open_fleet()) as fs:
        accepted, ignored = fs.add_offline(body, set(approved_bundles()[0]))
    return {"accepted": accepted, "ignored": ignored}


# --- who may call what ----------------------------------------------------------------------

def _is_this_machine(host: str | None) -> bool:
    try:
        ip = ipaddress.ip_address(host or "")
    except ValueError:
        return False        # unknown caller: treat as another machine
    mapped = getattr(ip, "ipv4_mapped", None)
    return (mapped or ip).is_loopback


def _is_plain_address(origin: str) -> bool:
    try:
        host = urlsplit(origin).hostname or ""
        return host == "localhost" or bool(ipaddress.ip_address(host))
    except ValueError:
        return False


# Sent with every reply. Pages may not be shown inside another site's frame (which could trick someone into
# pressing Approve), and a page may load from, and talk to, this server only. Our scripts are inline.
SECURITY_HEADERS = [
    (b"content-security-policy", b"default-src 'self'; script-src 'self' 'unsafe-inline'; "
                                 b"style-src 'self' 'unsafe-inline'; img-src 'self' data:; connect-src 'self'; "
                                 b"object-src 'none'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'"),
    (b"x-frame-options", b"DENY"),
    (b"x-content-type-options", b"nosniff"),
    (b"referrer-policy", b"same-origin"),
]


class LanGuard:
    """ASGI middleware: other machines may read, and use the worker API; nothing else. Adds SECURITY_HEADERS."""

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] == "http":
            plain_send = send

            async def send(message) -> None:
                if message["type"] == "http.response.start":
                    message = {**message, "headers": [*message.get("headers", []), *SECURITY_HEADERS]}
                await plain_send(message)

        problem = self.problem(scope) if scope["type"] == "http" else None
        if problem is None:
            await self.app(scope, receive, send)
            return
        status, text = problem
        await send({"type": "http.response.start", "status": status,
                    "headers": [(b"content-type", b"application/json")]})
        await send({"type": "http.response.body", "body": json.dumps({"detail": text}).encode()})

    @staticmethod
    def problem(scope) -> tuple[int, str] | None:
        if scope["method"] in ("GET", "HEAD", "OPTIONS"):
            return None
        headers = {k.lower(): v.decode("latin-1") for k, v in scope["headers"]}
        # A web page open in this laptop's browser must not be able to press our buttons.
        origin = headers.get(b"origin")
        # The address must also be an IP or localhost: a hostile domain can point at 127.0.0.1.
        if origin and (urlsplit(origin).netloc != headers.get(b"host") or not _is_plain_address(origin)):
            return 403, "Request from another website refused."
        if _is_this_machine((scope.get("client") or (None,))[0]):
            return None
        if not scope["path"].startswith("/fleet/api/"):
            return 403, "Only the laptop running the server can do this. Other machines can read, or join as workers."
        size = headers.get(b"content-length", "")
        if not size.isdigit():
            return 411, "Content-Length is required."
        if int(size) > MAX_BODY:
            return 413, "Request too large."
        return None
