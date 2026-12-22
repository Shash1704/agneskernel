"""A machine in the fleet: `cli worker` (asks a server for jobs) and `cli fleet-run` (offline).

    python -m agneskernel.cli worker --server http://192.168.1.20:8000 --token ...
    python -m agneskernel.cli fleet-run --out result.json      # no network: upload the file on /fleet

Both run check_bundle (protocol.py): certificate first, with THIS checkout's keys/public.pem,
then the gate and the relations on fresh inputs, then the benchmark. Agnes is never called and
no API key is needed. Plain urllib, so there is nothing extra to install.
"""

from __future__ import annotations

import json
import os
import platform
import time
import urllib.error
import urllib.request
import uuid
from collections.abc import Callable
from urllib.parse import urlsplit

from agneskernel.certify import approved_folders, public_key_path
from agneskernel.fleet.protocol import Bundle, FleetResult, OfflineResults, WorkerInfo, check_bundle, load_bundle
from agneskernel.roofline import CACHE_DIR, machine_name
from agneskernel.store import _now, machine_info

POLL_S = 2.0
MAX_WAIT_S = 30.0
MAX_REPLY = 5_000_000


class FleetError(ValueError):
    """The worker cannot start or go on; the message says what to do."""


class ServerRefused(Exception):
    def __init__(self, code: int, detail: str) -> None:
        super().__init__(f"{code}: {detail}")
        self.code, self.detail = code, detail


class ServerUnreachable(Exception):
    pass


def check_platform() -> None:
    if os.name == "nt":     # the sandbox and file encodings are only tested on macOS and Linux
        raise FleetError("The sandbox does not support native Windows. Run this inside WSL2 (see the README).")
    if not public_key_path().exists():
        raise FleetError(f"No public key at {public_key_path().name}: without it no certificate can be checked. "
                         "Run `git pull`; keys/public.pem is in the repository.")


def worker_id() -> str:
    """A random id kept in .agneskernel_cache/, so a restarted laptop keeps its column."""
    path = CACHE_DIR / "worker_id"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(uuid.uuid4().hex)
    return path.read_text().strip()


def worker_info(name: str | None = None) -> WorkerInfo:
    """What the page shows about this machine. The host name is NOT sent: it often holds a person's name."""
    m, cpu = machine_info(), machine_name()
    return WorkerInfo(name=(name or cpu.split(",")[0]).strip()[:60] or "worker", cpu=cpu[:200],
                      cores=os.cpu_count() or 1, os=platform.platform(terse=True)[:200], python=m["python"],
                      numpy=m["numpy"], numba=m["numba"])


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Never follow a redirect: it would hand the fleet token to another address."""

    def redirect_request(self, *args, **kwargs):
        return None


class Client:
    def __init__(self, server: str, token: str, timeout_s: float = 15.0) -> None:
        parts = urlsplit(server)
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise FleetError(f"--server must look like http://192.168.1.20:8000, got {server!r}")
        self.base, self.token, self.timeout_s = f"{parts.scheme}://{parts.netloc}", token, timeout_s
        # ProxyHandler({}): the coordinator is on the LAN; a company proxy could not reach it.
        self._open = urllib.request.build_opener(_NoRedirect, urllib.request.ProxyHandler({})).open

    def post(self, path: str, body: dict) -> dict:
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode(), method="POST", headers={
            "Content-Type": "application/json", "X-Fleet-Token": self.token})
        try:
            with self._open(req, timeout=self.timeout_s) as r:
                return json.loads(r.read(MAX_REPLY))
        except urllib.error.HTTPError as e:
            try:
                detail = str(json.loads(e.read(10_000)).get("detail"))
            except (ValueError, AttributeError):
                detail = e.reason
            raise ServerRefused(e.code, detail[:300]) from None
        except (OSError, ValueError) as e:      # refused, timed out, Wi-Fi gone, not JSON
            raise ServerUnreachable(str(getattr(e, "reason", e))) from None


def _patiently(call: Callable[[], dict], say: Callable[[str], None], sleep: Callable[[float], None]) -> dict:
    """Retry while the server is away or failing (5xx), waiting 2, 4, 8 ... 30 s."""
    wait = POLL_S
    while True:
        try:
            return call()
        except ServerUnreachable as e:
            problem = f"cannot reach the server ({e})"
        except ServerRefused as e:
            if e.code < 500:
                raise
            problem = f"the server failed ({e})"
        say(f"{problem}; trying again in {wait:.0f} s")
        sleep(wait)
        wait = min(wait * 2, MAX_WAIT_S)


def run_worker(client: Client, info: WorkerInfo, *, wid: str | None = None, bench: bool = True, once: bool = False,
               check: Callable[..., FleetResult] = check_bundle, say: Callable[[str], None] = print,
               sleep: Callable[[float], None] = time.sleep) -> int:
    """Register, then take and answer jobs until stopped (or, with once, until none are left).
    Returns how many jobs were answered."""
    wid = wid or worker_id()

    def register() -> None:
        _patiently(lambda: client.post("/fleet/api/register", {"worker_id": wid, "info": info.model_dump()}),
                   say, sleep)

    register()
    say(f"Joined the fleet as '{info.name}'. Waiting for jobs (Ctrl+C to stop).")
    answered = 0
    while True:
        try:
            job = _patiently(lambda: client.post("/fleet/api/next", {"worker_id": wid}), say, sleep)["job"]
        except ServerRefused as e:
            if e.code != 404:
                raise
            register()      # the server's database was reset
            continue
        if job is None:
            if once:
                return answered
            sleep(POLL_S)
            continue
        bundle = Bundle.model_validate(job["bundle"])
        say(f"Checking {bundle.operator}/{bundle.dtype} ...")
        result = check(bundle, bench=bench)
        say(f"  {describe(result)}")
        body = {"worker_id": wid, "job_id": job["id"], "lease": job["lease"], "result": result.model_dump()}
        try:
            _patiently(lambda body=body: client.post("/fleet/api/result", body), say, sleep)
            answered += 1
        except ServerRefused as e:
            if e.code not in (404, 409):
                raise
            say(f"  the server no longer wants this result ({e.detail})")


def describe(r: FleetResult) -> str:
    text = {"verified": "verified within tolerance and faster", "not_faster": "accurate, not significantly faster here",
            "accurate": "verified within tolerance, not timed", "failed": "FAILED", "refused": "REFUSED, not run",
            "error": "could not finish"}[r.status]
    if r.speedup:
        ci = f" (95% CI {r.speedup_ci95[0]:.2f}-{r.speedup_ci95[1]:.2f})" if r.speedup_ci95 else ""
        text += f": {r.speedup:.2f}x{ci}"
    return text + (f". {r.detail}" if r.detail and r.status != "not_faster" else "")


def run_offline(info: WorkerInfo, *, wid: str | None = None, bench: bool = True,
                check: Callable[..., FleetResult] = check_bundle,
                say: Callable[[str], None] = print) -> OfflineResults:
    """Check every approved kernel in this checkout, without a server."""
    results = []
    for folder in approved_folders():
        name = f"{folder.parent.name}/{folder.name}"
        try:
            bundle = load_bundle(folder)
        except Exception as e:      # unsigned, damaged, or an operator this checkout lacks
            say(f"Skipped {name}: {type(e).__name__}: {str(e)[:200]}")
            continue
        say(f"Checking {name} ...")
        results.append(check(bundle, bench=bench))
        say(f"  {describe(results[-1])}")
    return OfflineResults(worker_id=wid or worker_id(), worker=info, generated_at=_now(), results=results)
