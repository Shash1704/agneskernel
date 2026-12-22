"""M15: the verification fleet. What a worker refuses to run, what the coordinator refuses to
believe, who may call what from the network, the job queue, and one real worker talking HTTP
to a real server. Keys, approved kernels and the database are all in tmp_path."""

from __future__ import annotations

import asyncio
import json
import socket
import threading
import time
from contextlib import closing

import pytest
import uvicorn
from fastapi import HTTPException
from pydantic import ValidationError

from agneskernel import certify, server
from agneskernel.bench import BenchResult
from agneskernel.cli import main
from agneskernel.fleet import coordinator as co
from agneskernel.fleet import worker as wk
from agneskernel.fleet.protocol import FleetResult, OfflineResults, WorkerInfo, check_bundle, load_bundle
from tests.test_sandbox import GOOD_NUMBA
from tests.test_server import page

TOKEN = "fleet-token-for-tests"
W1, W2 = "a" * 32, "b" * 32
INFO = WorkerInfo(name="laptop <b>1</b>", cpu="Test CPU, 8 cores", cores=8, os="Linux",
                  python="3.11", numpy="2", numba="0")


def approve(operator="softmax", dtype="float32", code=GOOD_NUMBA):
    return certify.write_approved({
        "format": certify.FORMAT, "operator": operator, "dtype": dtype, "kernel_sha256": certify.sha256_text(code),
        "accuracy": {}, "metamorphic": {}, "machine": {"name": "signing machine"},
        "performance": {"speedup": 2.5, "speedup_ci95": [2.4, 2.6]}}, code)


@pytest.fixture(autouse=True)
def fleet(tmp_path, monkeypatch):
    monkeypatch.setenv("AGNES_SIGNING_KEY", str(tmp_path / "private.pem"))
    monkeypatch.setenv("AGNES_PUBLIC_KEY", str(tmp_path / "public.pem"))
    monkeypatch.setenv("AGNES_APPROVED_DIR", str(tmp_path / "approved"))
    monkeypatch.setenv("AGNES_DB_PATH", str(tmp_path / "fleet.db"))
    monkeypatch.setenv("AGNES_FLEET_TOKEN", TOKEN)
    monkeypatch.setattr(co, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(wk, "CACHE_DIR", tmp_path / "cache")
    certify.keygen()
    return tmp_path


def bench(speedup, ci, **kw):
    kw = {"ok": True, "significant": ci[0] > 1, "threads": 4, "mann_whitney_p": 0.01} | kw
    return lambda *a, **k: BenchResult(speedup=speedup, speedup_ci95=ci, **kw)


def result(status="verified", **kw) -> FleetResult:
    base = {"operator": "softmax", "dtype": "float32", "kernel_sha256": certify.sha256_text(GOOD_NUMBA),
            "status": status, "cases_passed": 5, "cases_total": 5}
    if status == "verified":
        base |= {"speedup": 2.0, "speedup_ci95": (1.9, 2.1)}
    return FleetResult(**(base | kw))


def register(wid=W1):
    return co.register_worker(co.RegisterIn(worker_id=wid, info=INFO), TOKEN)


def take(wid=W1):
    return co.next_job(co.NextIn(worker_id=wid), TOKEN)["job"]


def answer(job, res=None, wid=W1, lease=None):
    return co.submit_result(co.ResultIn(worker_id=wid, job_id=job["id"], lease=lease or job["lease"],
                                        result=res or result()), TOKEN)


def html() -> str:
    return server.fleet_page(page("/fleet")).body.decode()


# --- the check on the worker's machine ------------------------------------------------------

def test_a_signed_kernel_is_gated_and_timed_here():
    r = check_bundle(load_bundle(approve()), seed=3, benchmark=bench(2.0, (1.9, 2.1)))
    assert r.status == "verified" and r.speedup == 2.0 and r.seed == 3 and r.threads == 4
    assert r.cases_passed == r.cases_total > 0 and r.relations_held == r.relations_total == 2


@pytest.mark.parametrize("bm, status, speedup", [
    (bench(0.9, (0.8, 1.0)), "not_faster", 0.9),
    (bench(1.1, (0.9, 1.3)), "not_faster", 1.1),                                         # not significant
    (bench(90.0, (80.0, 99.0), suspicious=True, suspicious_reason="too fast"), "failed", None),  # no number reported
    (bench(None, (2.0, 2.0), ok=False, error="timed out"), "error", None),               # the machine's problem
])
def test_the_status_says_what_the_benchmark_showed(bm, status, speedup):
    r = check_bundle(load_bundle(approve()), benchmark=bm)
    assert (r.status, r.speedup) == (status, speedup)


def tamper_code(b):
    return b.model_copy(update={"kernel": b.kernel + "\n# one more line"})


def tamper_claim(b):
    cert = json.loads(json.dumps(b.certificate))
    cert["certificate"]["performance"]["speedup"] = 99
    return b.model_copy(update={"certificate": cert})


@pytest.mark.parametrize("change, why", [
    (tamper_code, "hash mismatch"),
    (tamper_claim, "signature does not match"),
    (lambda b: b.model_copy(update={"certificate": {}}), "missing signature"),
    (lambda b: b.model_copy(update={"dtype": "float64"}), "certificate is for softmax/float32"),
    (lambda b: b.model_copy(update={"spec_sha256": "0" * 64}), "git pull"),
    (lambda b: b.model_copy(update={"module_sha256": "0" * 64}), "git pull"),
])
def test_a_bad_bundle_is_refused_and_never_run(monkeypatch, change, why):
    bundle = change(load_bundle(approve()))
    monkeypatch.setattr("agneskernel.pipeline.evaluate_code", lambda *a, **k: pytest.fail("the kernel was run"))
    r = check_bundle(bundle)
    assert r.status == "refused" and why in r.detail and r.speedup is None


def test_a_kernel_signed_by_the_servers_own_other_key_is_refused(fleet, monkeypatch):
    """A fake coordinator can sign with its own key, but the worker only trusts its own public.pem."""
    mine = (fleet / "public.pem").read_bytes()
    certify.keygen(force=True)
    bundle = load_bundle(approve())
    (fleet / "public.pem").write_bytes(mine)
    monkeypatch.setattr("agneskernel.pipeline.evaluate_code", lambda *a, **k: pytest.fail("the kernel was run"))
    assert "different key" in check_bundle(bundle).detail


def test_a_signed_but_wrong_kernel_fails_the_gate_and_reports_no_speedup():
    wrong = "import numpy as np\ndef kernel(x):\n    return np.zeros_like(x)\n"
    r = check_bundle(load_bundle(approve(code=wrong)), benchmark=lambda *a, **k: pytest.fail("benchmarked"))
    assert r.status == "failed" and r.detail.startswith("accuracy") and r.cases_passed < r.cases_total


def test_a_crash_in_the_check_is_reported_not_raised(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("broken install")
    monkeypatch.setattr("agneskernel.pipeline.evaluate_code", boom)
    r = check_bundle(load_bundle(approve()))
    assert r.status == "error" and "broken install" in r.detail


# --- what the coordinator refuses to believe ------------------------------------------------

@pytest.mark.parametrize("bad", [
    {"status": "failed", "speedup": 9.0},                      # rule 5: no speedup for a failed kernel
    {"status": "verified", "speedup_ci95": None},
    {"status": "verified", "speedup_ci95": (0.9, 2.1)},        # the CI includes 1
    {"status": "verified", "cases_passed": 4},
    {"status": "verified", "cases_passed": 0, "cases_total": 0},
    {"status": "verified", "relations_total": 2},
    {"status": "verified", "speedup": float("inf")},
    {"status": "verified", "speedup_ci95": (float("nan"), 3.0)},
    {"status": "best ever"}, {"operator": "../../etc"}, {"detail": "x" * 3000}, {"extra": 1},
])
def test_impossible_claims_are_rejected(bad):
    good = result().model_dump()
    with pytest.raises(ValidationError):
        FleetResult(**(good | bad))


def test_every_worker_call_needs_the_token():
    approve()
    register()
    for bad in (None, "", "wrong", "é"):
        for call in (lambda t=bad: co.register_worker(co.RegisterIn(worker_id=W1, info=INFO), t),
                     lambda t=bad: co.next_job(co.NextIn(worker_id=W1), t),
                     lambda t=bad: co.submit_result(co.ResultIn(worker_id=W1, job_id=1, lease="", result=result()), t)):
            with pytest.raises(HTTPException) as e:
                call()
            assert e.value.status_code == 401


def test_the_token_file_is_random_private_and_stable(fleet, monkeypatch):
    monkeypatch.delenv("AGNES_FLEET_TOKEN")
    assert co.fleet_token(create=False) is None
    token = co.fleet_token()
    assert len(token) >= 32 and co.fleet_token() == token
    assert oct((fleet / "cache" / "fleet_token").stat().st_mode & 0o777) == "0o600"


def guard(method, path, client, headers=None) -> int:
    """Status LanGuard answers with; 200 means the request reached the app."""
    sent = []

    async def app(scope, receive, send):
        sent.append(200)

    async def send(message):
        if message["type"] == "http.response.start":
            sent.append(message["status"])

    scope = {"type": "http", "method": method, "path": path, "client": client and (client, 5000),
             "headers": [(k.encode(), v.encode()) for k, v in (headers or {}).items()]}
    asyncio.run(co.LanGuard(app)(scope, None, send))
    return sent[0]


def test_other_machines_can_read_and_work_but_not_press_buttons():
    lan, size = "192.168.1.7", {"content-length": "10"}
    assert guard("GET", "/fleet", lan) == guard("GET", "/board", lan) == 200
    assert guard("POST", "/fleet/api/next", lan, size) == 200
    for path in ("/runs", "/runs/3/review", "/runs/3/edit", "/fleet/queue", "/fleet/upload", "/fleet/api",
                 "//fleet/api/next"):
        assert guard("POST", path, lan, size) == 403, path
        assert guard("POST", path, None, size) == 403, path                 # unknown caller: not trusted
        assert guard("POST", path, "::ffff:192.168.1.7", size) == 403, path
        for me in ("127.0.0.1", "::1", "::ffff:127.0.0.1"):
            assert guard("POST", path, me, size) == 200, path
    assert guard("DELETE", "/runs/3", lan) == 403
    assert guard("POST", "/fleet/api/result", lan, {"content-length": str(co.MAX_BODY + 1)}) == 413
    assert guard("POST", "/fleet/api/result", lan) == 411


def test_another_website_cannot_press_buttons_through_the_local_browser():
    here = {"host": "127.0.0.1:8000"}
    assert guard("POST", "/runs/3/review", "127.0.0.1", here | {"origin": "http://127.0.0.1:8000"}) == 200
    for origin in ("https://evil.example", "http://127.0.0.1:9999", "null"):
        assert guard("POST", "/runs/3/review", "127.0.0.1", here | {"origin": origin}) == 403
    # DNS rebinding: evil.example now resolves to 127.0.0.1, so Origin and Host agree.
    rebound = {"host": "evil.example:8000", "origin": "http://evil.example:8000"}
    assert guard("POST", "/runs/3/review", "127.0.0.1", rebound) == 403
    local = {"host": "localhost:8000", "origin": "http://localhost:8000"}
    assert guard("POST", "/runs/3/review", "127.0.0.1", local) == 200


def test_the_guard_is_installed_on_the_app():
    assert any(m.cls is co.LanGuard for m in server.app.user_middleware)


# --- the queue ------------------------------------------------------------------------------

def test_each_worker_gets_every_approved_kernel_once():
    approve()
    approve(dtype="float64")
    register(W1)
    register(W2)
    for wid in (W1, W2):
        dtypes = []
        while job := take(wid):
            dtypes.append(job["bundle"]["dtype"])
            answer(job, result(dtype=dtypes[-1]), wid)
        assert dtypes == ["float32", "float64"]
    assert co.requeue()["queued"] == 4 and co.requeue()["queued"] == 0     # not queued twice
    assert take()


def test_a_kernel_whose_certificate_is_broken_is_not_sent():
    folder = approve()
    (folder / "kernel.py").write_text(GOOD_NUMBA + "# x")
    register()
    assert take() is None
    assert "not sent" in html() and "hash mismatch" in html()


def test_an_unknown_worker_must_register_first():
    with pytest.raises(HTTPException) as e:
        take()
    assert e.value.status_code == 404


def test_answers_need_the_right_lease_worker_and_kernel():
    approve()
    register()
    register(W2)
    job = take()
    for code, kw in ((409, {"lease": "stolen"}), (404, {"wid": W2}), (409, {"res": result(dtype="float64")})):
        with pytest.raises(HTTPException) as e:
            answer(job, **kw)
        assert e.value.status_code == code
    answer(job)
    with pytest.raises(HTTPException) as e:
        answer(job)      # only once
    assert e.value.status_code == 409


def test_a_lost_laptop_gives_its_job_back_but_not_forever(monkeypatch):
    approve()
    register()
    first = take()
    assert take() is None                                   # leased
    monkeypatch.setattr(co, "LEASE_S", -1)
    second = take()
    assert second["id"] == first["id"] and second["lease"] != first["lease"]
    with pytest.raises(HTTPException):
        answer(first)                                       # the expired lease no longer counts
    assert take() and take() is None                        # MAX_TRIES = 3
    assert "no answer" in html()


def test_a_restarted_worker_gets_its_job_again_at_once():
    approve()
    register()
    job = take()
    register()
    assert take()["id"] == job["id"]


def test_a_new_kernel_replaces_the_old_results():
    approve()
    register()
    answer(take())
    assert "2.00×" in html()
    code = GOOD_NUMBA + "\n# newer\n"
    approve(code=code)
    assert "2.00×" not in html() and "not checked" in html()
    assert certify.sha256_text(take()["bundle"]["kernel"]) == certify.sha256_text(code)


# --- the page and offline files ---------------------------------------------------------------

def test_the_page_shows_the_matrix_escaped_and_without_the_token():
    assert "No approved kernels" in html()
    approve()
    register()
    register(W2)
    answer(take())
    answer(take(W2), result("failed", detail="accuracy: <script>alert(1)</script>", cases_passed=2), W2)
    text = html()
    assert "2.00×" in text and "95% CI 1.90–2.10" in text and "FAIL" in text and "reported by each machine" in text
    assert "<script>alert(1)" not in text and "laptop <b>" not in text and TOKEN not in text
    assert "proven" not in text.lower()


def test_offline_file_round_trip_and_unknown_kernels(fleet, monkeypatch):
    approve()
    monkeypatch.setattr(wk, "run_offline", lambda info, bench, say: OfflineResults(
        worker_id=W2, worker=info, generated_at="now", results=[result(), result(kernel_sha256="0" * 64)]))
    out = fleet / "result.json"
    assert main(["fleet-run", "--out", str(out), "--name", "Yash's laptop"]) == 0
    got = co.upload_results(OfflineResults.model_validate_json(out.read_text()))
    assert got == {"accepted": 1, "ignored": 1}
    assert "offline file" in html() and "Yash&#39;s laptop" in html()
    assert co.requeue()["queued"] == 0       # an offline machine cannot take jobs


def test_offline_run_checks_every_approved_folder_and_skips_unsigned_ones(monkeypatch):
    approve()
    (approve(dtype="float64") / "certificate.json").unlink()
    said = []
    data = wk.run_offline(INFO, wid=W1, check=lambda b, bench: result(dtype=b.dtype), say=said.append)
    assert [r.dtype for r in data.results] == ["float32"] and any("Skipped softmax/float64" in s for s in said)


# --- the worker loop, and real HTTP -------------------------------------------------------------

@pytest.fixture
def live_server():
    with closing(socket.socket()) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    srv = uvicorn.Server(uvicorn.Config(server.app, host="127.0.0.1", port=port, log_level="error"))
    t = threading.Thread(target=srv.run, daemon=True)
    t.start()
    for _ in range(200):
        if srv.started:
            break
        time.sleep(0.05)
    assert srv.started
    yield f"http://127.0.0.1:{port}"
    srv.should_exit = True
    t.join(10)


def test_a_real_worker_verifies_a_real_kernel_over_http(live_server):
    approve()
    said = []
    n = wk.run_worker(wk.Client(live_server, TOKEN), INFO, wid=W1, bench=False, once=True, say=said.append)
    assert n == 1 and any("verified within tolerance" in s for s in said)
    assert "not timed" in html()
    with pytest.raises(wk.ServerRefused) as e:
        wk.run_worker(wk.Client(live_server, "wrong"), INFO, wid=W1, once=True, say=said.append)
    assert e.value.code == 401


class FlakyServer:
    """Unreachable twice, then forgets the worker once, then hands out one job and drops its answer."""

    def __init__(self, bundle):
        self.calls, self.down, self.forgot, self.bundle = [], 2, False, bundle

    def post(self, path, body):
        if self.down:
            self.down -= 1
            raise wk.ServerUnreachable("Wi-Fi gone")
        self.calls.append(path.rsplit("/", 1)[1])
        if path.endswith("next"):
            if not self.forgot:
                self.forgot = True
                raise wk.ServerRefused(404, "Unknown worker")
            job, self.bundle = self.bundle, None
            return {"job": job and {"id": 1, "lease": "x", "bundle": job.model_dump()}}
        if path.endswith("result"):
            raise wk.ServerRefused(409, "expired")
        return {}


def test_the_worker_survives_a_flaky_network_and_a_restarted_server():
    waits, srv = [], FlakyServer(load_bundle(approve()))
    n = wk.run_worker(srv, INFO, wid=W1, once=True, check=lambda b, bench: result(), say=lambda s: None,
                      sleep=waits.append)
    assert n == 0 and waits == [2.0, 4.0]
    assert srv.calls == ["register", "next", "register", "next", "result", "next"]


def test_the_worker_does_not_send_its_token_through_a_redirect():
    assert wk._NoRedirect().redirect_request(None, None, 302, "", {}, "http://evil.example") is None


def test_worker_setup_errors_say_what_to_do(fleet, monkeypatch, capsys):
    with pytest.raises(wk.FleetError, match="must look like"):
        wk.Client("file:///etc/passwd", TOKEN)
    monkeypatch.delenv("AGNES_FLEET_TOKEN")
    assert main(["worker", "--server", "http://127.0.0.1:1"]) == 2 and "fleet-token" in capsys.readouterr().out
    (fleet / "public.pem").unlink()
    assert main(["worker", "--server", "http://127.0.0.1:1"]) == 2
    assert "git pull" in " ".join(capsys.readouterr().out.split())      # the console wraps lines


def test_worker_id_is_stable_and_info_leaves_the_host_name_out():
    assert wk.worker_id() == wk.worker_id()
    host = socket.gethostname()
    assert not host or host not in wk.worker_info().model_dump_json()
