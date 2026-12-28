"""The backup writer on this laptop: only this computer, only when asked for, always labelled, never in memory
while something is timed. Ollama is faked at the HTTP level, so its exact requests are checked."""

import http.server
import json
import threading
from contextlib import closing

import pytest
from fastapi.testclient import TestClient

from agneskernel import server
from agneskernel.agnes_client import LocalModelError, explain_api_error
from agneskernel.bench import BenchResult
from agneskernel.budget import time_budget
from agneskernel.certify import models_used
from agneskernel.config import get_settings
from agneskernel.local_client import LocalClient, is_local, local_url
from agneskernel.pipeline import run_pipeline
from agneskernel.spec import load_spec
from agneskernel.store import Store
from tests.test_pipeline_offline import reply
from tests.test_sandbox import GOOD_NUMBA

MODEL = "qwen2.5-coder:7b"


class Ollama:
    """A small pretend Ollama: remembers what was asked and whether the model is in memory."""

    def __init__(self, text=reply(GOOD_NUMBA), models=(MODEL,), stays=False):
        self.text, self.models, self.stays, self.loaded, self.seen = text, models, stays, False, []

    def __call__(self, method, path, raw, timeout):
        self.seen.append((path, json.loads(raw) if raw else {}))
        return 200, json.dumps(self.answer(path))

    def answer(self, path):
        if path == "/api/tags":
            return {"models": [{"name": m} for m in self.models]}
        if path == "/api/ps":
            return {"models": [{"name": MODEL}] if self.loaded else []}
        if path == "/api/generate":
            self.loaded = self.stays
            return {"done": True}
        self.loaded = True
        return {"message": {"content": self.text}, "prompt_eval_count": 900, "eval_count": 400, "done_reason": "stop"}


def client_for(fake) -> LocalClient:
    return LocalClient(get_settings(), send=fake)


@pytest.mark.security
@pytest.mark.parametrize("url", ["https://apihub.agnes-ai.com/v1", "http://192.168.1.20:11434", "http://0.0.0.0:11434",
                                 "http://127.0.0.1.evil.com", "http://localhost@evil.com", "file:///etc/passwd", "",
                                 "http://user:pw@127.0.0.1:11434", "http://127.0.0.1:x"])
def test_only_this_computer_is_accepted(url):
    with pytest.raises(LocalModelError, match="must be this computer"):
        local_url(url)


def test_this_computer_is_accepted():
    for url in ("http://127.0.0.1:11434", "http://localhost:11434/", "http://[::1]:11434"):
        assert local_url(url) == url.rstrip("/")


@pytest.mark.security
def test_over_real_http_no_key_no_proxy_and_no_redirect(monkeypatch):
    """A real server on this computer sees every byte we send."""
    secret, seen, fake = "sk-test-must-never-be-sent-0123456789", [], Ollama()

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            seen.append((self.path, str(self.headers), raw))
            body = json.dumps(fake.answer(self.path)).encode()
            self.send_response(302 if self.path == "/moved" else 200)
            self.send_header("Location", "http://example.com/")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        do_POST = do_GET

        def log_message(self, *a):
            pass
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        monkeypatch.setenv("AGNES_API_KEY", secret)
        monkeypatch.setenv("http_proxy", "http://127.0.0.1:9")      # a proxy that would break the call if used
        monkeypatch.setenv("AGNES_LOCAL_URL", f"http://127.0.0.1:{srv.server_port}")
        c = LocalClient()
        c.check()
        assert c.chat("writer", [{"role": "user", "content": "hi"}]).text
        c.release()
        with pytest.raises(LocalModelError, match="HTTP 302"):
            c._call("GET", "/moved")
    finally:
        srv.shutdown()
        srv.server_close()
    assert len(seen) >= 5 and secret not in repr(seen) and "authorization" not in repr(seen).lower()


def test_a_reply_is_labelled_free_and_asks_for_room_for_the_whole_prompt():
    fake = Ollama()
    r = client_for(fake).chat("writer", [{"role": "user", "content": "hi"}])
    assert r.model == f"{MODEL} (local)" and is_local(r.model) and r.cost_usd == 0
    assert (r.prompt_tokens, r.completion_tokens) == (900, 400)
    assert fake.seen[-1][1]["options"]["num_ctx"] >= 12_000 and fake.seen[-1][1]["stream"] is False
    assert not is_local("agnes-3.0-flash") and not is_local("human edit") and not is_local(None)


def test_clear_messages_when_it_cannot_be_used():
    with pytest.raises(LocalModelError, match="ollama pull"):
        client_for(Ollama(models=())).check()

    def off(*a):
        raise ConnectionRefusedError("refused")
    with pytest.raises(LocalModelError, match="Open the Ollama app") as e:
        client_for(off).check()
    assert explain_api_error(e.value) == str(e.value)       # not wrapped as an Agnes failure
    with pytest.raises(LocalModelError, match="could not read"):
        client_for(lambda *a: (200, "<html>")).check()
    with time_budget(30), pytest.raises(LocalModelError, match="Too little time"):
        client_for(Ollama()).chat("writer", [])


def run_local(fake, store, bench):
    return run_pipeline(load_spec("softmax"), client_for(fake), store, ["float32"], seed=3, benchmark=bench,
                        max_repairs=0)


def test_the_model_is_out_of_memory_before_timing_and_the_run_says_who_wrote_it(tmp_path):
    fake, loaded = Ollama(), []

    def bench(*a, **k):
        loaded.append(fake.loaded)
        return BenchResult(ok=True, speedup=2.0, speedup_ci95=(1.9, 2.1), significant=True)
    with closing(Store(str(tmp_path / "t.db"))) as store:
        res = run_local(fake, store, bench)
        assert res.status == "awaiting_review" and loaded and not any(loaded)
        assert "on this laptop, not by Agnes" in res.notes[0]
        assert {r.source for r in store.latest_results()} == {"local"}      # never Agnes's row on the board


def test_a_model_that_stays_in_memory_stops_the_run(tmp_path, monkeypatch):
    monkeypatch.setattr("agneskernel.local_client.time.sleep", lambda s: None)
    monkeypatch.setattr(LocalClient.release, "__defaults__", (0.01,))
    with closing(Store(str(tmp_path / "t.db"))) as store:
        res = run_local(Ollama(stays=True), store, lambda *a, **k: pytest.fail("timed anyway"))
    assert res.status == "error" and "timed fairly" in res.error


def test_running_out_of_time_is_a_rejection_not_an_error(tmp_path, monkeypatch):
    """As for Agnes: a round that cannot finish is not started, and the run keeps its failed kernels."""
    monkeypatch.setattr(LocalClient, "min_round_s", 10_000)
    with closing(Store(str(tmp_path / "t.db"))) as store:
        res = run_pipeline(load_spec("softmax"), client_for(Ollama(text="no code")), store, ["float32"], seed=3,
                           budget_s=200, max_repairs=3)
    assert res.status == "rejected" and "time budget after 1 round" in res.error


def test_repairs_may_vary_more_than_first_tries():
    fake = Ollama()
    for role in ("writer", "repair"):
        client_for(fake).chat(role, [])
    first, repair = (body["options"]["temperature"] for path, body in fake.seen if path == "/api/chat")
    assert first < repair


def test_certificates_name_the_models_that_really_wrote_it():
    def used(*models):
        return models_used([{"round": n, "model": m} for n, m in models], "agnes-w", "agnes-r")
    assert used((0, "agnes-3.0-flash"), (1, "agnes-2.5-flash")) == ("agnes-3.0-flash", "agnes-2.5-flash")
    assert used((0, f"{MODEL} (local)")) == (f"{MODEL} (local)",) * 2      # not credited to Agnes
    assert used((0, "agnes-3.0-flash"), (1, "human edit")) == ("agnes-3.0-flash", "agnes-r")


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setenv("AGNES_DB_PATH", str(tmp_path / "t.db"))
    with TestClient(server.app, client=("127.0.0.1", 50000)) as c:
        yield c


def test_the_app_never_switches_by_itself_and_offers_the_button(app, monkeypatch):
    def no_internet():
        raise AssertionError("the local model was used without being asked for")

    class Down:
        def chat(self, *a):
            raise type("APIConnectionError", (Exception,), {})("no route")
    monkeypatch.setattr(server, "local_factory", no_internet)
    monkeypatch.setattr(server, "client_factory", Down)
    run_id = app.post("/runs", json={"operator": "softmax", "dtype": "float32"}).json()["run_id"]
    page = app.get(f"/runs/{run_id}/page").text
    assert "Could not reach Agnes" in page and 'id="use-local"' in page and 'dtype: "float32"' in page


def test_a_missing_local_model_is_reported_before_a_run_is_made(app, monkeypatch):
    def missing():
        raise LocalModelError("Ollama is not running. Open the Ollama app, then try again.")
    monkeypatch.setattr(server, "local_factory", missing)
    res = app.post("/runs", json={"operator": "softmax", "local": True})
    assert res.status_code == 503 and "Open the Ollama app" in res.json()["detail"] and app.get("/runs").json() == []


def test_a_local_run_in_the_app(app, monkeypatch):
    fake = Ollama(text="no code here")
    monkeypatch.setattr(server, "local_factory", lambda: client_for(fake))
    monkeypatch.setattr(server, "client_factory", lambda: pytest.fail("called Agnes"))
    monkeypatch.setenv("AGNES_MAX_REPAIR_ROUNDS", "0")
    run_id = app.post("/runs", json={"operator": "softmax", "dtype": "float32", "local": True}).json()["run_id"]
    page = app.get(f"/runs/{run_id}/page").text
    assert f"{MODEL} (local)" in page and "not by Agnes" in page and 'id="use-local"' not in page
    assert "This laptop" in app.get("/board").text
