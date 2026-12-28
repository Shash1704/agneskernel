"""Emergency backup writer: a small model on this laptop (Ollama), for when there is no internet.

Agnes is the product's writer. This is used only when a person asks for it (a button, or `--local`);
nothing ever switches to it by itself. Everything after the writing is unchanged: the same safety
scan, sandbox, hidden tests, benchmark and human approval, because none of them trusts the writer.

  * The address must be this computer. Anything else is refused, so "local" is always true.
  * The Agnes key is never sent to it.
  * Its model name ends in " (local)" wherever it is stored: runs, board, certificate.
  * It is taken out of memory before any kernel is timed; otherwise it would slow the benchmark.

Ollama's own API is used, not its OpenAI-style one, because that one ignores the context size and
would silently cut off our prompts.
"""

from __future__ import annotations

import http.client
import ipaddress
import json
import time
from collections.abc import Callable
from typing import Any
from urllib.parse import urlsplit

from agneskernel.agnes_client import AgnesReply, LocalModelError, Role
from agneskernel.budget import bounded, remaining
from agneskernel.config import Settings, get_settings
from agneskernel.redact import storable

# send(method, path, JSON body or None, timeout in seconds) -> (HTTP status, reply text)
Send = Callable[[str, str, "bytes | None", float], tuple[int, str]]

MARK = " (local)"
CONTEXT_TOKENS = 12288      # our longest repair prompts are about 6,000 tokens
ANSWER_TOKENS = 3072        # a kernel for two number types is about 1,000
CALL_S = 150.0
# How freely it may vary. At 0.2 it answered repair requests with the same broken code, word for word.
TEMPERATURE = {"writer": 0.2, "repair": 0.8}
KEEP_FOR_CHECKS_S = 60.0    # of the run's time, left for testing what was written


def is_local(model: str | None) -> bool:
    return bool(model) and model.endswith(MARK)


def local_url(url: str) -> str:
    """The address, only if it is this computer."""
    parts = urlsplit(url)
    host = parts.hostname or ""
    try:
        port = parts.port       # raises for one that is not a number, like ip_address for a name
        here = port != 0 and (host == "localhost" or ipaddress.ip_address(host).is_loopback)
    except ValueError:
        here = False
    if parts.scheme != "http" or not here or parts.username or parts.password:
        raise LocalModelError("AGNES_LOCAL_URL must be this computer, for example http://127.0.0.1:11434.")
    return url.rstrip("/")


def _http_send(url: str) -> Send:
    """Python's own HTTP client: it follows no redirects and ignores proxy settings, so a prompt cannot
    be carried off this computer."""
    parts = urlsplit(url)

    def send(method: str, path: str, body: bytes | None, timeout: float) -> tuple[int, str]:
        conn = http.client.HTTPConnection(parts.hostname, parts.port or 80, timeout=timeout)
        try:
            conn.request(method, path, body=body, headers={"Content-Type": "application/json"} if body else {})
            r = conn.getresponse()
            return r.status, r.read().decode("utf-8", errors="replace")
        finally:
            conn.close()
    return send


class LocalClient:
    """Same `chat` as AgnesClient. One request at a time: a laptop writes three kernels no faster together."""

    parallel = False
    local = True        # the pipeline writes this into the run's notes
    min_round_s = KEEP_FOR_CHECKS_S + 15        # with less time than this left, no new round starts

    def __init__(self, settings: Settings | None = None, send: Send | None = None) -> None:
        self.settings = settings or get_settings()
        self._send = send or _http_send(local_url(self.settings.local_url))

    def _call(self, method: str, path: str, body: dict | None = None, timeout: float = 10) -> dict[str, Any]:
        model = self.settings.local_model
        try:
            status, text = self._send(method, path, json.dumps(body).encode() if body else None, timeout)
        except TimeoutError:
            raise LocalModelError("The model on this laptop took too long.") from None
        except (OSError, http.client.HTTPException):
            raise LocalModelError("Ollama is not running. Open the Ollama app, then try again.") from None
        if status == 404:
            raise LocalModelError(f"The model is not on this laptop. With internet, run: ollama pull {model}")
        if status != 200:
            raise LocalModelError(f"Ollama could not answer (HTTP {status}): {text[:200]}")
        try:
            data = json.loads(text)
        except ValueError:
            data = None
        if not isinstance(data, dict):
            raise LocalModelError("Ollama sent something we could not read.")
        return data

    def check(self) -> None:
        """Raise unless Ollama is running and has the model. Quick: nothing is loaded."""
        names = {m.get("name") for m in self._call("GET", "/api/tags").get("models") or []}
        model = self.settings.local_model
        if model not in names and f"{model}:latest" not in names:
            raise LocalModelError(f"The model is not on this laptop. With internet, run: ollama pull {model}")

    def chat(self, role: Role, messages: list[dict[str, str]]) -> AgnesReply:
        left = remaining()
        if left is not None and left < KEEP_FOR_CHECKS_S + 10:
            raise LocalModelError("Too little time was left to write another kernel.")
        seconds = bounded(CALL_S) if left is None else min(CALL_S, left - KEEP_FOR_CHECKS_S)
        d = self._call("POST", "/api/chat", {
            "model": self.settings.local_model, "messages": messages, "stream": False, "keep_alive": "2m",
            "options": {"num_ctx": CONTEXT_TOKENS, "num_predict": ANSWER_TOKENS, "temperature": TEMPERATURE[role]},
        }, timeout=seconds)
        return AgnesReply(
            text=storable((d.get("message") or {}).get("content") or ""), model=self.settings.local_model + MARK,
            role=role, prompt_tokens=int(d.get("prompt_eval_count") or 0),
            completion_tokens=int(d.get("eval_count") or 0), cost_usd=0.0, finish_reason=d.get("done_reason"),
        )

    def release(self, wait_s: float = 20.0) -> None:
        """Take the model out of memory, and wait until it is out, so it cannot disturb the timing."""
        self._call("POST", "/api/generate", {"model": self.settings.local_model, "keep_alive": 0}, timeout=wait_s)
        end = time.monotonic() + wait_s
        while any(m.get("name") == self.settings.local_model for m in self._call("GET", "/api/ps").get("models") or []):
            if time.monotonic() > end:
                raise LocalModelError("The model on this laptop did not leave memory, so nothing can be timed fairly.")
            time.sleep(0.2)
