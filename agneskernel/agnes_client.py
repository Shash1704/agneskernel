"""Thin wrapper around the Agnes AI chat API (OpenAI-compatible).

Responsibilities:
  * call /chat/completions through the official `openai` package with our base_url,
  * retry HTTP 429/503 with bounded exponential backoff + jitter (free tier ~30 req/min);
    also 502/504 and dropped connections, which are just as temporary. A server's Retry-After
    is honoured (never beyond the cap). Worst case per call: max_retries x cap = 5 x 30 s,
  * record prompt/completion tokens from every reply and turn them into a USD cost,
  * pace requests to at most `max_rpm` per minute across the whole process (--max-rpm), so a
    batch of runs stays under the free-tier limit instead of relying on 429s to slow it down.

The network call is injectable (`transport`), so tests and the offline demo can use a
fake without touching the internet. The API key is read from Settings, never hardcoded.
"""

from __future__ import annotations

import random
import threading
import time
from collections.abc import Callable
from typing import Any, Literal, Protocol

from pydantic import BaseModel

from agneskernel.budget import bounded, remaining
from agneskernel.config import Settings, get_settings
from agneskernel.redact import redact, storable

Role = Literal["writer", "repair"]
# 429 = rate limited, 503 = overloaded (the R10 pair); 502/504 = a gateway blip on the way there.
RETRYABLE_STATUS = {429, 502, 503, 504}

# transport(model, messages) -> an OpenAI-style ChatCompletion object
Transport = Callable[[str, list[dict[str, str]]], Any]


class AgnesReply(BaseModel):
    text: str
    model: str
    role: Role
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    retries: int = 0
    retry_wait_s: float = 0.0          # total time spent backing off before this reply
    finish_reason: str | None = None   # "stop" = finished; "length" = cut off at max tokens
    reasoning_tokens: int = 0          # hidden thinking tokens (already inside completion_tokens)


class ChatClient(Protocol):
    """Anything with this method can drive the pipeline (real client or a fake)."""

    def chat(self, role: Role, messages: list[dict[str, str]]) -> AgnesReply: ...


class AgnesConfigError(RuntimeError):
    pass


class LocalModelError(RuntimeError):
    """The backup model on this laptop (local_client.py) cannot be used; the message says what to do."""


class AgnesThrottleError(RuntimeError):
    """Waiting for the next request slot (--max-rpm) would overrun the run's time budget."""


class RateLimiter:
    """Spaces request STARTS at least 60 / max_rpm seconds apart, process-wide.

    One shared instance (RATE_LIMITER) covers every client in the process, so parallel
    server runs and retries all count toward the same per-minute limit. `reserve` books
    the next slot and returns how long the caller must wait for it."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._next = 0.0
        self._lock = threading.Lock()

    def reserve(self, max_rpm: float) -> float:
        if max_rpm <= 0:  # 0 = no throttle
            return 0.0
        with self._lock:
            now = self._clock()
            start = max(now, self._next)
            self._next = start + 60.0 / max_rpm
            return start - now


RATE_LIMITER = RateLimiter()


def explain_api_error(exc: Exception, settings: Settings | None = None) -> str:
    """Turn an API exception into one sentence someone can act on during a live demo.
    The API's own error text can echo the key (or part of it), so the result is redacted."""
    s = settings or get_settings()
    return redact(_explain(exc, s), s.api_key)


def _explain(exc: Exception, s: Settings) -> str:
    status = getattr(exc, "status_code", None)
    offline_tip = "For an offline demo use: python -m agneskernel.cli replay <run_id or file>."
    if status in (401, 403):
        return f"Agnes rejected the API key (HTTP {status}). Check AGNES_API_KEY in .env."
    if status == 404:
        return (f"Agnes returned 404: the model name or base URL is wrong. Check AGNES_WRITER_MODEL "
                f"({s.writer_model}), AGNES_REPAIR_MODEL ({s.repair_model}) and AGNES_BASE_URL ({s.base_url}).")
    if status == 429:
        return (f"Agnes rate limit still exceeded after {s.max_retries} retries. Wait a minute and try "
                f"again. {offline_tip}")
    if status is not None and status >= 500:
        return f"Agnes server error (HTTP {status}); the service may be down. {offline_tip}"
    if status is not None:
        return f"Agnes refused the request (HTTP {status}): {str(exc)[:300]}"
    name = type(exc).__name__
    if isinstance(exc, LocalModelError):
        return str(exc)
    if isinstance(exc, AgnesThrottleError):
        return f"{exc} Raise --max-rpm (or AGNES_MAX_RPM) or start fewer runs at once."
    if "Timeout" in name:
        return f"Agnes did not answer in time. {offline_tip}"
    if "Connection" in name:
        return f"Could not reach Agnes at {s.base_url}. Check the internet connection. {offline_tip}"
    return f"Agnes API call failed: {name}: {str(exc)[:300]}"


def backoff_delay(attempt: int, cap_s: float, base_s: float = 1.0) -> float:
    """'Full jitter' backoff: uniform in [0, min(cap, base * 2^attempt)].
    Jitter spreads retries out so parallel clients don't hammer the API in lockstep."""
    return random.uniform(0.0, min(cap_s, base_s * (2 ** attempt)))


def retry_after_s(exc: Exception) -> float | None:
    """Seconds the server asked us to wait (Retry-After / retry-after-ms headers), if any."""
    headers = getattr(getattr(exc, "response", None), "headers", None) or {}
    try:
        if headers.get("retry-after-ms") is not None:
            return max(float(headers["retry-after-ms"]) / 1000, 0.0)
        if headers.get("retry-after") is not None:
            return max(float(headers["retry-after"]), 0.0)
    except (TypeError, ValueError):  # an HTTP-date or junk: fall back to our own backoff
        return None
    return None


def is_retryable(exc: Exception) -> bool:
    """Temporary failures only. A timeout is NOT retried: each try may already have waited
    minutes for a long reasoning reply, and retrying would blow the 5-minute run budget (R11)."""
    status = getattr(exc, "status_code", None)
    if status is not None:
        return status in RETRYABLE_STATUS
    name = type(exc).__name__
    return "Connection" in name and "Timeout" not in name


def _openai_transport(settings: Settings) -> Transport:
    from openai import OpenAI  # imported lazily so offline tests never need network setup

    if not settings.api_key:
        raise AgnesConfigError("AGNES_API_KEY is not set. Copy .env.example to .env and add your key.")
    # max_retries=0: we do our own retry policy below so it is visible and testable.
    # timeout=300: long reasoning can take minutes.
    client = OpenAI(api_key=settings.api_key, base_url=settings.base_url, max_retries=0, timeout=300)

    def call(model: str, messages: list[dict[str, str]]) -> Any:
        # Never wait longer than the run has left (R11); 300 s alone is the per-call ceiling.
        return client.with_options(timeout=bounded(300)).chat.completions.create(
            model=model, messages=messages, temperature=0.2, max_tokens=settings.max_output_tokens,
        )

    return call


class AgnesClient:
    parallel = True     # chat() may be called from several threads: best-of-N asks at once (M16)

    def __init__(
        self,
        settings: Settings | None = None,
        transport: Transport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        limiter: RateLimiter | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._transport = transport or _openai_transport(self.settings)
        self._sleep = sleep
        self._limiter = limiter or RATE_LIMITER

    def _wait_for_slot(self) -> None:
        """Block until this process may send another request (--max-rpm)."""
        wait = self._limiter.reserve(self.settings.max_rpm)
        if wait <= 0:
            return
        left = remaining()
        if left is not None and wait >= left:
            raise AgnesThrottleError(
                f"The --max-rpm limit ({self.settings.max_rpm:g} requests/min) means the next request "
                f"could only start in {wait:.0f} s, after the run's time budget ends.")
        self._sleep(wait)

    def _model_and_prices(self, role: Role) -> tuple[str, float, float]:
        s = self.settings
        if role == "writer":
            return s.writer_model, s.writer_price_in, s.writer_price_out
        return s.repair_model, s.repair_price_in, s.repair_price_out

    def chat(self, role: Role, messages: list[dict[str, str]]) -> AgnesReply:
        model, price_in, price_out = self._model_and_prices(role)
        retries, waited = 0, 0.0
        while True:
            self._wait_for_slot()  # every try, retries included, counts toward --max-rpm
            try:
                resp = self._transport(model, messages)
                break
            except Exception as exc:  # the SDK raises APIStatusError subclasses carrying .status_code
                if not is_retryable(exc) or retries >= self.settings.max_retries:
                    raise
                cap = self.settings.backoff_cap_s
                delay = backoff_delay(retries, cap)
                asked = retry_after_s(exc)
                if asked is not None:  # the server knows best when it will have room again
                    delay = min(max(delay, asked), cap)
                left = remaining()
                if left is not None and delay >= left:  # waiting would overrun the run budget (R11)
                    raise
                self._sleep(delay)
                waited += delay
                retries += 1

        usage = getattr(resp, "usage", None)
        p_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
        c_tok = int(getattr(usage, "completion_tokens", 0) or 0)
        details = getattr(usage, "completion_tokens_details", None)
        r_tok = int(getattr(details, "reasoning_tokens", 0) or 0)
        choice = resp.choices[0]
        # Only the answer (`content`) is used; the model's thinking (`reasoning_content`) is
        # never parsed for code nor sent back in a repair prompt.
        text = storable(choice.message.content or "")
        cost = p_tok * price_in / 1e6 + c_tok * price_out / 1e6
        return AgnesReply(
            text=text, model=model, role=role,
            prompt_tokens=p_tok, completion_tokens=c_tok, cost_usd=cost, retries=retries, retry_wait_s=round(waited, 2),
            finish_reason=getattr(choice, "finish_reason", None), reasoning_tokens=r_tok,
        )
