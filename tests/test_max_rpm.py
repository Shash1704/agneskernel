"""--max-rpm: requests to Agnes are spaced out process-wide, retries included."""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import pytest

from agneskernel import cli
from agneskernel.agnes_client import AgnesClient, AgnesThrottleError, RateLimiter, explain_api_error
from agneskernel.budget import time_budget
from agneskernel.config import get_settings


class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


def reply():
    usage = SimpleNamespace(prompt_tokens=1, completion_tokens=1, completion_tokens_details=None)
    msg = SimpleNamespace(content="```python\ndef kernel(x):\n    return x\n```")
    return SimpleNamespace(usage=usage, choices=[SimpleNamespace(message=msg, finish_reason="stop")])


def client(rpm, clock, sleeps, transport=None):
    settings = dataclasses.replace(get_settings(), api_key="test", max_rpm=rpm)

    def sleep(s):
        sleeps.append(s)
        clock.t += s

    return AgnesClient(settings, transport=transport or (lambda m, msgs: reply()), sleep=sleep,
                       limiter=RateLimiter(clock))


def test_limiter_spaces_requests_evenly():
    clock = Clock()
    lim = RateLimiter(clock)
    assert [lim.reserve(30) for _ in range(3)] == [0.0, 2.0, 4.0]
    clock.t += 10  # idle time is not banked: after a pause the next request goes at once
    assert lim.reserve(30) == 0.0


def test_zero_means_no_throttle():
    lim = RateLimiter(Clock())
    assert all(lim.reserve(0) == 0.0 for _ in range(5))


def test_client_waits_between_calls():
    clock, sleeps = Clock(), []
    c = client(60, clock, sleeps)
    for _ in range(3):
        c.chat("writer", [{"role": "user", "content": "hi"}])
    assert sleeps == [1.0, 1.0]


def test_retries_count_toward_the_limit():
    clock, sleeps = Clock(), []
    calls = []

    class Busy(Exception):
        status_code = 503
        response = None

    def transport(model, msgs):
        calls.append(clock.t)
        if len(calls) == 1:
            raise Busy()
        return reply()

    c = client(6, clock, sleeps, transport)  # one request every 10 s
    c.chat("writer", [])
    assert calls[1] - calls[0] >= 10.0  # the retry waited for its slot, not just the backoff


def test_throttle_never_overruns_the_run_budget():
    clock, sleeps = Clock(), []
    c = client(1, clock, sleeps)  # one request a minute
    with time_budget(30):
        c.chat("writer", [])
        with pytest.raises(AgnesThrottleError) as e:
            c.chat("writer", [])
    assert "--max-rpm" in explain_api_error(e.value)


def test_cli_rejects_a_negative_limit(capsys):
    assert cli.main(["run", "softmax", "--max-rpm", "-1"]) == 2
    assert "--max-rpm must be" in capsys.readouterr().out
