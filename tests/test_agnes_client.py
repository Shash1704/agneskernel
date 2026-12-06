"""Offline tests for the Agnes client: retry policy, token + cost accounting. No network."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from agneskernel.agnes_client import AgnesClient, AgnesConfigError, backoff_delay
from agneskernel.config import get_settings


class FakeStatusError(Exception):
    def __init__(self, status_code: int):
        super().__init__(f"HTTP {status_code}")
        self.status_code = status_code


def fake_response(text="```python\ndef kernel(x):\n    return x\n```", p=1000, c=500):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
        usage=SimpleNamespace(prompt_tokens=p, completion_tokens=c),
    )


def make_client(responses, **overrides):
    """Transport that raises/returns items from `responses` in order."""
    calls, sleeps = [], []
    items = iter(responses)

    def transport(model, messages):
        calls.append(model)
        item = next(items)
        if isinstance(item, Exception):
            raise item
        return item

    settings = replace(get_settings(), writer_price_in=0.05, writer_price_out=0.15, **overrides)
    return AgnesClient(settings, transport=transport, sleep=sleeps.append), calls, sleeps


def test_cost_and_tokens_recorded():
    client, calls, _ = make_client([fake_response(p=2_000_000, c=1_000_000)])
    r = client.chat("writer", [{"role": "user", "content": "hi"}])
    assert (r.prompt_tokens, r.completion_tokens) == (2_000_000, 1_000_000)
    assert r.cost_usd == pytest.approx(2 * 0.05 + 1 * 0.15)
    assert calls == [client.settings.writer_model]


def test_repair_role_uses_repair_model_and_price():
    client, calls, _ = make_client([fake_response()], repair_price_in=0.0, repair_price_out=0.0)
    r = client.chat("repair", [])
    assert calls == [client.settings.repair_model] and r.cost_usd == 0.0


def test_retries_429_and_503_then_succeeds():
    client, calls, sleeps = make_client([FakeStatusError(429), FakeStatusError(503), fake_response()])
    r = client.chat("writer", [])
    assert r.retries == 2 and len(calls) == 3 and len(sleeps) == 2
    assert all(0 <= s <= client.settings.backoff_cap_s for s in sleeps)


def test_gives_up_after_max_retries():
    client, calls, _ = make_client([FakeStatusError(429)] * 10)
    with pytest.raises(FakeStatusError):
        client.chat("writer", [])
    assert len(calls) == client.settings.max_retries + 1


def test_non_retryable_error_raises_immediately():
    client, calls, _ = make_client([FakeStatusError(401), fake_response()])
    with pytest.raises(FakeStatusError):
        client.chat("writer", [])
    assert len(calls) == 1


def test_backoff_is_capped():
    assert all(backoff_delay(20, cap_s=30.0) <= 30.0 for _ in range(100))


def test_missing_key_gives_clear_error():
    with pytest.raises(AgnesConfigError, match="AGNES_API_KEY"):
        AgnesClient(replace(get_settings(), api_key=None))


def test_finish_reason_and_reasoning_tokens_recorded():
    resp = fake_response(text="", p=1800, c=4096)
    resp.choices[0].finish_reason = "length"
    resp.usage.completion_tokens_details = SimpleNamespace(reasoning_tokens=4096)
    client, _, _ = make_client([resp])
    r = client.chat("repair", [])
    assert r.text == "" and r.finish_reason == "length" and r.reasoning_tokens == 4096


def test_default_output_limit_leaves_room_after_reasoning():
    assert get_settings().max_output_tokens >= 16384
