"""R11: a whole run must finish in under 5 minutes, so every slow step shares one deadline.

The pipeline opens `time_budget(300)`; the Agnes call, the backoff waits, the sandbox and the
benchmark each ask `bounded(their_own_timeout)` and never wait past the run's deadline. A
context variable (not a parameter) keeps the fake clients and fake benchmarks unchanged, and
each server worker thread gets its own deadline.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

_deadline: ContextVar[float | None] = ContextVar("run_deadline", default=None)


@contextmanager
def time_budget(seconds: float | None) -> Iterator[None]:
    """Everything inside shares a deadline `seconds` from now (None = no limit)."""
    token = _deadline.set(time.monotonic() + seconds if seconds else None)
    try:
        yield
    finally:
        _deadline.reset(token)


def remaining() -> float | None:
    """Seconds left before the deadline, or None outside a budget."""
    d = _deadline.get()
    return None if d is None else d - time.monotonic()


def bounded(timeout_s: float, floor_s: float = 1.0) -> float:
    """A step's own timeout, shortened so it ends by the run's deadline."""
    r = remaining()
    return timeout_s if r is None else max(min(timeout_s, r), floor_s)
