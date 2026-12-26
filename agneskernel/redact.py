"""Remove secrets from any text before it is stored, shown in the browser or sent to a model.

R9: the API key stays on the server. The key is only ever read from the environment by
AgnesClient, but text from outside our control (API error messages, a candidate kernel's
stderr) could still carry it, whole or in part. Every such text passes through `redact`.
"""

from __future__ import annotations

import os
import re

MASK = "[redacted]"

# Key-shaped tokens even when we do not know the exact value (e.g. a partly masked key
# echoed in an API error such as "Incorrect API key provided: sk-ab****cd").
_PATTERNS = [
    re.compile(r"\bsk-[A-Za-z0-9_\-*.]{6,}"),
    re.compile(r"(?i)(bearer\s+)[A-Za-z0-9_\-*.=]{6,}"),
    re.compile(r"(?i)(api[_-]?key[\"']?\s*[:=]\s*[\"']?)[^\s\"',]+"),
]


def storable(text: str) -> str:
    """Text the database can hold: half a character (a lone surrogate, which a model's reply or a program's
    output can contain) becomes "?" instead of an error that would end the whole run."""
    return text.encode("utf-8", "replace").decode("utf-8")


def redact(text: str | None, key: str | None = None) -> str:
    """Replace the configured key (and anything key-shaped) with [redacted]."""
    if not text:
        return text or ""
    text = storable(text)
    key = key if key is not None else os.environ.get("AGNES_API_KEY")
    if key and len(key) >= 8:
        text = text.replace(key, MASK)
        # A long fragment of the key (e.g. a truncated echo) is still a leak.
        for n in (24, 16):
            if len(key) > n:
                for i in range(0, len(key) - n + 1, 4):
                    text = text.replace(key[i:i + n], MASK)
    for pat in _PATTERNS:
        text = pat.sub(lambda m: (m.group(1) if m.re.groups else "") + MASK, text)
    return text
