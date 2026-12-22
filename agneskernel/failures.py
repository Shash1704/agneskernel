"""The fixed vocabulary of ways a candidate can fail. Shared by safety, sandbox, gate,
pipeline and the repair prompt, so the same word means the same thing everywhere."""

from typing import Literal

FailureType = Literal["syntax", "compile", "runtime", "timeout", "safety", "accuracy", "sanity", "slower"]

# How far a kernel got through the checks. Used to pick which failed candidate to repair, and to
# decide whether a repair made progress (M16).
_REACHED = {"syntax": 0, "safety": 1, "compile": 2, "timeout": 3, "runtime": 3, "accuracy": 4, "sanity": 5, "slower": 6}
ACCEPTED = 7


def how_far(failure_type: str | None, gated: bool = False) -> int:
    """0 (no readable code) .. 6 (correct but not faster), 7 = accepted. A runtime failure
    AFTER the accuracy gate happened in the benchmark, so it got past accuracy."""
    if failure_type is None:
        return ACCEPTED
    if failure_type == "runtime" and gated:
        return _REACHED["sanity"]
    return _REACHED[failure_type]
