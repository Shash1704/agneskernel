"""The fixed vocabulary of ways a candidate can fail. Shared by safety, sandbox, gate,
pipeline and the repair prompt, so the same word means the same thing everywhere."""

from typing import Literal

FailureType = Literal["syntax", "compile", "runtime", "timeout", "safety", "accuracy", "sanity", "slower"]
