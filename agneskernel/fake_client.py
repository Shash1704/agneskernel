"""Stand-ins for AgnesClient that never touch the network.

FakeAgnesClient: scripted replies for offline tests ("fake:" model names).
ReplayClient:    the model replies RECORDED in a saved run, returned in order, so the
                 rest of the pipeline (safety, sandbox, gate, benchmark) re-runs for real
                 with no internet ("replay:" model names). Tokens and cost are the
                 recorded ones from the original API calls.
"""

from __future__ import annotations

from agneskernel.agnes_client import AgnesReply, Role
from agneskernel.config import get_settings


class FakeAgnesClient:
    def __init__(self, replies: list[str], tokens: tuple[int, int] = (100, 50)) -> None:
        """An empty-string reply simulates a reasoning model cut off at the token limit."""
        self._replies = list(replies)
        self._tokens = tokens
        self.calls: list[tuple[Role, list[dict[str, str]]]] = []
        s = get_settings()
        self._models = {"writer": f"fake:{s.writer_model}", "repair": f"fake:{s.repair_model}"}

    def chat(self, role: Role, messages: list[dict[str, str]]) -> AgnesReply:
        if not self._replies:
            raise RuntimeError("FakeAgnesClient ran out of scripted replies")
        self.calls.append((role, messages))
        text = self._replies.pop(0)
        return AgnesReply(
            text=text, model=self._models[role], role=role,
            prompt_tokens=self._tokens[0], completion_tokens=self._tokens[1], cost_usd=0.0,
            finish_reason="stop" if text else "length",
        )


class ReplayClient:
    def __init__(self, recorded_attempts: list[dict]) -> None:
        # A person's edits are not model replies, so they are not part of a replay.
        self._queue = [a for a in recorded_attempts if a["model"] != "human edit"]
        self.calls: list[tuple[Role, list[dict[str, str]]]] = []

    def round_size(self, rnd: int) -> int:
        """How many candidates the recorded run had in this round (the pipeline asks for as many)."""
        return sum(a["round"] == rnd for a in self._queue)

    def chat(self, role: Role, messages: list[dict[str, str]]) -> AgnesReply:
        if not self._queue:
            raise RuntimeError("the recorded run has no more model replies to replay")
        a = self._queue.pop(0)
        self.calls.append((role, messages))
        return AgnesReply(
            text=a["response"], model=f"replay:{a['model']}", role=role,
            prompt_tokens=a["prompt_tokens"], completion_tokens=a["completion_tokens"],
            cost_usd=a["cost_usd"], finish_reason=a.get("finish_reason"),
            reasoning_tokens=a.get("reasoning_tokens") or 0,
        )
