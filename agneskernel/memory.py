"""Repair memory (M16): show the repair model how similar failures were fixed before.

What is remembered: one row per repair that made progress, i.e. the next kernel got further
through the checks than the one it replaced. A row holds the operator, failure type, error text,
residual summary and the code diff, all derived from the attempts already in the run log, so
`learn` can also fill the memory from older runs (`cli memory --rebuild`).

What is never remembered: fixes checked by the gate before M12 (it was weaker, so they may fail
today's), human edits, and anything from a run its reviewer rejected.

Retrieval: TF-IDF vectors + cosine similarity in plain NumPy. Each past failure becomes a bag of
words; words found in few failures (`cgutils`) count more than words found in all (`error`);
the k most similar past failures win. No embedding model, no new dependency, and the score can be
explained on a whiteboard. Numbers are ignored: a residual of 3e-4 and one of 5e-4 are alike.
"""

from __future__ import annotations

import difflib
import json
import re

import numpy as np
from pydantic import BaseModel

from agneskernel.failures import how_far
from agneskernel.prompts import scrub_paths
from agneskernel.redact import redact
from agneskernel.store import Store, _now

TOP_K = 3
MIN_SIMILARITY = 0.15      # below this the texts share little more than boilerplate
MAX_ROWS = 1000            # newest repairs compared per lookup
TEXT_LIMIT = 1500
DIFF_LIMIT = 1800          # characters of diff per example: three fit easily in a prompt
WORD = re.compile(r"[A-Za-z_][A-Za-z_0-9]+")


class Repair(BaseModel):
    id: int = 0
    run_id: int
    from_attempt: int
    to_attempt: int
    operator: str
    failure_type: str
    error: str
    residual: str
    diff: str
    outcome: str            # "fixed" (accepted) or "advanced to <next failure type>"
    created_at: str = ""
    similarity: float = 0.0


# --- learning -------------------------------------------------------------------------------

def make_diff(old: str, new: str) -> str:
    lines = list(difflib.unified_diff(old.splitlines(), new.splitlines(), "before", "after", lineterm="", n=2))
    out, size = [], 0
    for line in lines:
        size += len(line) + 1
        if size > DIFF_LIMIT:
            out.append("... (diff cut here)")
            break
        out.append(line)
    return "\n".join(out)


def _gated_since_m12(attempt: dict) -> bool:
    cases = json.loads(attempt["gate_json"] or "{}").get("cases", [])
    return any(c.get("check") for c in cases)


def _clean(text: str) -> str:
    text = redact(scrub_paths(text or "")).strip()
    return text if len(text) <= TEXT_LIMIT else "..." + text[-TEXT_LIMIT:]


def learn(store: Store, run_id: int) -> int:
    """Remember this run's repairs that made progress (the best one per failed kernel).
    Safe to call again: a failed attempt is remembered once. Returns how many were added."""
    run = store.get_run(run_id)
    if run is None or run["status"] == "rejected_by_reviewer":
        return 0
    rows = [a for a in store.attempts(run_id) if a["model"] != "human edit"]
    by_id = {a["id"]: a for a in rows}
    best: dict[int, dict] = {}
    for i, a in enumerate(rows):
        # Runs from before M16 have no base_id; they had one attempt per round.
        base = by_id.get(a["base_id"]) if a["base_id"] else (rows[i - 1] if i and a["round"] else None)
        if base is None or not base["code"] or not a["code"] or not base["failure_type"]:
            continue
        reached = how_far(a["failure_type"], bool(a["gate_json"]))
        if reached <= how_far(base["failure_type"], bool(base["gate_json"])):
            continue
        if a["gate_json"] and not _gated_since_m12(a):
            continue
        now = best.get(base["id"])
        rank = (reached, a["id"] == run["final_attempt_id"])
        if now is None or rank > now["rank"]:
            best[base["id"]] = {"rank": rank, "attempt": a}
    added = 0
    for base_id, found in best.items():
        base, a = by_id[base_id], found["attempt"]
        error = _clean(base["error"])
        added += store.add_repair(Repair(
            run_id=run_id, from_attempt=base_id, to_attempt=a["id"], operator=run["operator"],
            failure_type=base["failure_type"], error=error,
            residual=error if base["failure_type"] == "accuracy" else "",
            diff=make_diff(base["code"], a["code"]), created_at=_now(),
            outcome="fixed" if a["failure_type"] is None else f"advanced to {a['failure_type']}",
        ).model_dump(exclude={"id", "similarity"}))
    return added


def rebuild(store: Store) -> int:
    """Fill the memory from every run in the log."""
    return sum(learn(store, r["id"]) for r in store.list_runs(limit=1_000_000))


# --- retrieval ------------------------------------------------------------------------------

def words(operator: str, failure_type: str, error: str) -> list[str]:
    """The failure as a bag of words. The type and operator are repeated: they matter more
    than any single word of a traceback."""
    return [f"type={failure_type}"] * 3 + [f"op={operator}"] * 2 + [w.lower() for w in WORD.findall(error)]


def cosine_scores(query: list[str], docs: list[list[str]]) -> np.ndarray:
    """TF-IDF cosine similarity of the query with each document.

    tf  = 1 + log(count) in the text;  idf = log((1 + N) / (1 + texts containing it)) + 1."""
    if not docs:
        return np.zeros(0)
    vocab = {w: i for i, w in enumerate(sorted({w for d in [query, *docs] for w in d}))}
    counts = np.zeros((len(docs) + 1, len(vocab)))
    for row, doc in enumerate([query, *docs]):
        for w in doc:
            counts[row, vocab[w]] += 1
    n = len(docs) + 1
    idf = np.log((1 + n) / (1 + (counts > 0).sum(axis=0))) + 1
    tf = np.where(counts > 0, 1 + np.log(np.maximum(counts, 1)), 0)
    v = tf * idf
    norms = np.linalg.norm(v, axis=1)
    norms[norms == 0] = 1
    v /= norms[:, None]
    return v[1:] @ v[0]


def similar(store: Store, operator: str, failure_type: str, error: str, k: int = TOP_K,
            exclude_run: int | None = None) -> list[Repair]:
    """The k past repairs whose failure looks most like this one, best first."""
    past = [Repair(**r) for r in store.repairs(MAX_ROWS) if r["run_id"] != exclude_run]
    if not past:
        return []
    scores = cosine_scores(words(operator, failure_type, _clean(error)),
                           [words(p.operator, p.failure_type, p.error) for p in past])
    out: list[Repair] = []
    for i in np.argsort(-scores, kind="stable"):
        if len(out) == k or scores[i] < MIN_SIMILARITY:
            break
        if all(past[i].diff != o.diff for o in out):       # the same fix twice teaches nothing
            out.append(past[i].model_copy(update={"similarity": round(float(scores[i]), 3)}))
    return out


def as_prompt(repairs: list[Repair]) -> str:
    """The examples as text for the repair prompt ("" when there are none)."""
    if not repairs:
        return ""
    parts = ["Similar failures that were repaired before. They are examples of what worked, possibly for another "
             "operator: use the idea, do not copy them blindly."]
    for i, r in enumerate(repairs, 1):
        reason = r.error if len(r.error) <= 400 else "..." + r.error[-400:]
        parts.append(f"Example {i} (operator {r.operator}, failure type {r.failure_type}, {r.outcome}):\n{reason}\n"
                     f"```diff\n{r.diff}\n```")
    return "\n\n".join(parts) + "\n"
