"""Does the repair memory help? (M16) The same runs with the memory off and on.

Design, and what the numbers can and cannot say:
  * One thing changes: whether repair prompts contain similar past repairs. Both arms use one
    candidate per round (not best-of-N) and the same models, gate, benchmark and repair limit.
  * The arms alternate, and swap order each repetition (off on, on off, ...), so a slow API hour
    or a warm laptop affects both alike.
  * The memory only touches REPAIR prompts, so the first-try pass rate cannot depend on it. It is
    reported as a control: whatever gap it shows is chance, and a similar gap in the other
    numbers means nothing either.
  * The fair number is "of the runs whose first kernel failed, how many were repaired".
  * The memory starts with what `start_from` holds (repairs of earlier runs) and grows during
    the experiment, from memory-on runs only. Repairs of the same operator are in it: that is how
    the memory is meant to work, so this measures re-use, not generalisation to new operators.
Rates come with n and a 95% Wilson interval: with small n those intervals are wide, and say so.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from pathlib import Path

from pydantic import BaseModel

from agneskernel import memory
from agneskernel.agnes_client import ChatClient
from agneskernel.compare_models import PairingStats, tally
from agneskernel.config import Settings
from agneskernel.pipeline import Benchmark, run_pipeline
from agneskernel.results import results_dir, stamp
from agneskernel.spec import load_spec
from agneskernel.store import Store

ARMS = ("memory off", "memory on")


class ArmTotals(BaseModel):
    """One arm over all operators."""
    arm: str
    n: int
    first_try: int
    within_budget: int
    needed_repair: int
    repaired: int
    api_errors: int
    cost_usd: float


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float] | None:
    """95% interval for a rate k/n. Unlike p +- z*sqrt(p(1-p)/n) it stays inside 0-1 and does
    not collapse to a point at 0/n or n/n, which small samples hit all the time."""
    if n == 0:
        return None
    p, d = k / n, 1 + z * z / n
    mid = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(mid - half, 0.0), min(mid + half, 1.0)


def run_experiment(operators: list[str], n: int, settings: Settings, store: Store,
                   client_factory: Callable[[Settings], ChatClient], benchmark: Benchmark,
                   on_run: Callable[[str, str, int, str], None] | None = None) -> list[PairingStats]:
    """N runs per operator and arm. Returns one entry per operator x arm."""
    if n < 1:
        raise ValueError("n must be at least 1")
    stats = {(op, arm): PairingStats(operator=op, pairing=arm, writer_model=settings.writer_model,
                                     repair_model=settings.repair_model) for op in operators for arm in ARMS}
    for rep in range(n):                    # repetitions outside: the memory has time to fill
        for op in operators:
            spec = load_spec(op)
            for arm in ARMS if rep % 2 == 0 else ARMS[::-1]:
                result = run_pipeline(spec, client_factory(settings), store, list(spec.dtypes),
                                      max_repairs=settings.max_repair_rounds, timeout_s=settings.sandbox_timeout_s,
                                      benchmark=benchmark, budget_s=settings.run_budget_s or None,
                                      memory=arm == "memory on")
                tally(stats[(op, arm)], result)
                if on_run:
                    on_run(op, arm, result.run_id, result.status)
    return list(stats.values())


def totals(stats: list[PairingStats]) -> list[ArmTotals]:
    out = []
    for arm in ARMS:
        mine = [s for s in stats if s.pairing == arm]
        n, first, passed = (sum(getattr(s, f) for s in mine) for f in ("n", "first_try_pass", "passed"))
        out.append(ArmTotals(arm=arm, n=n, first_try=first, within_budget=passed, needed_repair=n - first,
                             repaired=passed - first, api_errors=sum(s.api_errors for s in mine),
                             cost_usd=sum(s.cost_usd for s in mine)))
    return out


def prompts_with_examples(store: Store, stats: list[PairingStats]) -> tuple[int, int]:
    """(repair prompts in the memory-on arm, how many of them contained at least one example)."""
    rows = [a for s in stats if s.pairing == "memory on" for rid in s.run_ids for a in store.attempts(rid)
            if a["round"] > 0]
    return len(rows), sum(bool(a["memory_json"]) for a in rows)


def verdict(tot: list[ArmTotals]) -> str:
    """One honest sentence about the difference, from Fisher's exact test."""
    from scipy.stats import fisher_exact

    off, on = tot
    if not off.needed_repair or not on.needed_repair:
        return "No conclusion: at least one arm had no run that needed a repair, so the memory had nothing to change."
    p = float(fisher_exact([[on.repaired, on.needed_repair - on.repaired],
                            [off.repaired, off.needed_repair - off.repaired]])[1])
    text = (f"Of the runs that needed a repair, {on.repaired}/{on.needed_repair} were repaired with the memory and "
            f"{off.repaired}/{off.needed_repair} without (Fisher's exact test p = {p:.2f}). ")
    if p >= 0.05:
        return text + "This is not evidence of a difference: n is too small to tell."
    return text + ("The memory helped." if on.repaired * off.needed_repair > off.repaired * on.needed_repair
                   else "The memory made it worse.")


def copy_memory(src: Path, dst: Store) -> int:
    """Start the experiment's memory with what the main run log can teach.
    (That log's own memory is brought up to date first; its runs are only read.)"""
    if not src.exists():
        return 0
    source = Store(src)
    try:
        memory.rebuild(source)
        # Attempt and run ids of another database: negative, so they cannot clash with this one's.
        return sum(dst.add_repair({**{k: v for k, v in r.items() if k != "id"}, "run_id": -r["run_id"],
                                   "from_attempt": -r["from_attempt"], "to_attempt": -r["to_attempt"]})
                   for r in source.repairs())
    finally:
        source.close()


def save(stats: list[PairingStats], machine: str, db_path: str, started_with: int, prompts: tuple[int, int],
         path: Path | None = None) -> Path:
    path = path or results_dir() / "memory_experiment.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    tot = totals(stats)
    path.write_text(json.dumps({
        "generated_at": stamp(), "machine": machine, "db": Path(db_path).name, "started_with": started_with,
        "repair_prompts": prompts[0], "with_examples": prompts[1], "verdict": verdict(tot),
        "totals": [{**t.model_dump(), "first_try_ci": wilson(t.first_try, t.n),
                    "within_budget_ci": wilson(t.within_budget, t.n),
                    "repaired_ci": wilson(t.repaired, t.needed_repair)} for t in tot],
        "rows": [s.model_dump() for s in stats]}, indent=1) + "\n")
    return path


def load(path: Path | None = None) -> dict | None:
    path = path or results_dir() / "memory_experiment.json"
    try:
        data = json.loads(path.read_text())
        return data if len(data.get("totals", [])) == 2 else None
    except (OSError, ValueError):
        return None
