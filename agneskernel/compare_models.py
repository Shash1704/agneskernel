"""Model comparison (M11): is the cheaper repair model good enough?

For each operator we do N full runs with each pairing and compare them:

    "3.0 + 2.5 repair"   agnes-3.0-flash writes, agnes-2.5-flash repairs   (our default)
    "3.0 for both"       agnes-3.0-flash writes and repairs

and report, per pairing: first-try pass rate (the writer's kernel accepted with no repair),
pass rate within the repair budget, average repair rounds used, and cost. Every run is a
normal run (same gate, same benchmark) logged to its own database, so any number can be
traced back to its attempts.

Fairness: the two pairings alternate (A, B, A, B, ...) so a slow API hour or a warm laptop
affects both alike. The writer is the same model in both, so first-try pass rates should
only differ by chance; the comparison that matters is what happens after a failure. With
small N the rates are noisy: the report always states n, and we never call a difference
"better" without saying how many runs it rests on.

This calls the real Agnes API: N x 2 runs per operator, each up to 1 + max_repairs requests.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Callable
from pathlib import Path

from pydantic import BaseModel

from agneskernel.agnes_client import ChatClient
from agneskernel.config import Settings
from agneskernel.pipeline import Benchmark, run_pipeline
from agneskernel.results import results_dir, stamp
from agneskernel.spec import load_spec
from agneskernel.store import Store


class Pairing(BaseModel):
    label: str
    writer_model: str
    repair_model: str


class PairingStats(BaseModel):
    operator: str
    pairing: str
    writer_model: str
    repair_model: str
    n: int = 0                       # runs that reached a verdict (API errors are not counted)
    api_errors: int = 0
    first_try_pass: int = 0
    passed: int = 0                  # accepted within the repair budget (awaiting_review)
    repair_rounds: list[int] = []    # rounds used by each counted run
    cost_usd: float = 0.0
    tokens: int = 0
    run_ids: list[int] = []

    @property
    def first_try_rate(self) -> float | None:
        return self.first_try_pass / self.n if self.n else None

    @property
    def pass_rate(self) -> float | None:
        return self.passed / self.n if self.n else None

    @property
    def mean_rounds(self) -> float | None:
        return sum(self.repair_rounds) / len(self.repair_rounds) if self.repair_rounds else None

    @property
    def cost_per_run(self) -> float | None:
        return self.cost_usd / self.n if self.n else None


def pairings(settings: Settings) -> list[Pairing]:
    w, r = settings.writer_model, settings.repair_model
    return [Pairing(label=f"{_short(w)} + {_short(r)} repair", writer_model=w, repair_model=r),
            Pairing(label=f"{_short(w)} for both", writer_model=w, repair_model=w)]


def _short(model: str) -> str:
    return model.removeprefix("agnes-").removesuffix("-flash")


def settings_for(settings: Settings, p: Pairing) -> Settings:
    """Settings for one pairing. A model used for repair is priced as that model."""
    if p.repair_model == settings.writer_model:
        return dataclasses.replace(settings, repair_model=p.repair_model,
                                   repair_price_in=settings.writer_price_in,
                                   repair_price_out=settings.writer_price_out)
    return dataclasses.replace(settings, writer_model=p.writer_model, repair_model=p.repair_model)


def compare(operators: list[str], n: int, settings: Settings, store: Store,
            client_factory: Callable[[Settings], ChatClient], benchmark: Benchmark,
            on_run: Callable[[str, Pairing, int, str], None] | None = None) -> list[PairingStats]:
    """Run N runs per pairing per operator, alternating pairings. Returns one entry per
    operator x pairing. `on_run(operator, pairing, run_id, status)` reports progress."""
    if n < 1:
        raise ValueError("n must be at least 1")
    pairs = pairings(settings)
    stats = {(op, p.label): PairingStats(operator=op, pairing=p.label, writer_model=p.writer_model,
                                         repair_model=p.repair_model) for op in operators for p in pairs}
    for op in operators:
        spec = load_spec(op)
        for _ in range(n):
            for p in pairs:
                s = settings_for(settings, p)
                result = run_pipeline(spec, client_factory(s), store, list(spec.dtypes),
                                      max_repairs=s.max_repair_rounds, timeout_s=s.sandbox_timeout_s,
                                      benchmark=benchmark, budget_s=s.run_budget_s or None)
                st = stats[(op, p.label)]
                st.run_ids.append(result.run_id)
                st.cost_usd += result.total_cost
                st.tokens += sum(result.total_tokens)
                if result.status == "error":
                    st.api_errors += 1
                else:
                    st.n += 1
                    first = result.attempts[0] if result.attempts else None
                    st.first_try_pass += bool(first and first.failure_type is None and first.code)
                    st.passed += result.status == "awaiting_review"
                    st.repair_rounds.append(max((a.round for a in result.attempts), default=0))
                if on_run:
                    on_run(op, p, result.run_id, result.status)
    return list(stats.values())


def save(stats: list[PairingStats], machine: str, db_path: str, path: Path | None = None) -> Path:
    path = path or results_dir() / "compare_models.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [{**s.model_dump(), "first_try_rate": s.first_try_rate, "pass_rate": s.pass_rate,
             "mean_rounds": s.mean_rounds, "cost_per_run": s.cost_per_run} for s in stats]
    path.write_text(json.dumps({"generated_at": stamp(), "machine": machine, "db": Path(db_path).name,
                                "rows": rows}, indent=1) + "\n")
    return path


def load(path: Path | None = None) -> dict | None:
    path = path or results_dir() / "compare_models.json"
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text())
        return data if isinstance(data.get("rows"), list) else None
    except ValueError:
        return None
