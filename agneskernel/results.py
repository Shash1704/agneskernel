"""Turn stored gate and benchmark evidence into results-board rows (`ResultRow`, M11).

One function, `make_row`, is used for Agnes runs (from the SQLite store) and for external
kernels (from `cli verify-external`'s saved results), so both kinds of row follow the same
rules. The rule that matters most is working rule 5: a speedup is put on the board only if,
in the same run, the kernel passed the gate, passed the sanity check, and its 95% CI for the
speedup lies above 1x. Otherwise `speedup` is None and `note` says why.

Runs benchmarked before M13 have no CI. They keep the rule they were reviewed under
(speedup > 1) and their note says "no confidence interval".
"""

from __future__ import annotations

import json
import math
import os
from datetime import UTC, datetime
from pathlib import Path

from agneskernel.config import PACKAGE_DIR
from agneskernel.types import ResultRow

# Saved results that are not runs in the database: external kernels and the model comparison.
# Committed (like redteam/latest.json) so the board and the static site can show them.
RESULTS_DIR = PACKAGE_DIR.parent / "results"

# Statuses whose kernel passed the gate and was faster: awaiting_review / approved for Agnes
# runs, "verified" for external kernels (they have no review step).
VERIFIED = {"awaiting_review", "approved", "verified"}
FINISHED_SKIP = {"queued", "running", "error"}   # no verdict about the kernel (error = API/budget/crash)

STATUS_NOTES = {
    "no_significant_speedup": "no significant speedup: the 95% CI includes 1x",
    "rejected_slower": "verified within tolerance, but slower than the baseline",
    "rejected": "no kernel passed the checks",
    "rejected_by_reviewer": "rejected by the reviewer",
    "rejected_sanity": "sanity check failed: faster than this machine allows",
    "not_benchmarked": "verified within tolerance, not benchmarked (--no-bench)",
}


def _finite(values) -> list[float]:
    return [float(v) for v in values if v is not None and isinstance(v, int | float) and math.isfinite(v)]


def _max(values) -> float | None:
    vals = _finite(values)
    return max(vals) if vals else None


def gate_metrics(gate: dict | None, dtype: str) -> dict:
    """Worst max-abs, rel-L2 and ULP errors over this dtype's hidden cases."""
    cases = [c for c in (gate or {}).get("cases", []) if c.get("name", "").startswith(f"{dtype}/")]
    return {"max_abs": _max(c.get("max_abs") for c in cases),
            "rel_l2": _max(c.get("rel_l2") for c in cases),
            "max_ulp_cand": _max(c.get("max_ulp_cand") for c in cases),
            "max_ulp_base": _max(c.get("max_ulp_base") for c in cases)}


def bench_case(bench: dict | None, dtype: str) -> dict | None:
    if not bench or not bench.get("ok"):
        return None
    return next((c for c in bench.get("cases") or [] if c.get("dtype") == dtype), None)


def verified_speedup(status: str, bench: dict | None, dtype: str) -> tuple[float | None, str]:
    """(speedup, note). The speedup is None unless rule 5 holds for this dtype."""
    if status not in VERIFIED:
        return None, STATUS_NOTES.get(status, status.replace("_", " "))
    case = bench_case(bench, dtype)
    if case is None:
        return None, "not benchmarked"
    if bench.get("suspicious"):
        return None, f"sanity check failed: {bench.get('suspicious_reason') or 'faster than this machine allows'}"
    ci = case.get("speedup_ci95")
    if ci is None:   # benchmarked before M13
        return (case["speedup"], "benchmarked before M13: no confidence interval") if case["speedup"] > 1 else \
            (None, "not faster")
    if ci[0] <= 1.0:
        return None, f"no significant speedup: 95% CI {ci[0]:.2f}-{ci[1]:.2f}x includes 1x"
    return case["speedup"], ""


def _roof(case: dict | None) -> dict | None:
    if not case:
        return None
    out = {}
    for side, key in (("baseline", "baseline_roof"), ("kernel", "candidate_roof")):
        r = case.get(key)
        if r and r.get("intensity", 0) > 0 and r.get("achieved_gflops", 0) > 0:
            out[side] = {"intensity": r["intensity"], "gflops": r["achieved_gflops"]}
    return out or None


def make_row(*, operator: str, dtype: str, source: str, status: str, gate: dict | None, bench: dict | None,
             first_try_pass: bool = False, repair_rounds: int = 0, tokens: int = 0, cost_usd: float = 0.0,
             run_id: int = 0, machine: str = "", created_at: str = "") -> ResultRow:
    speedup, note = verified_speedup(status, bench, dtype)
    case = bench_case(bench, dtype) if speedup is not None else None
    roof = (case or {}).get("candidate_roof") or {}
    return ResultRow(
        operator=operator, dtype=dtype, source=source, status=status,
        first_try_pass=first_try_pass, repair_rounds=repair_rounds,
        speedup=speedup, **gate_metrics(gate, dtype),
        energy_saving_pct=(bench or {}).get("energy_saving_pct") if speedup is not None else None,
        tokens=tokens, cost_usd=cost_usd, run_id=run_id,
        machine=machine or (bench or {}).get("machine") or "",
        speedup_ci95=tuple(case["speedup_ci95"]) if case and case.get("speedup_ci95") else None,
        pct_of_roofline=roof.get("pct_of_roofline"),
        roof=_roof(case), note=note, created_at=created_at,
    )


def results_dir() -> Path:
    return Path(os.environ.get("AGNES_RESULTS_DIR", RESULTS_DIR))


def stamp() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


def save_external(verdicts, machine: str) -> Path:
    """Save `verify-external` results (Verdicts with gate/bench evidence) for the board."""
    rows = [make_row(operator=v.operator, dtype=d, source=v.name.split("/")[0], status=v.status,
                     gate=v.gate, bench=v.bench, machine=machine, created_at=stamp())
            for v in verdicts if v.operator and v.status
            for d in sorted({c["name"].split("/")[0] for c in (v.gate or {}).get("cases", [])})]
    path = results_dir() / "external.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"generated_at": stamp(), "machine": machine,
                                "rows": [r.model_dump(mode="json") for r in rows]}, indent=1) + "\n")
    return path


def load_external() -> list[ResultRow]:
    path = results_dir() / "external.json"
    if not path.exists():
        return []
    try:
        return [ResultRow.model_validate(r) for r in json.loads(path.read_text())["rows"]]
    except (ValueError, KeyError):   # a damaged file must not break the board
        return []
