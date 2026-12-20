"""Run planted bugs through the real checks and report where each one was caught.

Every file in `redteam/bugs/` is a broken kernel with header lines naming its operator,
the bug, and the stage that must catch it:

    safety  the static scan rejects it before it runs (failure type syntax or safety)
    gate    it runs, but the sandbox or accuracy gate fails it
            (failure type compile, runtime, timeout or accuracy)
    sanity  it passes the gate, but the benchmark shows it faster than the machine allows
            (roofline.py): it is not doing all of its work on every call

A bug counts as caught only at its EXPECTED stage: a bug meant for the gate that is
stopped by the safety scan tells us nothing about the gate. Each bug gets fresh hidden
inputs (a new seed), exactly like model-written code. M10 adds `cli redteam` and mutants.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from agneskernel.bench import run_benchmark
from agneskernel.config import PACKAGE_DIR
from agneskernel.headers import read_kernel_file
from agneskernel.inputs import generate_cases, new_seed
from agneskernel.pipeline import apply_benchmark, evaluate_code
from agneskernel.registry import get_operator

BUGS_DIR = PACKAGE_DIR / "redteam" / "bugs"
STAGE_OF = {"syntax": "safety", "safety": "safety",
            "compile": "gate", "runtime": "gate", "timeout": "gate", "accuracy": "gate",
            "sanity": "sanity"}
STAGES = ("safety", "gate", "sanity")


@dataclass(frozen=True)
class BugResult:
    file: str
    operator: str
    bug: str
    expect: str
    caught_at: str | None      # None = the bug slipped through every check
    failure_type: str | None
    seed: int

    @property
    def caught(self) -> bool:
        return self.caught_at == self.expect


def bug_files(bugs_dir: Path = BUGS_DIR) -> list[Path]:
    return sorted(p for p in bugs_dir.glob("*.py") if not p.name.startswith("_"))


def run_bug(path: Path, seed: int | None = None, timeout_s: int = 60) -> BugResult:
    code, h = read_kernel_file(path, ("OPERATOR", "BUG", "EXPECT"))
    expect = h["EXPECT"].strip().lower()
    if expect not in STAGES:
        raise ValueError(f"{path.name}: EXPECT must be one of {', '.join(STAGES)}, got '{expect}'")
    spec = get_operator(h["OPERATOR"]).spec
    seed = new_seed() if seed is None else seed
    ev = evaluate_code(code, spec, generate_cases(spec, seed), timeout_s=timeout_s, seed=seed)
    if ev.passed:  # only the benchmark can catch what is left: time it, like model code
        ev = apply_benchmark(ev, run_benchmark(code, spec, list(spec.dtypes), seed, warmup=2,
                                               with_single_thread=False))
    stage = None if ev.passed else STAGE_OF.get(ev.failure_type or "")
    return BugResult(path.name, spec.name, h["BUG"], expect, stage, ev.failure_type, seed)
