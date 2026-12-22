"""The messages of the fleet, and the one function that checks a kernel on a machine.

A Bundle is one approved kernel: its code, its signed certificate, and the hashes of the
operator definition the coordinator uses. A FleetResult is what one machine found.

Trust, in both directions:
  * The machine running the kernel trusts nobody but its OWN copy of keys/public.pem. The
    signature and the SHA-256 of the code are checked before anything runs; a bundle that
    fails is `refused` and never executed. The operator's reference and hidden cases come from
    the machine's own checkout, never over the network: only signed kernel code travels.
  * The coordinator treats a result as a claim by that machine. It is validated strictly here,
    and the page says "reported by". Nothing signs results, so the fleet is evidence from
    teammates' laptops, not a second certificate.
"""

from __future__ import annotations

import json
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from agneskernel.certify import _spec_hashes, verify_dir

OFFLINE_FORMAT = "agneskernel-fleet-results/1"
SAFE_NAME = r"^[a-z][a-z0-9_]{0,39}$"     # an operator name: it becomes a folder and a module name
Sha = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
Short = Annotated[str, Field(max_length=200)]
WorkerId = Annotated[str, Field(pattern=r"^[0-9a-f]{32}$")]
Operator = Annotated[str, Field(pattern=SAFE_NAME)]
DType = Literal["float32", "float64"]
# verified     accurate, and significantly faster on this machine
# not_faster   accurate, but no significant speedup on this machine
# accurate     accurate; timing was switched off (--no-bench)
# failed       wrong (gate, relation, crash) or impossibly fast (sanity)
# refused      never run: bad certificate, or this checkout checks something different
# error        the machine could not finish the check; says nothing about the kernel
Status = Literal["verified", "not_faster", "accurate", "failed", "refused", "error"]


class Strict(BaseModel):
    """Data from another machine: no unknown keys, no NaN or infinity."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class WorkerInfo(Strict):
    name: str = Field(min_length=1, max_length=60)
    cpu: Short                      # roofline.machine_name(): CPU model, cores, OS
    cores: int = Field(ge=1, le=4096)
    os: Short
    python: Short
    numpy: Short
    numba: Short


class Bundle(Strict):
    operator: Operator
    dtype: DType
    kernel: str = Field(max_length=100_000)
    certificate: dict               # the signed document: {"certificate": ..., "signature": ...}
    spec_sha256: Sha
    module_sha256: Sha


class FleetResult(Strict):
    operator: Operator
    dtype: DType
    kernel_sha256: Sha
    status: Status
    detail: str = Field(default="", max_length=2000)
    seed: int | None = Field(default=None, ge=0, lt=2**63)
    cases_passed: int = Field(default=0, ge=0, le=100_000)
    cases_total: int = Field(default=0, ge=0, le=100_000)
    relations_held: int = Field(default=0, ge=0, le=1000)
    relations_total: int = Field(default=0, ge=0, le=1000)
    max_ulp_cand: float | None = Field(default=None, ge=0)
    max_ulp_base: float | None = Field(default=None, ge=0)
    speedup: float | None = Field(default=None, gt=0)
    speedup_ci95: tuple[float, float] | None = None
    mann_whitney_p: float | None = Field(default=None, ge=0, le=1)
    threads: int | None = Field(default=None, ge=1, le=4096)
    duration_s: float = Field(default=0.0, ge=0)

    @model_validator(mode="after")
    def _claims_are_consistent(self) -> FleetResult:
        """A speedup only ever travels with a kernel that passed the gate and the sanity check,
        and "verified" only with the evidence for it (CLAUDE.md rule 5)."""
        timed = self.status in ("verified", "not_faster")
        if self.speedup is not None and not timed:
            raise ValueError(f"a '{self.status}' result cannot carry a speedup")
        if self.cases_passed > self.cases_total or self.relations_held > self.relations_total:
            raise ValueError("more checks passed than were run")
        if self.status in ("verified", "not_faster", "accurate") and (
                self.cases_total == 0 or self.cases_passed < self.cases_total
                or self.relations_held < self.relations_total):
            raise ValueError(f"'{self.status}' needs every case and relation to pass")
        if self.speedup_ci95 is not None and (self.speedup is None or self.speedup_ci95[0] > self.speedup_ci95[1]):
            raise ValueError("the confidence interval does not fit the speedup")
        if self.status == "verified" and (self.speedup_ci95 is None or self.speedup_ci95[0] <= 1.0):
            raise ValueError("'verified' needs a 95% confidence interval above 1x")
        return self


class OfflineResults(Strict):
    """The file `cli fleet-run --out` writes and the /fleet page accepts."""

    format: Literal["agneskernel-fleet-results/1"] = OFFLINE_FORMAT
    worker_id: WorkerId
    worker: WorkerInfo
    generated_at: Short
    results: list[FleetResult] = Field(max_length=500)


def load_bundle(folder: Path) -> Bundle:
    """The bundle for one kernels/approved/<op>/<dtype>/ folder (its certificate is not checked here)."""
    op, dtype = folder.parent.name, folder.name
    spec_sha, module_sha = _spec_hashes(op)
    return Bundle(operator=op, dtype=dtype, kernel=(folder / "kernel.py").read_bytes().decode("utf-8"),
                  certificate=json.loads((folder / "certificate.json").read_text(encoding="utf-8")),
                  spec_sha256=spec_sha, module_sha256=module_sha)


def _refusal(b: Bundle) -> str | None:
    """Why this machine must not run the bundle, or None. Uses the same check as `verify-cert`."""
    with tempfile.TemporaryDirectory(prefix="agneskernel_fleet_") as tmp:
        folder = Path(tmp) / b.operator / b.dtype      # both names were validated: no path tricks
        folder.mkdir(parents=True)
        (folder / "kernel.py").write_bytes(b.kernel.encode("utf-8"))
        (folder / "certificate.json").write_text(json.dumps(b.certificate), encoding="utf-8")
        check = verify_dir(folder)
    if not check.ok:
        return "certificate: " + "; ".join(check.problems)
    try:
        mine = _spec_hashes(b.operator)
    except Exception as e:  # unknown or broken operator in this checkout
        return f"this checkout has no usable operator '{b.operator}': {e}"
    if mine != (b.spec_sha256, b.module_sha256):
        return (f"this checkout defines '{b.operator}' differently from the coordinator, so the results "
                "would not be comparable. Run `git pull` on both machines")
    return None


def _first_line(text: str | None) -> str:
    from agneskernel.prompts import scrub_paths
    from agneskernel.redact import redact

    lines = [ln for ln in redact(scrub_paths(text or "")).splitlines() if ln.strip()]
    return (lines[0] if lines else "")[:500]


def check_bundle(b: Bundle, bench: bool = True, seed: int | None = None,
                 benchmark: Callable | None = None) -> FleetResult:
    """Verify one approved kernel on THIS machine: certificate, then the gate and the relations
    on fresh hidden inputs, then the benchmark. Never calls Agnes. Never raises."""
    from agneskernel.bench import run_benchmark
    from agneskernel.certify import sha256_text
    from agneskernel.inputs import generate_cases, new_seed
    from agneskernel.pipeline import apply_benchmark, evaluate_code
    from agneskernel.registry import get_operator

    start = time.monotonic()
    out: dict = {"operator": b.operator, "dtype": b.dtype, "kernel_sha256": sha256_text(b.kernel)}

    def done(status: str, detail: str = "") -> FleetResult:
        return FleetResult(**out, status=status, detail=detail[:2000], duration_s=round(time.monotonic() - start, 2))

    try:
        why_not = _refusal(b)
        if why_not:
            return done("refused", _first_line(why_not))
        out["seed"] = seed = new_seed() if seed is None else seed
        spec = get_operator(b.operator).spec
        ev = evaluate_code(b.kernel, spec, generate_cases(spec, seed, [b.dtype]), seed=seed)
        if ev.gate:
            worst = max((c for c in ev.gate.cases if c.max_ulp_cand is not None),
                        key=lambda c: c.max_ulp_cand, default=None)
            out |= {"cases_total": len(ev.gate.cases), "cases_passed": sum(c.passed for c in ev.gate.cases),
                    "relations_total": len(ev.gate.metamorphic), "relations_held": sum(ev.gate.metamorphic.values()),
                    "max_ulp_cand": worst.max_ulp_cand if worst else None,
                    "max_ulp_base": worst.max_ulp_base if worst else None}
        if not ev.passed:
            return done("failed", f"{ev.failure_type}: {_first_line(ev.error)}")
        if not bench:
            return done("accurate", "timing was switched off on this machine")
        ev = apply_benchmark(ev, (benchmark or run_benchmark)(b.kernel, spec, [b.dtype], seed,
                                                              with_single_thread=False))
        r = ev.bench
        if r is None or not r.ok:   # accurate, but no timing: the machine's problem, not the kernel's
            return done("error", f"accurate, but the benchmark did not finish: {_first_line(r.error if r else '')}")
        out["threads"] = r.threads
        if ev.failure_type == "sanity":
            return done("failed", f"sanity: {_first_line(ev.error)}")
        out |= {"speedup": r.speedup, "speedup_ci95": r.speedup_ci95, "mann_whitney_p": r.mann_whitney_p}
        return done("verified") if ev.passed else done("not_faster", "accurate, but no significant speedup here")
    except Exception as e:  # our bug or a broken install: report it, keep the worker alive
        base = {k: out[k] for k in ("operator", "dtype", "kernel_sha256")}
        return FleetResult(**base, status="error", detail=_first_line(f"{type(e).__name__}: {e}"),
                           duration_s=round(time.monotonic() - start, 2))

