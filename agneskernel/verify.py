"""Re-verify kernels without calling Agnes: the CI kernel gate and `cli verify-external`.

`verify_approved` walks kernels/approved/<op>/<dtype>/ and, for each folder:
  1. checks the certificate: signed by keys/public.pem, kernel.py hash matches, right place, same operator
     definition as when it was approved.
     A folder that fails here is NOT executed: we never run code whose provenance is broken;
  2. re-runs the accuracy gate and the metamorphic relations on FRESH hidden inputs;
  3. unless --no-bench, re-benchmarks it. It must still be significantly faster than the
     baseline; on the SAME machine as the certificate it must also be within `margin`
     (default 15%) of the certified speedup. On another machine speeds are not comparable,
     so only "still significantly faster" is required (and the report says so).

Shared CI runners are too noisy for timing, so CI runs `cli verify --no-bench`.

`verify_external` runs every kernels/external/<source>/<operator>.py through the same
gate and benchmark (no certificates: those kernels were never approved). Its results are
saved (results.save_external) so the results board can show them next to Agnes's kernels.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from agneskernel.bench import run_benchmark
from agneskernel.certify import _spec_hashes, approved_folders, verify_dir
from agneskernel.config import PACKAGE_DIR
from agneskernel.headers import read_kernel_file
from agneskernel.inputs import generate_cases, new_seed
from agneskernel.pipeline import apply_benchmark, evaluate_code
from agneskernel.registry import get_operator
from agneskernel.roofline import machine_name

DEFAULT_MARGIN = 0.15
EXTERNAL_DIR = PACKAGE_DIR.parent / "kernels" / "external"


@dataclass
class Verdict:
    name: str                    # e.g. "softmax/float32" or "example/softmax.py"
    ok: bool = True
    stage: str = ""              # where it failed: certificate | gate | benchmark
    problems: list[str] = field(default_factory=list)
    speed: str = "not benchmarked"
    # verify-external only: what the results board needs (M11)
    operator: str = ""
    status: str = ""
    gate: dict | None = None
    bench: dict | None = None

    def fail(self, stage: str, problem: str) -> Verdict:
        self.ok, self.stage = False, self.stage or stage
        self.problems.append(problem)
        return self


def _gate(code: str, operator: str, dtypes: list[str], seed: int):
    spec = get_operator(operator).spec
    return spec, evaluate_code(code, spec, generate_cases(spec, seed, dtypes), seed=seed)


def check_approved(folder: Path, bench: bool = True, margin: float = DEFAULT_MARGIN,
                   seed: int | None = None) -> Verdict:
    v = Verdict(f"{folder.parent.name}/{folder.name}")
    cert = verify_dir(folder)
    if not cert.ok:
        for p in cert.problems:
            v.fail("certificate", p)
        return v  # never run code whose certificate does not check out
    payload = json.loads((folder / "certificate.json").read_text())["certificate"]
    # The certificate vouches for a kernel under the rules it was approved with. If the spec or the hidden
    # cases changed since (e.g. a looser tolerance), a person has to look again.
    if _spec_hashes(cert.operator) != (payload.get("spec_sha256"), payload.get("operator_module_sha256")):
        return v.fail("certificate", f"the definition of {cert.operator} (spec or operator module) changed since "
                                     "it was approved: review and approve it again")
    code = (folder / "kernel.py").read_text()
    seed = new_seed() if seed is None else seed
    spec, ev = _gate(code, cert.operator, [cert.dtype], seed)
    if not ev.passed:
        return v.fail("gate", f"seed {seed}: {(ev.error or ev.failure_type or '').splitlines()[0][:300]}")
    if not bench:
        return v
    ev = apply_benchmark(ev, run_benchmark(code, spec, [cert.dtype], seed, with_single_thread=False))
    b = ev.bench
    if b is None or not b.ok:
        return v.fail("benchmark", (ev.error or "benchmark failed").splitlines()[0])
    certified = (payload.get("performance") or {}).get("speedup")
    same_machine = (payload.get("machine") or {}).get("name") == machine_name()
    lo, hi = b.speedup_ci95 or (b.speedup, b.speedup)
    v.speed = f"{b.speedup:.2f}x (95% CI {lo:.2f}-{hi:.2f}), certified {certified:.2f}x" if certified else \
        f"{b.speedup:.2f}x"
    if not ev.passed:
        return v.fail("benchmark", ev.error.splitlines()[0][:300])
    if same_machine and certified and b.speedup < certified * (1 - margin):
        # One more measurement: a program that was busy for a moment is not a slower kernel. A real drop
        # shows up twice; the margin itself stays the same.
        again = run_benchmark(code, spec, [cert.dtype], seed, with_single_thread=False)
        if not again.ok or again.suspicious or again.speedup < certified * (1 - margin):
            second = f"{again.speedup:.2f}x" if again.ok and not again.suspicious else "no valid result"
            return v.fail("benchmark", f"speed dropped: {b.speedup:.2f}x, then {second}, vs {certified:.2f}x certified "
                                       f"(more than {margin:.0%} slower on the same machine, measured twice)")
        v.speed = (f"{again.speedup:.2f}x on a second measurement ({b.speedup:.2f}x on the first), "
                   f"certified {certified:.2f}x")
    if not same_machine:
        v.speed += " (certified on another machine: only 'still significantly faster' is checked)"
    return v


def verify_approved(bench: bool = True, margin: float = DEFAULT_MARGIN, root: Path | None = None) -> list[Verdict]:
    return [check_approved(f, bench, margin) for f in approved_folders(root)]


def verify_external(bench: bool = True, root: Path | None = None) -> list[Verdict]:
    from agneskernel.pipeline import final_status

    out = []
    for path in sorted((root or EXTERNAL_DIR).glob("*/*.py")):
        v = Verdict(f"{path.parent.name}/{path.name}")
        try:
            code, h = read_kernel_file(path, ("OPERATOR",))
            operator = h["OPERATOR"].strip()
            spec = get_operator(operator).spec
        except Exception as e:  # bad header or unknown operator: report, keep going
            out.append(v.fail("header", str(e)))
            continue
        v.operator = operator
        seed = new_seed()
        _, ev = _gate(code, operator, list(spec.dtypes), seed)
        v.gate = ev.gate.model_dump(mode="json") if ev.gate else None
        if not ev.passed:
            v.status = "rejected"
            out.append(v.fail("gate", f"seed {seed}: {(ev.error or ev.failure_type or '').splitlines()[0][:300]}"))
            continue
        v.status = "not_benchmarked"
        if bench:
            ev = apply_benchmark(ev, run_benchmark(code, spec, list(spec.dtypes), seed, with_single_thread=False))
            b = ev.bench
            v.bench = b.model_dump(mode="json") if b else None
            if b and b.ok and b.speedup_ci95:
                v.speed = f"{b.speedup:.2f}x (95% CI {b.speedup_ci95[0]:.2f}-{b.speedup_ci95[1]:.2f})"
            if ev.passed:
                v.status = "verified"
            else:
                v.status = {"sanity": "rejected_sanity", "slower": final_status(ev)}.get(ev.failure_type, "rejected")
                v.fail("benchmark", (ev.error or "").splitlines()[0][:300])
        out.append(v)
    return out
