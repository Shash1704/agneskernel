"""From what array size on is an approved kernel worth using?

Every certificate holds one speed, measured on a large array. On a tiny array, handing work to ten
threads costs more than the work itself, and NumPy wins. `cli sizes` finds out where that turns: it times
each approved kernel against its baseline on ever smaller arrays, with the same benchmark that decides on
approval, and saves the results for the board and for library.py, which uses NumPy below that size.

A kernel counts as faster "from" the smallest size at which it, and every larger size measured, has a
95% confidence interval above 1x. Sizes are compared in bytes moved, because that is one number for
every operator, whatever its inputs look like.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from pathlib import Path

from pydantic import BaseModel

from agneskernel.bench import run_sizes
from agneskernel.certify import approved_folders, sha256_file, verify_dir
from agneskernel.inputs import generate_cases, new_seed
from agneskernel.pipeline import evaluate_code
from agneskernel.registry import get_operator
from agneskernel.results import results_dir, stamp
from agneskernel.roofline import machine_name
from agneskernel.spec import OperatorSpec

STEPS = 8       # each step halves every dimension


class Point(BaseModel):
    shape: list[int]
    bytes_moved: int
    baseline_ns: float
    kernel_ns: float
    speedup: float
    ci95: tuple[float, float]


class KernelSizes(BaseModel):
    operator: str
    dtype: str
    kernel_sha256: str
    baseline: str
    threads: int | None
    points: list[Point]             # smallest first

    @property
    def faster_from(self) -> Point | None:
        """The smallest size from which the kernel is always clearly faster, or None if it never is."""
        found = None
        for p in reversed(self.points):
            if p.ci95[0] <= 1.0:
                break
            found = p
        return found


class SizeResults(BaseModel):
    machine: str
    generated_at: str
    kernels: list[KernelSizes]

    def find(self, operator: str, dtype: str, sha: str) -> KernelSizes | None:
        return next((k for k in self.kernels if (k.operator, k.dtype, k.kernel_sha256) == (operator, dtype, sha)), None)


def shapes_to_try(spec: OperatorSpec, steps: int = STEPS) -> list[list[int]]:
    """The benchmark shape, halved in every dimension again and again, smallest first. No dimension goes
    below the smallest one the operator is tested with (a stencil needs 3 rows)."""
    floor = [min(s[i] for s in spec.shapes) for i in range(len(spec.shape_names))]
    shapes = [[max(n >> k, low) for n, low in zip(spec.largest_shape, floor, strict=True)] for k in range(steps)]
    return sorted(map(list, {tuple(s) for s in shapes}), key=math.prod)


def measure(folder: Path, seed: int | None = None, threads: int | None = None) -> KernelSizes:
    """Time one approved kernel at every size. It must pass the certificate check and the accuracy gate
    first: a speed is only ever reported for a kernel that was right in the same run."""
    check = verify_dir(folder)
    if not check.ok:
        raise ValueError("; ".join(check.problems))
    code, spec = (folder / "kernel.py").read_text(encoding="utf-8"), get_operator(check.operator).spec
    seed = new_seed() if seed is None else seed
    ev = evaluate_code(code, spec, generate_cases(spec, seed, [check.dtype]), seed=seed)
    if not ev.passed:
        raise ValueError(f"no longer passes the accuracy gate: {ev.error.splitlines()[0]}")
    r = run_sizes(code, spec, check.dtype, shapes_to_try(spec), seed, threads)
    if not r.ok or any(c.wrong_calls for c in r.cases):
        raise ValueError(r.error.strip() or r.suspicious_reason or "wrong results while being timed")
    points = [Point(shape=c.shape, bytes_moved=c.bytes_moved, baseline_ns=c.baseline.median_ns,
                    kernel_ns=c.candidate.median_ns, speedup=c.speedup, ci95=c.speedup_ci95) for c in r.cases]
    return KernelSizes(operator=check.operator, dtype=check.dtype, kernel_sha256=sha256_file(folder / "kernel.py"),
                       baseline=spec.baseline, threads=r.threads, points=sorted(points, key=lambda p: p.bytes_moved))


def sizes_path() -> Path:
    return results_dir() / "sizes.json"


def measure_all(say: Callable[[str], None] = print) -> SizeResults:
    kernels = []
    for folder in approved_folders():
        try:
            kernels.append(measure(folder))
            say(describe(kernels[-1]))
        except ValueError as e:
            say(f"{folder.parent.name}/{folder.name}: skipped, {e}")
    out = SizeResults(machine=machine_name(), generated_at=stamp(), kernels=kernels)
    sizes_path().parent.mkdir(parents=True, exist_ok=True)
    sizes_path().write_text(out.model_dump_json(indent=1) + "\n")
    return out


def describe(k: KernelSizes) -> str:
    start, big = k.faster_from, k.points[-1]
    text = (f"clearly faster from {'x'.join(map(str, start.shape))} on" if start else "not clearly faster at any size")
    return f"{k.operator}/{k.dtype}: {text} ({big.speedup:.2f}x at {'x'.join(map(str, big.shape))})"


def approved_only(results: SizeResults | None) -> list[KernelSizes]:
    """The measurements that belong to today's approved kernels: a replaced kernel's speed says nothing
    about its successor."""
    now = {(f.parent.name, f.name, sha256_file(f / "kernel.py"))
           for f in approved_folders() if (f / "kernel.py").exists()}
    return [k for k in (results.kernels if results else []) if (k.operator, k.dtype, k.kernel_sha256) in now]


def load() -> SizeResults | None:
    """The saved measurements, or None if there are none (or the file is damaged)."""
    try:
        return SizeResults.model_validate(json.loads(sizes_path().read_text()))
    except (OSError, ValueError):
        return None
