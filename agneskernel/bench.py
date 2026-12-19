"""Fair benchmark: candidate kernel vs the reference (NumPy, or SciPy for CSR), same process.

Fairness rules (each one is something a judge may ask about):
  * Both run inside the SAME sandbox subprocess, on the SAME input array (largest shape).
  * OMP_NUM_THREADS and NUMBA_NUM_THREADS are set to the same value for that process.
  * On Linux the process is pinned to fixed cores (os.sched_setaffinity); elsewhere we
    record pinned=False and carry on.
  * 5 warm-up calls each first, so Numba's JIT compile time is never counted.
  * 30 timed calls each, INTERLEAVED (ref, cand, ref, cand...) so CPU frequency drift or
    background noise hits both equally; GC is disabled while timing (like `timeit`).
  * We report median, p10 and p90; speedup = baseline median / candidate median.
  * The run's speedup is the MINIMUM over dtypes (the conservative choice).
  * A speedup above 50x is flagged `suspicious` and needs a human look.
  * The decision uses the configured thread count, but we ALSO time both sides with
    1 thread (`single_thread`), because the reference runs on one core anyway: this
    separates "better code" from "more cores".

Only kernels that already passed the accuracy gate in the same run are benchmarked.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from pydantic import BaseModel

from agneskernel.budget import bounded, remaining
from agneskernel.inputs import benchmark_args
from agneskernel.sandbox import _limits, _truncate, describe_exit, minimal_env, save_args
from agneskernel.spec import OperatorSpec

SUSPICIOUS_SPEEDUP = 50.0
REFERENCE_HEADER = "import math\nimport numpy as np\n\n\n"

BENCH_RUNNER = r'''
"""Benchmark runner: time reference vs candidate on the same inputs, interleaved."""
import gc, importlib.util, json, os, sys, time, traceback
from pathlib import Path
import numpy as np

work = Path(sys.argv[1])
cfg = json.loads((work / "bench_config.json").read_text())

def finish(result):
    (work / "bench.json").write_text(json.dumps(result))
    sys.exit(0)

def load(name):
    spec = importlib.util.spec_from_file_location(name, work / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

pinned = False
if cfg["cores"] and hasattr(os, "sched_setaffinity"):
    os.sched_setaffinity(0, cfg["cores"])
    pinned = True

try:
    cand = load("candidate").kernel
    ref = getattr(load("reference"), cfg["ref_fn"])
    results = []
    for item in cfg["inputs"]:
        vals = [np.load(work / f"{item['prefix']}_{j}.npy") for j in range(len(item["kinds"]))]
        args = tuple(v.item() if k == "scalar" else v for v, k in zip(vals, item["kinds"]))
        for _ in range(cfg["warmup"]):  # includes Numba JIT compile for this dtype
            ref(*args)
            cand(*args)
        base_ns, cand_ns = [], []
        gc.disable()
        for _ in range(cfg["repeats"]):
            t0 = time.perf_counter_ns(); ref(*args)
            t1 = time.perf_counter_ns(); cand(*args)
            t2 = time.perf_counter_ns()
            base_ns.append(t1 - t0)
            cand_ns.append(t2 - t1)
        gc.enable()
        results.append({"dtype": item["dtype"], "shape": item["shape"],
                        "baseline_ns": base_ns, "candidate_ns": cand_ns})
except Exception:
    finish({"ok": False, "error": traceback.format_exc()})

try:
    import numba
    threads = numba.get_num_threads()
except Exception:
    threads = None
finish({"ok": True, "pinned": pinned, "numba_threads": threads, "results": results})
'''


class Timing(BaseModel):
    median_ns: float
    p10_ns: float
    p90_ns: float

    @classmethod
    def from_samples(cls, ns: list[int]) -> Timing:
        a = np.asarray(ns, dtype=np.float64)
        return cls(median_ns=float(np.median(a)), p10_ns=float(np.percentile(a, 10)),
                   p90_ns=float(np.percentile(a, 90)))


class BenchCase(BaseModel):
    dtype: str
    shape: list[int]
    baseline: Timing      # the reference (spec.baseline)
    candidate: Timing
    speedup: float        # baseline median / candidate median


class BenchResult(BaseModel):
    ok: bool
    error: str = ""
    cases: list[BenchCase] = []
    speedup: float | None = None     # min over dtypes
    suspicious: bool = False
    threads: int | None = None
    pinned: bool = False
    warmup: int = 5
    repeats: int = 30
    platform: str = ""
    baseline_name: str = "NumPy"     # spec.baseline: what the kernel was timed against
    single_thread: BenchResult | None = None   # same benchmark with 1 thread, for context

    def per_dtype_single(self) -> dict[str, float]:
        """dtype -> 1-thread speedup (empty if not measured)."""
        st = self.single_thread
        return {c.dtype: c.speedup for c in st.cases} if st and st.ok else {}

    def describe(self) -> str:
        """One line per dtype, used in the CLI and in the 'slower' repair prompt."""
        if not self.ok:
            return f"benchmark failed: {self.error.strip().splitlines()[-1] if self.error else '?'}"
        parts = [
            f"{c.dtype} {'x'.join(map(str, c.shape))}: "
            f"{self.baseline_name} median {c.baseline.median_ns / 1e6:.3f} ms, "
            f"candidate median {c.candidate.median_ns / 1e6:.3f} ms -> {c.speedup:.2f}x"
            for c in self.cases
        ]
        text = "; ".join(parts) + f" (threads={self.threads}, pinned={self.pinned})"
        single = self.per_dtype_single()
        if single and self.threads != 1:
            text += ". With 1 thread: " + ", ".join(f"{d} {s:.2f}x" for d, s in single.items())
        return text


BenchResult.model_rebuild()  # resolve the self-reference in `single_thread`


def summarize(raw: dict, warmup: int, repeats: int, threads: int | None,
              baseline_name: str = "NumPy") -> BenchResult:
    """Turn raw nanosecond samples from the runner into a BenchResult. Pure; unit-tested."""
    if not raw.get("ok"):
        return BenchResult(ok=False, error=_truncate(raw.get("error", "unknown error")), threads=threads)
    cases = []
    for r in raw["results"]:
        base, cand = Timing.from_samples(r["baseline_ns"]), Timing.from_samples(r["candidate_ns"])
        cases.append(BenchCase(dtype=r["dtype"], shape=r["shape"], baseline=base, candidate=cand,
                               speedup=base.median_ns / max(cand.median_ns, 1.0)))
    speedup = min(c.speedup for c in cases) if cases else None
    return BenchResult(
        ok=True, cases=cases, speedup=speedup,
        suspicious=any(c.speedup > SUSPICIOUS_SPEEDUP for c in cases),
        threads=raw.get("numba_threads") or threads, pinned=bool(raw.get("pinned")),
        warmup=warmup, repeats=repeats, platform=platform.platform(), baseline_name=baseline_name,
    )


def _cores(threads: int) -> list[int]:
    """Cores to pin to on Linux; empty list (no pinning) elsewhere."""
    if not hasattr(os, "sched_getaffinity"):
        return []
    return sorted(os.sched_getaffinity(0))[:threads]


def run_benchmark(
    code: str,
    spec: OperatorSpec,
    dtypes: list[str],
    seed: int,
    threads: int | None = None,
    warmup: int = 5,
    repeats: int = 30,
    timeout_s: int = 180,
    shape: list[int] | None = None,
    with_single_thread: bool = True,
) -> BenchResult:
    """Benchmark `kernel` against the reference on the largest shape with `threads`
    threads, plus (if threads > 1) the same benchmark with 1 thread for comparison."""
    threads = threads or os.cpu_count() or 1
    main = _run_once(code, spec, dtypes, seed, threads, warmup, repeats, int(bounded(timeout_s)), shape)
    # The 1-thread comparison is informative only; skip it rather than overrun the run budget (R11).
    left = remaining()
    if main.ok and with_single_thread and threads > 1 and (left is None or left > 15):
        main.single_thread = _run_once(code, spec, dtypes, seed, 1, warmup, repeats, int(bounded(timeout_s)), shape)
    return main


def _run_once(code: str, spec: OperatorSpec, dtypes: list[str], seed: int, threads: int,
              warmup: int, repeats: int, timeout_s: int, shape: list[int] | None) -> BenchResult:
    """One benchmark subprocess at a fixed thread count."""
    shape = shape or spec.largest_shape
    rng = np.random.default_rng(seed)

    with tempfile.TemporaryDirectory(prefix="agneskernel_bench_") as tmp:
        work = Path(tmp)
        (work / "candidate.py").write_text(code)
        # Only the reference FUNCTION's source (the operator contract requires it to need
        # nothing but numpy/math), so the baseline runs exactly as in the gate without
        # importing our package into the sandbox.
        (work / "reference.py").write_text(REFERENCE_HEADER + spec.reference_source())
        (work / "bench_runner.py").write_text(BENCH_RUNNER)
        inputs = []
        for d in dtypes:
            prefix = f"bench_{d}"
            kinds = save_args(work, prefix, benchmark_args(spec, d, shape, rng))
            inputs.append({"dtype": d, "prefix": prefix, "kinds": kinds, "shape": list(shape)})
        (work / "bench_config.json").write_text(json.dumps({
            "inputs": inputs, "warmup": warmup, "repeats": repeats,
            "ref_fn": spec.reference.split(":")[1], "cores": _cores(threads),
        }))

        # Off Linux there is no pinning or rlimits: the result says pinned=False and the
        # CLI/UI show that warning next to the numbers instead of printing here.
        preexec = _limits(4 * 1024**3, 300) if sys.platform.startswith("linux") else None
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(work / "bench_runner.py"), str(work)],
                cwd=work, env=minimal_env(work, threads), timeout=timeout_s,
                capture_output=True, text=True, preexec_fn=preexec,
            )
        except subprocess.TimeoutExpired:
            return BenchResult(ok=False, error=f"Benchmark timed out after {timeout_s}s.", threads=threads)
        out = work / "bench.json"
        if not out.exists():
            return BenchResult(ok=False, threads=threads,
                               error=_truncate(f"{proc.stderr.strip()}\n{describe_exit(proc.returncode)}"))
        return summarize(json.loads(out.read_text()), warmup, repeats, threads, spec.baseline)
