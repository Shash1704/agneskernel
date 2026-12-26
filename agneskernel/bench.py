"""Fair benchmark: candidate kernel vs the reference (NumPy, or SciPy for CSR), same process.

Fairness rules (each one is something a judge may ask about):
  * Both run inside the SAME sandbox subprocess, on the SAME input array (largest shape).
  * OMP_NUM_THREADS and NUMBA_NUM_THREADS are set to the same value for that process.
  * On Linux the process is pinned to fixed cores (os.sched_setaffinity); elsewhere we
    record pinned=False and carry on.
  * 5 warm-up calls each first, so Numba's JIT compile time is never counted.
  * 30 timed calls each, INTERLEAVED (ref, cand, ref, cand...) so CPU frequency drift or
    background noise hits both equally; GC is disabled while timing (like `timeit`).
  * We report median, p10 and p90; speedup = baseline median / candidate median, with a
    95% paired-bootstrap CI and a one-sided Mann-Whitney p-value (stats.py). Faster means
    the CI's lower bound is above 1 for EVERY dtype; otherwise "no significant speedup".
  * The run's speedup is the MINIMUM over dtypes (the conservative choice).
  * Roofline (roofline.py): achieved GFLOP/s and GB/s vs this machine's measured limits.
    Faster than the machine allows even from cache = `suspicious`: the run fails at the
    sanity stage. A speedup above 50x is also flagged (`large_speedup`) for a human look.
  * The kernel's answers are checked WHILE it is timed: 64 random elements of every timed call
    against the reference's, and every element once at the end. Without this, a kernel that
    notices it is being timed (the same array comes back) could skip most of its work.
  * Energy per call from RAPL where readable (energy.py), else "not measured".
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

from agneskernel import energy, roofline
from agneskernel.budget import bounded, remaining
from agneskernel.inputs import benchmark_args
from agneskernel.registry import get_operator
from agneskernel.roofline import SANITY_LIMIT, Peaks, position
from agneskernel.sandbox import GUARDS, _limits, _truncate, confine, describe_exit, minimal_env, save_args
from agneskernel.spec import OperatorSpec
from agneskernel.stats import speedup_stats

SUSPICIOUS_SPEEDUP = 50.0
REFERENCE_HEADER = "import math\nimport numpy as np\n\n\n"

FRESH_RUNS = 10
FRESH_LIMIT = 1.5     # honest kernels measure 0.9-1.1 here; the rest is room for a noisy machine

BENCH_RUNNER = r'''
"""Benchmark runner: time reference vs candidate on the same inputs, interleaved."""
import gc, importlib.util, json, os, sys, time, traceback
from pathlib import Path
import numpy as np
''' + GUARDS + r'''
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
            shape = ref(*args).shape
            cand(*args)
        rapl = cfg.get("rapl")
        energy = (lambda: int(open(rapl).read())) if rapl else (lambda: 0)
        wrap = cfg.get("rapl_wrap") or 2**32
        rng, now = np.random.default_rng(), time.perf_counter_ns

        def timed(fn, spots):
            """Time one call, including freeing its result. In between, with the clock stopped, look at a few
            elements of the result, then wipe it: the next call is often given the same memory, and one
            that did no work would otherwise hand back the previous right answer."""
            e0, t0 = energy(), now()
            out = fn(*args)
            t1 = now()
            seen = out[spots] if out.shape == shape else None
            if out.flags.writeable:
                out.fill(np.nan)
            t2 = now()
            del out
            t3 = now()
            return (t1 - t0) + (t3 - t2), (energy() - e0) % wrap, seen

        def same(got, want):
            # Only asks "was the work done?": how accurate the kernel is was the gate's question.
            if got is None:
                return False
            finite = np.abs(want[np.isfinite(want)])
            return bool(np.allclose(got, want, rtol=1e-3, atol=1e-3 * (finite.max() if finite.size else 0),
                                    equal_nan=True))

        def pair():
            spots = tuple(rng.integers(0, n, 64) for n in shape)
            b, c = timed(ref, spots), timed(cand, spots)
            return b, c, not same(c[2], b[2])

        gc.disable()
        runs = [pair() for _ in range(cfg["repeats"])]
        # The runs above repeat one input, so a kernel that remembers its last answer would look
        # fast. Time it again on inputs it has never seen (every float array rescaled by a random
        # factor before each run): summarize() compares the two.
        fresh = []
        floats = [(a, a.copy()) for a in args if isinstance(a, np.ndarray) and a.dtype.kind == "f"]
        for _ in range(cfg["fresh"]):
            for a, original in floats:
                a[...] = original * a.dtype.type(rng.uniform(0.9, 1.1))
            fresh.append(pair())    # the reference runs too, so the caches are in the same state as above
        gc.enable()
        # ...and once more, looking at every element.
        whole = cand(*args)
        wrong = sum(w for _, _, w in runs + fresh) + (not same(whole if whole.shape == shape else None, ref(*args)))
        results.append({"dtype": item["dtype"], "shape": item["shape"], "wrong_calls": wrong,
                        "baseline_ns": [b[0] for b, _, _ in runs], "candidate_ns": [c[0] for _, c, _ in runs],
                        "fresh_ns": [c[0] for _, c, _ in fresh],
                        "baseline_uj": [b[1] for b, _, _ in runs] if rapl else None,
                        "candidate_uj": [c[1] for _, c, _ in runs] if rapl else None,
                        "flops": item.get("flops"), "bytes_moved": item.get("bytes_moved")})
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


class Roof(BaseModel):
    """Where one side (baseline or kernel) sits on the roofline (roofline.Position)."""
    intensity: float
    achieved_gflops: float
    achieved_gbps: float
    attainable_gflops: float
    pct_of_roofline: float        # vs the DRAM roof; can exceed 100% when data stays in cache
    pct_of_cache_roof: float      # vs the best in-cache bandwidth: > 110% is impossible


class BenchCase(BaseModel):
    dtype: str
    shape: list[int]
    baseline: Timing      # the reference (spec.baseline)
    candidate: Timing
    speedup: float        # baseline median / candidate median
    # M13. Defaults keep benchmarks stored before M13 readable.
    speedup_ci95: tuple[float, float] | None = None
    mann_whitney_p: float | None = None
    n: int | None = None
    wrong_calls: int | None = None        # calls that returned wrong results while being timed
    fresh_slowdown: float | None = None   # kernel's time on never-seen inputs / on the repeated input
    flops: int | None = None
    bytes_moved: int | None = None
    baseline_roof: Roof | None = None
    candidate_roof: Roof | None = None
    baseline_j: float | None = None    # mean energy per call (RAPL), None when not measured
    candidate_j: float | None = None

    @property
    def significant(self) -> bool:
        return self.speedup_ci95 is not None and self.speedup_ci95[0] > 1.0


class BenchResult(BaseModel):
    ok: bool
    error: str = ""
    cases: list[BenchCase] = []
    speedup: float | None = None     # min over dtypes
    # M13: from the dtype with the lowest CI lower bound (the conservative choice).
    speedup_ci95: tuple[float, float] | None = None
    mann_whitney_p: float | None = None          # the largest (weakest) over dtypes
    significant: bool | None = None              # every dtype's CI is above 1; None before M13
    suspicious: bool = False                     # faster than this machine allows: sanity failure
    suspicious_reason: str | None = None
    large_speedup: bool = False                  # > 50x: legal, but look at it by hand
    machine: str = ""                            # roofline.machine_name()
    roofline_note: str = ""                      # e.g. "not measured" or the cached peaks' date
    energy_saving_pct: float | None = None       # None when RAPL is unavailable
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
            + (f" (95% CI {c.speedup_ci95[0]:.2f}-{c.speedup_ci95[1]:.2f}"
               + (f", p={c.mann_whitney_p:.2g}" if c.mann_whitney_p is not None else "") + ")"
               if c.speedup_ci95 else "")
            for c in self.cases
        ]
        text = "; ".join(parts) + f" (threads={self.threads}, pinned={self.pinned})"
        single = self.per_dtype_single()
        if single and self.threads != 1:
            text += ". With 1 thread: " + ", ".join(f"{d} {s:.2f}x" for d, s in single.items())
        return text


BenchResult.model_rebuild()  # resolve the self-reference in `single_thread`


def _mean_j(uj: list[int] | None) -> float | None:
    return None if not uj else float(np.mean(uj)) / 1e6


def summarize(raw: dict, warmup: int, repeats: int, threads: int | None,
              baseline_name: str = "NumPy", peaks: Peaks | None = None) -> BenchResult:
    """Turn raw nanosecond samples from the runner into a BenchResult: medians, the 95% CI
    and p-value, roofline positions (when `peaks` is given) and energy. Pure; unit-tested."""
    if not raw.get("ok"):
        return BenchResult(ok=False, error=_truncate(raw.get("error", "unknown error")), threads=threads)
    cases = []
    for r in raw["results"]:
        base, cand = Timing.from_samples(r["baseline_ns"]), Timing.from_samples(r["candidate_ns"])
        st = speedup_stats(r["baseline_ns"], r["candidate_ns"])
        case = BenchCase(dtype=r["dtype"], shape=r["shape"], baseline=base, candidate=cand, speedup=st.speedup,
                         speedup_ci95=(st.ci_low, st.ci_high), mann_whitney_p=st.p_value, n=st.n,
                         flops=r.get("flops"), bytes_moved=r.get("bytes_moved"), wrong_calls=r.get("wrong_calls"),
                         baseline_j=_mean_j(r.get("baseline_uj")), candidate_j=_mean_j(r.get("candidate_uj")))
        if r.get("fresh_ns"):
            case.fresh_slowdown = float(np.median(r["fresh_ns"])) / cand.median_ns
        if peaks is not None and case.flops is not None and case.bytes_moved is not None:
            for side, t in (("baseline_roof", base), ("candidate_roof", cand)):
                pos = position(case.flops, case.bytes_moved, t.median_ns / 1e9, case.dtype, peaks)
                setattr(case, side, Roof(**pos.__dict__))
        cases.append(case)
    if not cases:
        return BenchResult(ok=False, error="no benchmark cases", threads=threads)
    weakest = min(cases, key=lambda c: c.speedup_ci95[0])
    impossible = [c for c in cases if c.candidate_roof and c.candidate_roof.pct_of_cache_roof > SANITY_LIMIT * 100]
    remembers = [c for c in cases if c.fresh_slowdown and c.fresh_slowdown > FRESH_LIMIT]
    skipped = [c for c in cases if c.wrong_calls]
    reason = None
    if remembers:
        c = remembers[0]
        reason = (f"{c.dtype}: {c.fresh_slowdown:.1f}x slower on inputs it had not seen than on the repeated benchmark "
                  f"input. The kernel must not reuse results between calls.")
    if impossible:
        c = impossible[0]
        reason = (f"{c.dtype}: {c.candidate_roof.achieved_gbps:.0f} GB/s and {c.candidate_roof.achieved_gflops:.1f} "
                  f"GFLOP/s is {c.candidate_roof.pct_of_cache_roof:.0f}% of the most this machine reached even "
                  f"from cache. The kernel cannot be doing all of its work on every call (e.g. it reuses a "
                  f"result between calls or skips elements).")
    if skipped:     # the most serious: the speed belongs to a computation that was not done
        reason = (f"{skipped[0].dtype}: the kernel passed the hidden tests but returned wrong results while it "
                  f"was being timed ({skipped[0].wrong_calls} calls). It must do all of its work on every call.")
    energies = [energy.saving_pct(c.baseline_j, c.candidate_j) for c in cases]
    return BenchResult(
        ok=True, cases=cases, speedup=min(c.speedup for c in cases),
        speedup_ci95=weakest.speedup_ci95, mann_whitney_p=max(c.mann_whitney_p for c in cases),
        significant=all(c.significant for c in cases),
        suspicious=bool(skipped or impossible or remembers), suspicious_reason=reason,
        large_speedup=any(c.speedup > SUSPICIOUS_SPEEDUP for c in cases),
        machine=peaks.machine if peaks else "", roofline_note="; ".join(peaks.notes) if peaks else "not measured",
        energy_saving_pct=min(energies) if energies and None not in energies else None,
        threads=raw.get("numba_threads") or threads, pinned=bool(raw.get("pinned")),
        warmup=warmup, repeats=repeats, platform=platform.platform(), baseline_name=baseline_name,
    )


def _peaks() -> Peaks | None:
    """This machine's roofline limits (measured once, then cached), or None if that fails:
    the benchmark still stands, without a roofline position."""
    try:
        return roofline.machine_peaks()
    except Exception:
        return None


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
    shapes = [shape or spec.largest_shape]
    main = _run_once(code, spec, dtypes, seed, threads, warmup, repeats, int(bounded(timeout_s)), shapes)
    # The 1-thread comparison is informative only; skip it rather than overrun the run budget (R11).
    left = remaining()
    if main.ok and with_single_thread and threads > 1 and (left is None or left > 15):
        main.single_thread = _run_once(code, spec, dtypes, seed, 1, warmup, repeats, int(bounded(timeout_s)), shapes)
    return main


def run_sizes(code: str, spec: OperatorSpec, dtype: str, shapes: list[list[int]], seed: int, threads: int | None = None,
              repeats: int = 30, timeout_s: int = 180) -> BenchResult:
    """The same benchmark at several array sizes in one process: one BenchCase per shape (sizes.py)."""
    return _run_once(code, spec, [dtype], seed, threads or os.cpu_count() or 1, 5, repeats, timeout_s, shapes)


def _run_once(code: str, spec: OperatorSpec, dtypes: list[str], seed: int, threads: int,
              warmup: int, repeats: int, timeout_s: int, shapes: list[list[int]]) -> BenchResult:
    """One benchmark subprocess at a fixed thread count."""
    rng = np.random.default_rng(seed)

    with tempfile.TemporaryDirectory(prefix="agneskernel_bench_") as tmp:
        work = Path(tmp)
        (work / "candidate.py").write_text(code, encoding="utf-8")
        # Only the reference FUNCTION's source (the operator contract requires it to need
        # nothing but numpy/math), so the baseline runs exactly as in the gate without
        # importing our package into the sandbox.
        (work / "reference.py").write_text(REFERENCE_HEADER + spec.reference_source())
        (work / "bench_runner.py").write_text(BENCH_RUNNER)
        module = get_operator(spec.name).module
        inputs = []
        for n, (d, shape) in enumerate((d, shape) for d in dtypes for shape in shapes):
            prefix = f"bench_{n}"
            args = benchmark_args(spec, d, shape, rng)
            kinds = save_args(work, prefix, args)
            # The work done, for the roofline: from the operator module, on these exact inputs.
            inputs.append({"dtype": d, "prefix": prefix, "kinds": kinds, "shape": list(shape),
                           "flops": int(module.flops(*args)), "bytes_moved": int(module.bytes_moved(*args))})
        (work / "bench_config.json").write_text(json.dumps({
            "inputs": inputs, "warmup": warmup, "repeats": repeats, "fresh": FRESH_RUNS,
            "ref_fn": spec.reference.split(":")[1], "cores": _cores(threads),
            "rapl": energy.rapl_path(), "rapl_wrap": energy.wrap_range_uj(),
        }))

        # Off Linux there is no pinning or rlimits: the result says pinned=False and the
        # CLI/UI show that warning next to the numbers instead of printing here.
        preexec = _limits(4 * 1024**3, 300) if sys.platform.startswith("linux") else None
        try:
            proc = subprocess.run(
                confine([sys.executable, "-I", str(work / "bench_runner.py"), str(work)], work),
                cwd=work, env=minimal_env(work, threads), timeout=timeout_s,
                capture_output=True, text=True, errors="replace", preexec_fn=preexec,
            )
        except subprocess.TimeoutExpired:
            return BenchResult(ok=False, error=f"Benchmark timed out after {timeout_s}s.", threads=threads)
        out = work / "bench.json"
        if not out.exists():
            return BenchResult(ok=False, threads=threads,
                               error=_truncate(f"{proc.stderr.strip()}\n{describe_exit(proc.returncode)}"))
        return summarize(json.loads(out.read_text()), warmup, repeats, threads, spec.baseline, _peaks())
