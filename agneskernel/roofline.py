"""Roofline: how fast COULD this kernel go on this machine, and is the measured speed possible?

Two machine limits, measured once per machine and cached:
  * memory bandwidth: a STREAM-style triad a = b + s*c (Numba, parallel), best of several
    repeats, at several working-set sizes from 2 MB to 512 MB. The largest size is far
    beyond the last-level cache: that is the DRAM bandwidth drawn on the plot.
  * compute: a large np.dot, labelled "practical peak (BLAS)", per dtype.

For a kernel on the benchmark input:
  intensity   = flops / bytes_moved                (FLOP per byte; from the operator module)
  achieved    = flops / time  and  bytes_moved / time
  attainable  = min(peak FLOP/s, intensity x bandwidth)
  % of roofline = achieved / attainable

Two roofs, because of caches. % of roofline (above) uses DRAM bandwidth, as is standard;
a benchmark input that partly stays in cache between repeated calls (the M5 has 16 MB of
L2 per performance cluster) can legitimately go above 100% of it. The SANITY check
therefore uses the best bandwidth the triad reached at ANY working-set size (in cache),
and the compute peak. Above 110% of that "cache roof", the kernel cannot be doing the work
it claims (a cached result, skipped elements): it is marked suspicious and the run fails
at the sanity stage.

Labels: the numbers are measured on THIS machine; on macOS nothing is pinned.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from agneskernel.config import PACKAGE_DIR

SANITY_LIMIT = 1.10                     # > 110% of attainable is physically implausible
TRIAD_FOOTPRINTS_MB = (2, 8, 32, 128, 512)
CACHE_DIR = Path(os.environ.get("AGNES_CACHE_DIR", PACKAGE_DIR.parent / ".agneskernel_cache"))


@dataclass
class Peaks:
    machine: str
    bandwidth_gbps: dict[str, float]    # working-set MB (as str, for JSON) -> GB/s
    peak_gflops: dict[str, float]       # dtype -> practical BLAS peak
    measured_at: str = ""
    notes: list[str] = field(default_factory=list)

    @property
    def dram_gbps(self) -> float:
        """Bandwidth at the largest working set: far beyond the last-level cache."""
        return self.bandwidth_gbps[max(self.bandwidth_gbps, key=float)]

    @property
    def best_gbps(self) -> float:
        """The best bandwidth reached at any working-set size (in cache): the sanity roof."""
        return max(self.bandwidth_gbps.values())

    def peak_for(self, dtype: str) -> float:
        return self.peak_gflops.get(dtype) or max(self.peak_gflops.values())


def _key(mb: float) -> str:
    return str(int(mb)) if float(mb).is_integer() else str(mb)


def machine_name() -> str:
    """CPU model, cores and OS, e.g. 'Apple M5, 10 cores, macOS-26.4-arm64'."""
    cpu = platform.processor() or platform.machine()
    try:
        if platform.system() == "Darwin":
            cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                                 text=True, timeout=5).stdout.strip() or cpu
        elif Path("/proc/cpuinfo").exists():
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    cpu = line.split(":", 1)[1].strip()
                    break
    except Exception:  # best effort: a label, not a measurement
        pass
    return f"{cpu}, {os.cpu_count()} cores, {platform.platform(terse=True)}"


def _fingerprint() -> str:
    import numba

    raw = f"{machine_name()}|numpy {np.__version__}|numba {numba.__version__}"
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def _triad_gbps(total_mb: float, repeats: int = 7) -> float:
    """Best-of-N triad bandwidth. 3 arrays of float64: read b and c, write a = 24 bytes/elem."""
    from numba import njit, prange

    @njit(parallel=True, cache=False)
    def triad(a, b, c, s):
        for i in prange(a.size):
            a[i] = b[i] + s * c[i]

    n = max(int(total_mb * 2**20 / 24), 1024)
    a, b, c = np.empty(n), np.random.default_rng(0).random(n), np.random.default_rng(1).random(n)
    triad(a, b, c, 3.0)  # compile and touch the pages
    best = float("inf")
    for _ in range(repeats):
        t0 = time.perf_counter_ns()
        triad(a, b, c, 3.0)
        best = min(best, time.perf_counter_ns() - t0)
    return 24.0 * n / best  # bytes per ns == GB/s


def _blas_gflops(dtype: str, n: int = 2048, repeats: int = 3) -> float:
    rng = np.random.default_rng(0)
    a, b = rng.random((n, n)).astype(dtype), rng.random((n, n)).astype(dtype)
    np.dot(a, b)
    best = float("inf")
    for _ in range(repeats):
        t0 = time.perf_counter_ns()
        np.dot(a, b)
        best = min(best, time.perf_counter_ns() - t0)
    return 2.0 * n**3 / best  # FLOP per ns == GFLOP/s


def measure() -> Peaks:
    """Measure this machine (a few seconds)."""
    bw = {_key(mb): round(_triad_gbps(mb), 2) for mb in TRIAD_FOOTPRINTS_MB}
    peaks = {d: round(_blas_gflops(d), 2) for d in ("float32", "float64")}
    notes = ["compute peak is a practical peak (BLAS np.dot), not the vendor's theoretical number"]
    if platform.system() == "Darwin":
        notes.append("macOS: no core pinning, so these limits are typical, not guaranteed")
    return Peaks(machine=machine_name(), bandwidth_gbps=bw, peak_gflops=peaks,
                 measured_at=time.strftime("%Y-%m-%d %H:%M"), notes=notes)


def machine_peaks(refresh: bool = False) -> Peaks:
    """This machine's limits, measured once and cached in .agneskernel_cache/."""
    path = CACHE_DIR / f"roofline-{_fingerprint()}.json"
    if path.exists() and not refresh:
        return Peaks(**json.loads(path.read_text()))
    peaks = measure()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(peaks), indent=2))
    return peaks


@dataclass(frozen=True)
class Position:
    """Where one timed kernel sits on the roofline."""

    intensity: float          # FLOP per byte
    achieved_gflops: float
    achieved_gbps: float
    attainable_gflops: float  # min(peak, intensity x DRAM bandwidth)
    pct_of_roofline: float    # achieved / attainable (DRAM roof), as a percentage
    pct_of_cache_roof: float  # the same against the best in-cache bandwidth: the sanity check

    @property
    def suspicious(self) -> bool:
        return self.pct_of_cache_roof > SANITY_LIMIT * 100


def position(flops: int, nbytes: int, seconds: float, dtype: str, peaks: Peaks) -> Position:
    seconds = max(seconds, 1e-12)
    gflops = flops / seconds / 1e9
    gbps = nbytes / seconds / 1e9
    if flops <= 0:  # a pure copy: only bandwidth matters
        return Position(0.0, 0.0, gbps, 0.0, 100.0 * gbps / peaks.dram_gbps, 100.0 * gbps / peaks.best_gbps)
    intensity = flops / max(nbytes, 1)
    attainable = min(peaks.peak_for(dtype), intensity * peaks.dram_gbps)
    cache_roof = min(peaks.peak_for(dtype), intensity * peaks.best_gbps)
    return Position(intensity, gflops, gbps, attainable, 100.0 * gflops / attainable, 100.0 * gflops / cache_roof)


# --- plot -------------------------------------------------------------------------------

INK, KERNEL, BASELINE, ARROW, PAPER = "#f2e3e0", "#ff6a33", "#b08d85", "#f3c7bb", "#1d0b07"


def _name_points(fig, ax, labels: list[tuple[str, float, float]], marks: list[tuple[float, float]]) -> None:
    """Name the kernels. Up to three are written beside their point. More would cover each other, so
    each gets a number, put in the first free spot around its point, and a key beside the plot."""
    from matplotlib.transforms import Bbox

    if len(labels) <= 3:
        for text, x, y in labels:
            ax.annotate(text, (x, y), textcoords="offset points", xytext=(7, 4), fontsize=8.4, color=INK)
        return
    fig.canvas.draw()
    px = fig.dpi / 72                                    # points -> pixels
    taken = [Bbox.from_bounds(cx - 4 * px, cy - 4 * px, 8 * px, 8 * px) for cx, cy in ax.transData.transform(marks)]
    labels = sorted(labels)
    for n, (_, x, y) in enumerate(labels, 1):
        cx, cy = ax.transData.transform((x, y))
        w, h = (5 if n < 10 else 10) * px, 7 * px
        boxes = [((dx, dy), Bbox.from_bounds(cx + dx * px - w / 2, cy + dy * px - h / 2, w, h))
                 for r in (10, 14, 18) for dx, dy in ((r, 0), (0, r), (-r, 0), (r, r), (-r, r), (r, -r), (-r, -r))]
        spot, box = next((b for b in boxes if not any(b[1].overlaps(t) for t in taken)), boxes[0])
        taken.append(box)
        ax.annotate(str(n), (x, y), textcoords="offset points", xytext=spot, fontsize=8.96, fontweight="bold",
                    color=INK, ha="center", va="center", zorder=5)
    key = "\n".join(f"{n:>2}  {text}" for n, (text, _, _) in enumerate(labels, 1))
    ax.text(1.02, 1.0, key, transform=ax.transAxes, va="top", fontsize=8.4, linespacing=1.9, color=INK,
            family="monospace")


def plot_svg(points: list[dict], peaks: Peaks, title: str = "") -> str:
    """Log-log roofline as an SVG string. Each point: {label, intensity, gflops, side}, with
    side "baseline" or "kernel". Baseline and kernel of the same label are joined by an arrow.
    Points with "quiet": True stay in the background: small, faint and unnamed."""
    import io

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Same typeface as the pages; a computer without it draws the chart in DejaVu Serif.
    matplotlib.rcParams.update({"font.family": ["Times New Roman", "DejaVu Serif"], "mathtext.fontset": "stix"})

    pts = [p for p in points if p.get("intensity", 0) > 0 and p.get("gflops", 0) > 0]
    xs = [p["intensity"] for p in pts] or [0.1]
    lo, hi = min(min(xs) / 4, 0.01), max(max(xs) * 4, 100.0)
    x = np.logspace(np.log10(lo), np.log10(hi), 200)
    many = len({p["label"] for p in pts if p["side"] == "kernel" and not p.get("quiet")}) > 3   # needs a key
    fig, ax = plt.subplots(figsize=(8.0 if many else 6.4, 4.2), dpi=100)
    fig.patch.set_facecolor(PAPER)
    ax.set_facecolor(PAPER)
    for dtype, style in (("float32", "-"), ("float64", "--")):
        peak = peaks.peak_for(dtype)
        ax.plot(x, np.minimum(peak, x * peaks.dram_gbps), style, color=INK, lw=1.6,
                label=f"roof {dtype}: {peaks.dram_gbps:.0f} GB/s DRAM, {peak:.0f} GFLOP/s BLAS")
    by_label: dict[str, dict[str, dict]] = {}
    for p in pts:
        by_label.setdefault(p["label"], {})[p["side"]] = p
    labels: list[tuple[str, float, float]] = []
    for label, sides in by_label.items():
        b, k = sides.get("baseline"), sides.get("kernel")
        if k and k.get("quiet"):
            ax.scatter([k["intensity"]], [k["gflops"]], s=16, facecolor="none", edgecolor=BASELINE,
                       marker="D", zorder=2)
            continue
        if b and k:
            ax.annotate("", xy=(k["intensity"], k["gflops"]), xytext=(b["intensity"], b["gflops"]),
                        arrowprops={"arrowstyle": "->", "color": ARROW, "lw": 1.2})
        if b:
            ax.scatter([b["intensity"]], [b["gflops"]], s=36, color=BASELINE, edgecolor=INK, zorder=3)
        if k:
            ax.scatter([k["intensity"]], [k["gflops"]], s=46, color=KERNEL, edgecolor=INK, marker="D", zorder=3)
            labels.append((label, k["intensity"], k["gflops"]))
    ax.scatter([], [], s=36, color=BASELINE, edgecolor=INK, label="baseline (NumPy/SciPy)")
    ax.scatter([], [], s=46, color=KERNEL, edgecolor=INK, marker="D", label="verified kernel")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("arithmetic intensity (FLOP / byte)", color=INK)
    ax.set_ylabel("GFLOP/s", color=INK)
    ax.set_title(title or f"Roofline, measured on {peaks.machine}", fontsize=10.1, color=INK)
    ax.grid(True, which="both", color=INK, alpha=0.08)
    ax.legend(fontsize=7.84, frameon=False, loc="upper left" if many else "lower right", labelcolor=INK)
    for s in ax.spines.values():
        s.set_color(INK)
    ax.tick_params(colors=INK, labelsize=8.96)
    fig.tight_layout()
    if many:
        fig.subplots_adjust(right=0.78)
    _name_points(fig, ax, labels, [(p["intensity"], p["gflops"]) for p in pts if not p.get("quiet")])
    buf = io.StringIO()
    fig.savefig(buf, format="svg")
    plt.close(fig)
    svg = buf.getvalue()
    return svg[svg.index("<svg"):]  # drop the XML prolog so it can be inlined in HTML
