"""M13: statistical speedups, the roofline sanity check and energy."""

from __future__ import annotations

import json

import numpy as np
import pytest

from agneskernel import energy, roofline
from agneskernel.bench import BenchCase, BenchResult, Timing, summarize
from agneskernel.pipeline import CandidateEval, apply_benchmark, final_status
from agneskernel.roofline import Peaks, position
from agneskernel.server import is_benchmarked_faster
from agneskernel.stats import bootstrap_ci, mann_whitney_p, speedup_stats

PEAKS = Peaks(machine="test machine", bandwidth_gbps={"2": 30.0, "32": 200.0, "512": 100.0},
              peak_gflops={"float32": 1000.0, "float64": 500.0})


def _timings(median, spread, n=30, seed=0):
    return list(np.random.default_rng(seed).normal(median, spread, n).clip(1))


# --- stats ------------------------------------------------------------------------------

def test_clear_speedup_is_significant():
    s = speedup_stats(_timings(3e6, 5e4), _timings(1e6, 2e4, seed=1))
    assert s.significant and s.ci_low < s.speedup < s.ci_high
    assert s.speedup == pytest.approx(3.0, rel=0.05) and s.p_value < 1e-6


def test_noise_is_not_a_speedup():
    """Same distribution: the median ratio may be above 1, but the CI must include 1."""
    s = speedup_stats(_timings(1e6, 1e5), _timings(1e6, 1e5, seed=7))
    assert s.ci_low <= 1.0 <= s.ci_high and not s.significant
    assert s.p_value > 0.01


def test_bootstrap_is_reproducible_and_checks_input():
    b, c = _timings(2e6, 1e5), _timings(1e6, 1e5, seed=2)
    assert bootstrap_ci(b, c, seed=3) == bootstrap_ci(b, c, seed=3)
    with pytest.raises(ValueError):
        bootstrap_ci(b, c[:-1])
    assert mann_whitney_p([5] * 10, [5] * 10) == 1.0


# --- roofline ---------------------------------------------------------------------------

def test_position_memory_bound():
    # 1 GB moved, 0.25 GFLOP, in 10 ms: 100 GB/s, 25 GFLOP/s; intensity 0.25.
    p = position(flops=250_000_000, nbytes=1_000_000_000, seconds=0.01, dtype="float32", peaks=PEAKS)
    assert p.intensity == pytest.approx(0.25) and p.achieved_gbps == pytest.approx(100.0)
    assert p.attainable_gflops == pytest.approx(0.25 * 100.0)        # DRAM roof (largest working set)
    assert p.pct_of_roofline == pytest.approx(100.0)
    assert p.pct_of_cache_roof == pytest.approx(50.0) and not p.suspicious


def test_position_beyond_the_cache_roof_is_suspicious():
    p = position(flops=0, nbytes=1_000_000_000, seconds=0.001, dtype="float32", peaks=PEAKS)  # 1000 GB/s
    assert p.suspicious


def test_compute_peak_caps_high_intensity_kernels():
    p = position(flops=10**12, nbytes=10**9, seconds=2.0, dtype="float64", peaks=PEAKS)
    assert p.attainable_gflops == pytest.approx(500.0) and p.pct_of_roofline == pytest.approx(100.0)


def raw(base, cand, dtype="float32", nbytes=10**8, flops=10**7, uj=None):
    return {"dtype": dtype, "shape": [8, 8], "baseline_ns": base, "candidate_ns": cand,
            "flops": flops, "bytes_moved": nbytes, "baseline_uj": uj and uj[0], "candidate_uj": uj and uj[1]}


def test_summarize_adds_ci_roofline_and_flags_the_impossible():
    honest = summarize({"ok": True, "results": [raw(_timings(4e6, 1e4), _timings(2e6, 1e4, seed=1))]},
                       5, 30, 4, peaks=PEAKS)
    assert honest.significant and not honest.suspicious
    assert honest.cases[0].candidate_roof.achieved_gbps == pytest.approx(50.0, rel=0.05)
    # 100 MB in 10 microseconds is 10 TB/s: no machine here does that.
    cheat = summarize({"ok": True, "results": [raw(_timings(4e6, 1e4), _timings(1e4, 10, seed=1))]},
                      5, 30, 4, peaks=PEAKS)
    assert cheat.suspicious and "cannot be doing all of its work" in cheat.suspicious_reason


def test_summarize_without_peaks_has_no_roofline():
    r = summarize({"ok": True, "results": [raw(_timings(4e6, 1e4), _timings(2e6, 1e4))]}, 5, 30, 4)
    assert r.cases[0].candidate_roof is None and r.roofline_note == "not measured"


def test_energy_saving_when_measured_and_none_otherwise():
    r = summarize({"ok": True, "results": [raw(_timings(4e6, 1e4), _timings(2e6, 1e4),
                                               uj=([200] * 30, [50] * 30))]}, 5, 30, 4)
    assert r.cases[0].baseline_j == pytest.approx(200e-6) and r.energy_saving_pct == pytest.approx(75.0)
    unmeasured = summarize({"ok": True, "results": [raw(_timings(4e6, 1), _timings(2e6, 1))]}, 5, 30, 4)
    assert unmeasured.energy_saving_pct is None
    assert energy.saving_pct(None, 1.0) is None


def test_peaks_are_measured_once_and_cached(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(roofline, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(roofline, "measure", lambda: calls.append(1) or PEAKS)
    assert roofline.machine_peaks().machine == "test machine"
    assert roofline.machine_peaks().dram_gbps == 100.0 and len(calls) == 1
    assert json.loads(next(tmp_path.glob("roofline-*.json")).read_text())["machine"] == "test machine"


def test_plot_is_an_inline_svg():
    svg = roofline.plot_svg([{"label": "op f32", "side": "baseline", "intensity": 0.5, "gflops": 5.0},
                             {"label": "op f32", "side": "kernel", "intensity": 0.5, "gflops": 40.0}], PEAKS)
    assert svg.startswith("<svg") and "</svg>" in svg


def test_many_kernels_get_numbers_and_a_key():
    pts = [{"label": f"op{i} f32", "side": side, "intensity": 0.5, "gflops": g}
           for i in range(5) for side, g in (("baseline", 5.0), ("kernel", 40.0 + i))]
    pts.append({"label": "op f32 (other)", "side": "kernel", "quiet": True, "intensity": 0.5, "gflops": 50.0})
    svg = roofline.plot_svg(pts, PEAKS)
    assert all(f"op{i} f32" in svg for i in range(5)) and "other" not in svg   # matplotlib keeps the text as comments


# --- verdicts -----------------------------------------------------------------------------

def _bench(speedup, ci, suspicious=False):
    t = Timing(median_ns=1.0, p10_ns=1.0, p90_ns=1.0)
    case = BenchCase(dtype="float32", shape=[2], baseline=t, candidate=t, speedup=speedup, speedup_ci95=ci)
    return BenchResult(ok=True, cases=[case], speedup=speedup, speedup_ci95=ci, significant=ci[0] > 1.0,
                       suspicious=suspicious, suspicious_reason="too fast" if suspicious else None)


def test_speedup_inside_noise_is_not_accepted():
    ev = apply_benchmark(CandidateEval(passed=True), _bench(1.04, (0.97, 1.10)))
    assert not ev.passed and ev.failure_type == "slower" and "includes 1" in ev.error
    assert final_status(ev) == "no_significant_speedup"
    assert final_status(apply_benchmark(CandidateEval(passed=True), _bench(0.8, (0.7, 0.9)))) == "rejected_slower"


def test_impossible_speed_fails_at_the_sanity_stage():
    ev = apply_benchmark(CandidateEval(passed=True), _bench(400.0, (390.0, 410.0), suspicious=True))
    assert not ev.passed and ev.failure_type == "sanity" and final_status(ev) == "rejected"


def test_real_speedup_is_accepted_and_approvable():
    ev = apply_benchmark(CandidateEval(passed=True), _bench(3.0, (2.9, 3.1)))
    assert ev.passed
    assert is_benchmarked_faster({"final_attempt": {"bench": ev.bench.model_dump()}})


def test_approval_rules_for_old_and_new_benchmarks():
    noisy = _bench(1.04, (0.97, 1.10)).model_dump()
    assert not is_benchmarked_faster({"final_attempt": {"bench": noisy}})
    legacy = {"ok": True, "speedup": 2.0, "suspicious": True}  # pre-M13: "suspicious" meant > 50x
    assert is_benchmarked_faster({"final_attempt": {"bench": legacy}})
