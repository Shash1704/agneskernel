"""Statistics for the benchmark: is the kernel faster, with confidence?

A single "3.2x faster" from medians can be noise. For each dtype we have N interleaved
pairs of timings (baseline, candidate, baseline, candidate...). We report:

  speedup      median(baseline) / median(candidate)
  95% CI       paired bootstrap, 10,000 resamples: draw N pair indices with replacement,
               recompute the ratio of medians, take the 2.5th and 97.5th percentiles.
               Paired (same indices for both sides) because each pair was timed back to
               back and shares the same thermal and background-noise conditions.
  p-value      one-sided Mann-Whitney U test (scipy.stats): how likely timings at least
               this separated would be if the kernel were not faster at all.

Decision: the kernel counts as faster only if the CI's LOWER bound is above 1.0.
Otherwise the verdict is `no_significant_speedup`, never "faster".
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

BOOTSTRAP_RESAMPLES = 10_000
CONFIDENCE = 0.95
MIN_REPEATS = 30


@dataclass(frozen=True)
class SpeedupStats:
    speedup: float
    ci_low: float
    ci_high: float
    p_value: float
    n: int

    @property
    def significant(self) -> bool:
        return self.ci_low > 1.0


def bootstrap_ci(baseline_ns, candidate_ns, resamples: int = BOOTSTRAP_RESAMPLES,
                 seed: int = 0) -> tuple[float, float]:
    """95% paired-bootstrap interval for median(baseline) / median(candidate)."""
    b = np.asarray(baseline_ns, dtype=np.float64)
    c = np.asarray(candidate_ns, dtype=np.float64)
    if b.shape != c.shape or b.size == 0:
        raise ValueError("bootstrap needs the same, non-zero number of baseline and candidate timings")
    idx = np.random.default_rng(seed).integers(0, b.size, size=(resamples, b.size))
    ratios = np.median(b[idx], axis=1) / np.maximum(np.median(c[idx], axis=1), 1.0)
    alpha = (1.0 - CONFIDENCE) / 2
    lo, hi = np.quantile(ratios, [alpha, 1.0 - alpha])
    return float(lo), float(hi)


def mann_whitney_p(baseline_ns, candidate_ns) -> float:
    """One-sided p-value for "candidate timings are smaller than baseline timings"."""
    from scipy.stats import mannwhitneyu

    b = np.asarray(baseline_ns, dtype=np.float64)
    c = np.asarray(candidate_ns, dtype=np.float64)
    if np.array_equal(np.unique(b), np.unique(c)) and np.unique(b).size == 1:
        return 1.0  # identical constant samples: no evidence either way
    return float(mannwhitneyu(b, c, alternative="greater").pvalue)


def speedup_stats(baseline_ns, candidate_ns, seed: int = 0) -> SpeedupStats:
    b = np.asarray(baseline_ns, dtype=np.float64)
    c = np.asarray(candidate_ns, dtype=np.float64)
    lo, hi = bootstrap_ci(b, c, seed=seed)
    return SpeedupStats(speedup=float(np.median(b) / max(np.median(c), 1.0)), ci_low=lo, ci_high=hi,
                        p_value=mann_whitney_p(b, c), n=int(b.size))
