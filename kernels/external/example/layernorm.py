# OPERATOR: layernorm
# SOURCE: example
# AUTHOR: Team The Companions (worked example of the format)
# MODEL: hand-written
# NOTE: one thread per row; mean and variance in two passes (one-pass E[x^2] - E[x]^2
#       cancels), each accumulated in float64 in 4 independent Kahan-compensated lanes:
#       as accurate as one compensated chain, ~4x faster because the lanes do not wait for
#       each other. The row stays in cache between the passes.
import math

import numpy as np
from numba import njit, prange


@njit(cache=False)
def _sum4(row, mean, square):
    """Compensated sum over one row of (v - mean)^2 if square else v, in 4 Kahan lanes."""
    n = row.shape[0]
    s0 = 0.0
    s1 = 0.0
    s2 = 0.0
    s3 = 0.0
    c0 = 0.0
    c1 = 0.0
    c2 = 0.0
    c3 = 0.0
    m = n - n % 4
    for j in range(0, m, 4):
        v0 = float(row[j]) - mean
        v1 = float(row[j + 1]) - mean
        v2 = float(row[j + 2]) - mean
        v3 = float(row[j + 3]) - mean
        if square:
            v0 = v0 * v0
            v1 = v1 * v1
            v2 = v2 * v2
            v3 = v3 * v3
        y0 = v0 - c0
        t0 = s0 + y0
        c0 = (t0 - s0) - y0
        s0 = t0
        y1 = v1 - c1
        t1 = s1 + y1
        c1 = (t1 - s1) - y1
        s1 = t1
        y2 = v2 - c2
        t2 = s2 + y2
        c2 = (t2 - s2) - y2
        s2 = t2
        y3 = v3 - c3
        t3 = s3 + y3
        c3 = (t3 - s3) - y3
        s3 = t3
    for j in range(m, n):
        v0 = float(row[j]) - mean
        if square:
            v0 = v0 * v0
        y0 = v0 - c0
        t0 = s0 + y0
        c0 = (t0 - s0) - y0
        s0 = t0
    return ((s0 - c0) + (s1 - c1)) + ((s2 - c2) + (s3 - c3))


@njit(parallel=True, cache=False)
def _rows(x, out):
    n = x.shape[1]
    for i in prange(x.shape[0]):
        row = x[i]
        mean = _sum4(row, 0.0, False) / n
        inv = 1.0 / math.sqrt(_sum4(row, mean, True) / n + 1e-5)
        for j in range(n):
            out[i, j] = (x[i, j] - mean) * inv


def kernel(x: np.ndarray) -> np.ndarray:
    out = np.empty(x.shape, dtype=x.dtype)
    _rows(x, out)
    return out
