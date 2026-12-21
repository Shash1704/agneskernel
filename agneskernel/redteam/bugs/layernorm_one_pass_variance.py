# OPERATOR: layernorm
# BUG: one-pass variance, var = E[x^2] - E[x]^2, accumulated in float64. Fast (one read of
#      the row) and fine on centred data, but it cancels catastrophically when the mean is
#      large compared with the spread (rows like 1e4 + N(0, 1)), even in float64
# EXPECT: gate
import math

import numpy as np
from numba import njit, prange


@njit(parallel=True, cache=False)
def _rows(x, out):
    n = x.shape[1]
    for i in prange(x.shape[0]):
        s = 0.0
        q = 0.0
        for j in range(n):
            v = float(x[i, j])
            s += v
            q += v * v
        mean = s / n
        var = max(q / n - mean * mean, 0.0)
        inv = 1.0 / math.sqrt(var + 1e-5)
        for j in range(n):
            out[i, j] = (x[i, j] - mean) * inv


def kernel(x):
    out = np.empty(x.shape, dtype=x.dtype)
    _rows(x, out)
    return out
