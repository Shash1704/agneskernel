# OPERATOR: layernorm
# BUG: divides the variance by n - 1 (the "sample" variance, np.var(ddof=1)) instead of n.
#      LayerNorm uses the biased variance. Off by 8% on 7-element rows, ~1e-4 on long ones
# EXPECT: gate
import math

import numpy as np
from numba import njit, prange


@njit(parallel=True, cache=False)
def _rows(x, out):
    n = x.shape[1]
    for i in prange(x.shape[0]):
        s = 0.0
        c = 0.0
        for j in range(n):
            y = x[i, j] - c
            t = s + y
            c = (t - s) - y
            s = t
        mean = s / n
        s = 0.0
        c = 0.0
        for j in range(n):
            d = x[i, j] - mean
            y = d * d - c
            t = s + y
            c = (t - s) - y
            s = t
        inv = 1.0 / math.sqrt(s / max(n - 1, 1) + 1e-5)
        for j in range(n):
            out[i, j] = (x[i, j] - mean) * inv


def kernel(x):
    out = np.empty(x.shape, dtype=x.dtype)
    _rows(x, out)
    return out
