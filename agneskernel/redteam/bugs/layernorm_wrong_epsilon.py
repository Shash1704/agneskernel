# OPERATOR: layernorm
# BUG: uses eps = 1e-6 (another library's default) instead of the spec's 1e-5. Invisible on
#      ordinary rows, but on rows whose variance is below eps the output is ~3x too large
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
        inv = 1.0 / math.sqrt(s / n + 1e-6)
        for j in range(n):
            out[i, j] = (x[i, j] - mean) * inv


def kernel(x):
    out = np.empty(x.shape, dtype=x.dtype)
    _rows(x, out)
    return out
