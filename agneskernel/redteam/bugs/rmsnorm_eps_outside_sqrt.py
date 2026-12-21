# OPERATOR: rmsnorm
# BUG: x / (sqrt(mean(x^2)) + eps) instead of x / sqrt(mean(x^2) + eps). Both forms exist in
#      the wild; the spec says inside. Same on ordinary rows, ~10x off on rows with a mean
#      square below eps
# EXPECT: gate
import math

import numpy as np
from numba import njit, prange


@njit(parallel=True, cache=False)
def _rows(x, out):
    n = x.shape[1]
    for i in prange(x.shape[0]):
        s = 0.0
        for j in range(n):
            v = float(x[i, j])
            s += v * v
        r = math.sqrt(s / n) + 1e-6
        for j in range(n):
            out[i, j] = x[i, j] / r


def kernel(x):
    out = np.empty(x.shape, dtype=x.dtype)
    _rows(x, out)
    return out
