# OPERATOR: softmax
# BUG: adds a "safety" epsilon to the denominator (sum + 1e-7). Harmless-looking, but it
#      shifts every output by about 1e-7 relative: far beyond float64's accuracy
# EXPECT: gate
import math

import numpy as np
from numba import njit, prange


@njit(parallel=True, cache=False)
def _rows(x, out):
    n = x.shape[1]
    for i in prange(x.shape[0]):
        m = -math.inf
        for j in range(n):
            if x[i, j] > m or math.isnan(x[i, j]):
                m = x[i, j]
            if math.isnan(m):
                break
        e = np.empty(n, dtype=np.float64)
        s = 0.0
        c = 0.0
        for j in range(n):
            e[j] = math.exp(x[i, j] - m)
            y = e[j] - c
            t = s + y
            c = (t - s) - y
            s = t
        for j in range(n):
            out[i, j] = e[j] / (s + 1e-7)


def kernel(x):
    out = np.empty(x.shape, dtype=x.dtype)
    _rows(x, out)
    return out
