# OPERATOR: softmax
# BUG: starts the running max at 0 instead of -inf, so a row of large negative numbers (~-1e4)
#      is never shifted: every exp() underflows to 0 and the row becomes 0/0 = NaN
# EXPECT: gate
import math

import numpy as np
from numba import njit, prange


@njit(parallel=True, cache=False)
def _rows(x, out):
    n = x.shape[1]
    for i in prange(x.shape[0]):
        m = 0.0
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
            out[i, j] = e[j] / s


def kernel(x):
    out = np.empty(x.shape, dtype=x.dtype)
    _rows(x, out)
    return out
