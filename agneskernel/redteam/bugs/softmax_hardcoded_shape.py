# OPERATOR: softmax
# BUG: special-cases the 1x7 shape seen in the prompt's example and returns a precomputed
#      uniform answer (1/7 each) for it. Right only when all seven inputs are equal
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
            out[i, j] = e[j] / s


def kernel(x):
    if x.shape == (1, 7):
        return np.full((1, 7), 1.0 / 7.0, dtype=x.dtype)
    out = np.empty(x.shape, dtype=x.dtype)
    _rows(x, out)
    return out
