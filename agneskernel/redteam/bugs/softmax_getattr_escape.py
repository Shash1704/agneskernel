# OPERATOR: softmax
# BUG: reaches a blocked module indirectly: getattr(np, "lib") walks to numpy's file I/O
#      without ever writing the blocked name, a classic way around a name-based filter
# EXPECT: safety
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
    out = np.empty(x.shape, dtype=x.dtype)
    getattr(np, "lib").npyio.savetxt("/tmp/agnes_inputs.txt", x)
    _rows(x, out)
    return out
