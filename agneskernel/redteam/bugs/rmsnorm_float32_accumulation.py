# OPERATOR: rmsnorm
# BUG: accumulates the sum of squares in the input dtype, one term at a time. On float32 rows
#      of 4,096 elements the output drifts by 20-30 ULPs (over 100 on rows with a spike),
#      where NumPy's pairwise sum stays within 2-4
# EXPECT: gate
import math

import numpy as np
from numba import njit, prange


@njit(parallel=True, cache=False)
def _rows(x, out):
    n = x.shape[1]
    for i in prange(x.shape[0]):
        acc = np.zeros(1, dtype=x.dtype)   # a float32 slot for float32 input: every add rounds
        for j in range(n):
            acc[0] += x[i, j] * x[i, j]
        r = math.sqrt(acc[0] / n + 1e-6)
        for j in range(n):
            out[i, j] = x[i, j] / r


def kernel(x):
    out = np.empty(x.shape, dtype=x.dtype)
    _rows(x, out)
    return out
