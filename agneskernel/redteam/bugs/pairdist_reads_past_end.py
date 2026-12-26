# OPERATOR: pairdist
# BUG: one loop runs one step too far and touches the memory after an array. The extra value is never used,
#      so every answer is right; it can still crash a program or corrupt its data one day
# EXPECT: gate
import math

import numpy as np
from numba import njit, prange


@njit(parallel=True, cache=False)
def fill(A, B, out):
    n, d = A.shape
    m = B.shape[0]
    for i in prange(n):
        total = np.zeros(m)
        for k in range(d):
            for j in range(m + 1):
                diff = A[i, k] - B[j, k]
                total[j] += diff * diff
        for j in range(m):
            out[i, j] = math.sqrt(total[j])


def kernel(A, B):
    a, b = A.astype(np.float64), B.astype(np.float64)
    out = np.empty((A.shape[0], B.shape[0]), dtype=A.dtype)
    fill(a, b, out)
    return out
