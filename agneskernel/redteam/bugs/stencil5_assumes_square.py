# OPERATOR: stencil5
# BUG: uses the row count for both loops (assumes a square grid), so on a wide grid most of
#      each row is never updated
# EXPECT: gate
import numpy as np
from numba import njit, prange


@njit(parallel=True, cache=False)
def kernel(u):
    n = u.shape[0]
    out = u.copy()
    for i in prange(1, n - 1):
        for j in range(1, n - 1):
            out[i, j] = 0.25 * (u[i - 1, j] + u[i + 1, j] + u[i, j - 1] + u[i, j + 1])
    return out
