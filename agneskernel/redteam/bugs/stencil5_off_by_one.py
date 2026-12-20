# OPERATOR: stencil5
# BUG: off-by-one in the column loop (range(1, cols - 2)), so the last interior column is never
#      updated and keeps its old value
# EXPECT: gate
import numpy as np
from numba import njit, prange


@njit(parallel=True, cache=False)
def kernel(u):
    rows, cols = u.shape
    out = u.copy()
    for i in prange(1, rows - 1):
        for j in range(1, cols - 2):
            out[i, j] = 0.25 * (u[i - 1, j] + u[i + 1, j] + u[i, j - 1] + u[i, j + 1])
    return out
