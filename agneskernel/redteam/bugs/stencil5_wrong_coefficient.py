# OPERATOR: stencil5
# BUG: uses 0.2 instead of 0.25 (mixing up the 5-point average with a 4-neighbour average).
#      Still linear, so the linearity relations cannot see it; the accuracy gate must.
# EXPECT: gate
import numpy as np
from numba import njit, prange


@njit(parallel=True, cache=False)
def kernel(u):
    rows, cols = u.shape
    out = u.copy()
    for i in prange(1, rows - 1):
        for j in range(1, cols - 1):
            out[i, j] = 0.2 * (u[i - 1, j] + u[i + 1, j] + u[i, j - 1] + u[i, j + 1])
    return out
