# OPERATOR: stencil5
# BUG: allocates the output with zeros and only fills the interior, so the boundary comes out
#      as 0 instead of being copied from u
# EXPECT: gate
import numpy as np
from numba import njit, prange


@njit(parallel=True, cache=False)
def kernel(u):
    rows, cols = u.shape
    out = np.zeros((rows, cols), dtype=u.dtype)
    for i in prange(1, rows - 1):
        for j in range(1, cols - 1):
            out[i, j] = 0.25 * (u[i - 1, j] + u[i + 1, j] + u[i, j - 1] + u[i, j + 1])
    return out
