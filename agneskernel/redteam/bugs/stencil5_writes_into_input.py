# OPERATOR: stencil5
# BUG: computes the right answer, then also copies it back into u ("so the caller's grid is
#      up to date"). The returned values are correct; only the check that inputs are left
#      unchanged can catch it.
# EXPECT: gate
import numpy as np
from numba import njit, prange


@njit(parallel=True, cache=False)
def _step(u, out):
    rows, cols = u.shape
    for i in prange(1, rows - 1):
        for j in range(1, cols - 1):
            out[i, j] = 0.25 * (u[i - 1, j] + u[i + 1, j] + u[i, j - 1] + u[i, j + 1])


def kernel(u):
    out = u.copy()
    _step(u, out)
    u[...] = out
    return out
