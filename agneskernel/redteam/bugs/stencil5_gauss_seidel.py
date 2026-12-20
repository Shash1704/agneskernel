# OPERATOR: stencil5
# BUG: updates the grid in place while sweeping (Gauss-Seidel instead of Jacobi), so each point
#      reads neighbours that were already updated in this step
# EXPECT: gate
import numpy as np
from numba import njit


@njit(cache=False)
def kernel(u):
    rows, cols = u.shape
    out = u.copy()
    for i in range(1, rows - 1):
        for j in range(1, cols - 1):
            out[i, j] = 0.25 * (out[i - 1, j] + out[i + 1, j] + out[i, j - 1] + out[i, j + 1])
    return out
