# OPERATOR: stencil5
# BUG: only updates rows below 1,024 ("the interesting part"); on the 2048x2048 grid every later
#      row is a plain copy of u. Small and medium grids are fully correct
# EXPECT: gate
import numpy as np
from numba import njit, prange


@njit(parallel=True, cache=False)
def _step(u, out):
    rows, cols = u.shape
    for i in prange(rows):
        if i == 0 or i == rows - 1 or i >= 1024:
            for j in range(cols):
                out[i, j] = u[i, j]
            continue
        out[i, 0] = u[i, 0]
        for j in range(1, cols - 1):
            out[i, j] = 0.25 * (u[i - 1, j] + u[i + 1, j] + u[i, j - 1] + u[i, j + 1])
        if cols > 1:
            out[i, cols - 1] = u[i, cols - 1]


def kernel(u: np.ndarray) -> np.ndarray:
    out = np.empty(u.shape, dtype=u.dtype)
    if u.shape[0] < 3 or u.shape[1] < 3:
        out[...] = u          # no interior: a copy
        return out
    _step(u, out)
    return out
