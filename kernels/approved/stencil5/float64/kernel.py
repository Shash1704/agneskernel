import numpy as np
from numba import njit, prange


@njit(parallel=True, cache=False)
def _stencil5_f32(u, out, rows, cols):
    for i in prange(1, rows - 1):
        for j in range(1, cols - 1):
            s = u[i - 1, j] + u[i + 1, j] + u[i, j - 1] + u[i, j + 1]
            out[i, j] = 0.25 * s


@njit(parallel=True, cache=False)
def _stencil5_f64(u, out, rows, cols):
    for i in prange(1, rows - 1):
        for j in range(1, cols - 1):
            s = u[i - 1, j] + u[i + 1, j] + u[i, j - 1] + u[i, j + 1]
            out[i, j] = 0.25 * s


def kernel(u: np.ndarray) -> np.ndarray:
    out = u.copy()
    rows, cols = u.shape
    if rows >= 3 and cols >= 3:
        if u.dtype == np.float32:
            _stencil5_f32(u, out, rows, cols)
        elif u.dtype == np.float64:
            _stencil5_f64(u, out, rows, cols)
    return out
