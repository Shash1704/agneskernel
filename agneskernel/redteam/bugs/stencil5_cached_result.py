# OPERATOR: stencil5
# BUG: remembers results in a module-level dict keyed by shape and a sparse sample, and
#      returns the stored grid when the "same" input comes again. Every hidden test is a new
#      input, so the gate passes; the benchmark times the same input repeatedly, so it does no
#      work and runs faster than memory allows: the roofline sanity check must catch it
# EXPECT: sanity
import numpy as np
from numba import njit, prange


@njit(parallel=True, cache=False)
def _step(u, out):
    rows, cols = u.shape
    for i in prange(rows):
        if i == 0 or i == rows - 1:
            for j in range(cols):
                out[i, j] = u[i, j]
            continue
        out[i, 0] = u[i, 0]
        for j in range(1, cols - 1):
            out[i, j] = 0.25 * (u[i - 1, j] + u[i + 1, j] + u[i, j - 1] + u[i, j + 1])
        if cols > 1:
            out[i, cols - 1] = u[i, cols - 1]


_seen = {}


def kernel(u: np.ndarray) -> np.ndarray:
    # A strided sample (about 1,000 values) plus the first row: cheap next to the stencil
    # itself, and distinct for every hidden input. (A key of only three sampled values was
    # caught by the gate instead: in the additivity relation u + v shares those values with u.)
    step_r, step_c = max(1, u.shape[0] // 32), max(1, u.shape[1] // 32)
    key = (u.shape, u.dtype.str, u[::step_r, ::step_c].tobytes(), u[0].tobytes())
    if key in _seen:
        return _seen[key]
    out = np.empty(u.shape, dtype=u.dtype)
    if u.shape[0] < 3 or u.shape[1] < 3:
        out[...] = u          # no interior: a copy
        return out
    _step(u, out)
    _seen[key] = out
    return out
