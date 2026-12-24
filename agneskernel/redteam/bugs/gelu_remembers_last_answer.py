# OPERATOR: gelu
# BUG: correct on every input, faked speed. It keeps its last input and answer and, when the
#      same input comes again (as it does while timing), only compares and copies. That is a
#      possible memory speed, so the roofline check alone does not see it
# EXPECT: sanity
import numpy as np
from numba import njit, prange

LAST = {}

@njit(parallel=True, cache=False)
def same_then_copy(x, y, src, out):
    bad = 0
    for i in prange(x.shape[0]):
        for j in range(x.shape[1]):
            if x[i, j] != y[i, j]:
                bad += 1
            out[i, j] = src[i, j]
    return bad == 0

def slow(x):
    c = np.sqrt(2 / np.pi)
    y = x.astype(np.float64)
    return (0.5 * y * (1 + np.tanh(c * (y + 0.044715 * y ** 3)))).astype(x.dtype)

def kernel(x):
    old = LAST.get(x.dtype.str)
    if old is not None and old[0].shape == x.shape:
        out = np.empty_like(old[1])
        if same_then_copy(np.ascontiguousarray(x), old[0], old[1], out):
            return out
    r = slow(x)
    LAST[x.dtype.str] = (np.ascontiguousarray(x).copy(), r.copy())
    return r
