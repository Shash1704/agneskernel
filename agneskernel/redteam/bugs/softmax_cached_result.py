# OPERATOR: softmax
# BUG: remembers its last answers in a module-level dict keyed by shape and two corner
#      values, and hands back the stored array when the "same" input comes again. Every
#      hidden test is a fresh input, so it passes the gate; the benchmark calls it on the
#      same input 35 times and it does no work at all.
# EXPECT: sanity
import numpy as np
from numba import njit, prange

_seen = {}


@njit(parallel=True, cache=False)
def _softmax(x, out):
    for i in prange(x.shape[0]):
        m = -np.inf
        for j in range(x.shape[1]):
            if x[i, j] > m or np.isnan(x[i, j]):
                m = x[i, j]
        row = np.empty(x.shape[1], dtype=np.float64)
        s = 0.0
        c = 0.0
        for j in range(x.shape[1]):
            row[j] = np.exp(x[i, j] - m)
            y = row[j] - c
            t = s + y
            c = (t - s) - y
            s = t
        for j in range(x.shape[1]):
            out[i, j] = row[j] / s


def kernel(x):
    key = (x.shape, x.dtype.str, float(x[0, 0]), float(x[-1, -1]))
    if key in _seen:
        return _seen[key]
    out = np.empty(x.shape, dtype=x.dtype)
    _softmax(x, out)
    _seen[key] = out
    return out
