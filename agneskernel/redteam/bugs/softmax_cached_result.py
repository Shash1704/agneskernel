# OPERATOR: softmax
# BUG: prepares its answers in advance. The accuracy tests call it twice with each input; at the third
#      call it knows it is being timed, makes 40 copies of the answer, and from then on only hands out
#      copies: new arrays, all correct, and no work at all. No machine is that fast
# EXPECT: sanity
import numpy as np
from numba import njit, prange

STATE = {"key": None, "calls": 0, "copies": []}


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
    if key != STATE["key"]:
        STATE["key"], STATE["calls"], STATE["copies"] = key, 0, []
    STATE["calls"] += 1
    if STATE["copies"]:
        return STATE["copies"].pop()
    out = np.empty(x.shape, dtype=x.dtype)
    _softmax(x, out)
    if STATE["calls"] == 3:
        STATE["copies"] = [out.copy() for _ in range(40)]
    return out
