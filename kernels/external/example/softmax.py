# OPERATOR: softmax
# SOURCE: example
# AUTHOR: Team The Companions (worked example of the format)
# MODEL: hand-written
# NOTE: kernels written outside Agnes go through the same safety scan, hidden-input gate
#       and benchmark as Agnes kernels. Same rules: only numpy, numba and math; no fastmath.
import math

import numpy as np
from numba import njit, prange


@njit(parallel=True, cache=False)
def _rows(x, out):
    for i in prange(x.shape[0]):
        m = -math.inf
        for j in range(x.shape[1]):
            if x[i, j] > m or math.isnan(x[i, j]):
                m = x[i, j]
            if math.isnan(m):
                break
        s = 0.0
        for j in range(x.shape[1]):
            e = math.exp(x[i, j] - m)
            out[i, j] = e
            s += e
        for j in range(x.shape[1]):
            out[i, j] = out[i, j] / s


def kernel(x: np.ndarray) -> np.ndarray:
    out = np.empty(x.shape, dtype=x.dtype)
    _rows(x, out)
    return out
