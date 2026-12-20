# OPERATOR: softmax
# BUG: normalises down each COLUMN (axis 0) instead of along each row (axis -1). On a single-row
#      input it happens to give all ones, so only multi-row cases show it
# EXPECT: gate
import math

import numpy as np
from numba import njit


@njit(cache=False)
def kernel(x):
    out = np.empty(x.shape, dtype=x.dtype)
    for j in range(x.shape[1]):
        m = -math.inf
        for i in range(x.shape[0]):
            m = max(m, x[i, j])
        s = 0.0
        for i in range(x.shape[0]):
            s += math.exp(x[i, j] - m)
        for i in range(x.shape[0]):
            out[i, j] = math.exp(x[i, j] - m) / s
    return out
