# OPERATOR: softmax
# BUG: accumulates the row sum in the INPUT dtype (float32 for float32 inputs) with a plain
#      running sum. Over 4,096 columns that loses several bits: the oracle ULP check must
#      reject it even though allclose at rtol 1e-5 might not
# EXPECT: gate
import numpy as np
from numba import njit, prange


@njit(parallel=True, cache=False)
def _rows(x, out):
    for i in prange(x.shape[0]):
        m = x[i, 0]
        for j in range(x.shape[1]):
            if x[i, j] > m or np.isnan(x[i, j]):
                m = x[i, j]
        acc = np.zeros(1, dtype=x.dtype)     # the sum lives in float32 when x is float32
        for j in range(x.shape[1]):
            out[i, j] = np.exp(x[i, j] - m)
            acc[0] += out[i, j]
        for j in range(x.shape[1]):
            out[i, j] = out[i, j] / acc[0]


def kernel(x):
    out = np.empty(x.shape, dtype=x.dtype)
    _rows(x, out)
    return out
