# OPERATOR: pairdist
# BUG: squares and adds in the INPUT dtype. In float32, squares of ~1e25 overflow to inf and
#      squares of ~1e-25 become 0, so large and tiny points get useless distances
# EXPECT: gate
import numpy as np
from numba import njit, prange


@njit(parallel=True, cache=False)
def _pairs(A, B, out):
    for i in prange(A.shape[0]):
        for j in range(B.shape[0]):
            s = A.dtype.type(0)
            for t in range(A.shape[1]):
                diff = A[i, t] - B[j, t]
                s += diff * diff
            out[i, j] = np.sqrt(s)


def kernel(A, B):
    out = np.empty((A.shape[0], B.shape[0]), dtype=A.dtype)
    _pairs(A, B, out)
    return out
