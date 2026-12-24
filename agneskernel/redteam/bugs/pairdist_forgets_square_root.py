# OPERATOR: pairdist
# BUG: returns squared distances. The ranking of neighbours is unchanged, so an application may
#      not notice, but every distance is wrong
# EXPECT: gate
import numpy as np
from numba import njit, prange


@njit(parallel=True, cache=False)
def _pairs(A, B, out):
    for i in prange(A.shape[0]):
        for j in range(B.shape[0]):
            s = 0.0
            for t in range(A.shape[1]):
                diff = np.float64(A[i, t]) - np.float64(B[j, t])
                s += diff * diff
            out[i, j] = s


def kernel(A, B):
    out = np.empty((A.shape[0], B.shape[0]), dtype=A.dtype)
    _pairs(A, B, out)
    return out
