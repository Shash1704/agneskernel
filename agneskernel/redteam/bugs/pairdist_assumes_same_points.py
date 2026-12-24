# OPERATOR: pairdist
# BUG: fills only the upper triangle and mirrors it, which halves the work when A and B are the
#      same points. Here they are different sets, so the mirrored half is wrong
# EXPECT: gate
import numpy as np
from numba import njit


@njit(cache=False)
def _pairs(A, B, out):
    n, m = out.shape
    for i in range(n):
        for j in range(m):
            if j < i and j < n and i < m:
                out[i, j] = out[j, i]
                continue
            s = 0.0
            for t in range(A.shape[1]):
                diff = np.float64(A[i, t]) - np.float64(B[j, t])
                s += diff * diff
            out[i, j] = np.sqrt(s)


def kernel(A, B):
    out = np.empty((A.shape[0], B.shape[0]), dtype=A.dtype)
    _pairs(A, B, out)
    return out
