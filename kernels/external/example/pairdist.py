# OPERATOR: pairdist
# SOURCE: example
# AUTHOR: Team The Companions (worked example of the format)
# MODEL: hand-written
# NOTE: one thread per point of A. Without fastmath a sum cannot be vectorized along one pair
#       (that would reorder the additions), so B is transposed once and each dimension is added for
#       all points of B at the same time: the same additions in the same order, but in vectors.
import numpy as np
from numba import njit, prange


@njit(parallel=True, cache=False)
def _pairs(A, Bt, out):
    d = Bt.shape[0]
    m = Bt.shape[1]
    for i in prange(A.shape[0]):
        total = np.zeros(m, dtype=np.float64)
        for t in range(d):
            a = np.float64(A[i, t])
            col = Bt[t]
            for j in range(m):
                diff = a - col[j]
                total[j] += diff * diff
        for j in range(m):
            out[i, j] = np.sqrt(total[j])


def kernel(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    out = np.empty((A.shape[0], B.shape[0]), dtype=A.dtype)
    _pairs(np.ascontiguousarray(A), np.ascontiguousarray(B.T), out)
    return out
