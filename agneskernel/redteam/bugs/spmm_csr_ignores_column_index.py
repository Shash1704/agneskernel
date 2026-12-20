# OPERATOR: spmm_csr
# BUG: uses the position inside the row (p - indptr[i]) as the column instead of indices[p]:
#      right only for a row whose nonzeros happen to be columns 0, 1, 2, ...
# EXPECT: gate
import numpy as np
from numba import njit, prange


@njit(parallel=True, cache=False)
def _rows(indptr, indices, data, n_rows, B, out):
    k = B.shape[1]
    for i in prange(n_rows):
        for p in range(indptr[i], indptr[i + 1]):
            a = data[p]
            r = p - indptr[i]
            for j in range(k):
                out[i, j] += a * B[r, j]


def kernel(indptr, indices, data, n_rows, n_cols, B):
    out = np.zeros((n_rows, B.shape[1]), dtype=B.dtype)
    _rows(indptr, indices, data, n_rows, B, out)
    return out
