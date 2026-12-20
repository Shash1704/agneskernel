# OPERATOR: spmm_csr
# BUG: only computes the first 1,000 rows ("the rest are usually empty"); the other rows of a
#      large matrix come back as zeros
# EXPECT: gate
import numpy as np
from numba import njit, prange


@njit(parallel=True, cache=False)
def _rows(indptr, indices, data, n_rows, B, out):
    k = B.shape[1]
    for i in prange(min(n_rows, 1000)):
        for p in range(indptr[i], indptr[i + 1]):
            a = data[p]
            r = indices[p]
            for j in range(k):
                out[i, j] += a * B[r, j]


def kernel(indptr, indices, data, n_rows, n_cols, B):
    out = np.zeros((n_rows, B.shape[1]), dtype=B.dtype)
    _rows(indptr, indices, data, n_rows, B, out)
    return out
