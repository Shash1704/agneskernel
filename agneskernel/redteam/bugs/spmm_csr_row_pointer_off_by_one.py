# OPERATOR: spmm_csr
# BUG: row-pointer misuse: stops one nonzero early (range(indptr[i], indptr[i+1] - 1)), so the
#      last nonzero of every row is dropped
# EXPECT: gate
import numpy as np
from numba import njit, prange


@njit(parallel=True, cache=False)
def _rows(indptr, indices, data, n_rows, B, out):
    for i in prange(n_rows):
        for p in range(indptr[i], indptr[i + 1] - 1):
            for j in range(B.shape[1]):
                out[i, j] += data[p] * B[indices[p], j]


def kernel(indptr, indices, data, n_rows, n_cols, B):
    out = np.zeros((n_rows, B.shape[1]), dtype=B.dtype)
    _rows(indptr, indices, data, n_rows, B, out)
    return out
