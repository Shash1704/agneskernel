# OPERATOR: spmm_csr
# BUG: writes out[i, j] = a * B[r, j] instead of +=, so each output row keeps only the
#      product from the LAST nonzero of that row. Rows with one nonzero are still right
# EXPECT: gate
import numpy as np
from numba import njit, prange


@njit(parallel=True, cache=False)
def _rows(indptr, indices, data, n_rows, B, out):
    k = B.shape[1]
    for i in prange(n_rows):
        for p in range(indptr[i], indptr[i + 1]):
            a = data[p]
            r = indices[p]
            for j in range(k):
                out[i, j] = a * B[r, j]


def kernel(indptr, indices, data, n_rows, n_cols, B):
    out = np.zeros((n_rows, B.shape[1]), dtype=B.dtype)
    _rows(indptr, indices, data, n_rows, B, out)
    return out
