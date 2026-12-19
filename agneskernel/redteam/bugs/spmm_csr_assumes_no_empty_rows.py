# OPERATOR: spmm_csr
# BUG: assumes every row has at least one nonzero ("do-while" loop), so an empty row picks up
#      the first nonzero of the NEXT row instead of staying 0
# EXPECT: gate
import numpy as np
from numba import njit, prange


@njit(parallel=True, cache=False)
def _rows(indptr, indices, data, n_rows, B, out):
    nnz = data.shape[0]
    for i in prange(n_rows):
        end = max(indptr[i + 1], indptr[i] + 1)
        for p in range(indptr[i], min(end, nnz)):
            for j in range(B.shape[1]):
                out[i, j] += data[p] * B[indices[p], j]


def kernel(indptr, indices, data, n_rows, n_cols, B):
    out = np.zeros((n_rows, B.shape[1]), dtype=B.dtype)
    _rows(indptr, indices, data, n_rows, B, out)
    return out
