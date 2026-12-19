# OPERATOR: spmm_csr
# SOURCE: example
# AUTHOR: Team The Companions (worked example of the format)
# MODEL: hand-written
# NOTE: one thread per row (rows are independent); each row's terms are added in storage
#       order, like the reference, so rounding matches.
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
                out[i, j] += a * B[r, j]


def kernel(indptr, indices, data, n_rows, n_cols, B):
    out = np.zeros((n_rows, B.shape[1]), dtype=B.dtype)
    _rows(indptr, indices, data, n_rows, B, out)
    return out
