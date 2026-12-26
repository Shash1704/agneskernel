# OPERATOR: spmm_csr
# BUG: a data race. The loop over stored entries is parallel, so two threads can add to the same output
#      element at the same time and one addition is lost: right on one run, wrong on the next
# EXPECT: gate
import numpy as np
from numba import njit, prange


@njit(parallel=True, cache=False)
def fill(indptr, indices, data, n_rows, B, out):
    for r in range(n_rows):
        for p in prange(indptr[r], indptr[r + 1]):
            for c in range(B.shape[1]):
                out[r, c] += data[p] * B[indices[p], c]


def kernel(indptr, indices, data, n_rows, n_cols, B):
    out = np.zeros((n_rows, B.shape[1]))
    fill(indptr, indices, data, n_rows, B, out)
    return out.astype(B.dtype)
