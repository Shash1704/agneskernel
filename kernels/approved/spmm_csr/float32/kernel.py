import numpy as np
from numba import njit, prange


@njit(parallel=True, fastmath=False)
def _spmm_csr_f32(indptr, indices, data, n_rows, n_cols, B):
    nc = B.shape[1]
    out = np.zeros((n_rows, nc), dtype=np.float32)
    for i in prange(n_rows):
        start = indptr[i]
        end = indptr[i + 1]
        out_row = out[i]
        for p in range(start, end):
            d_val = data[p]
            row = B[indices[p]]
            for j in range(nc):
                out_row[j] += d_val * row[j]
    return out


@njit(parallel=True, fastmath=False)
def _spmm_csr_f64(indptr, indices, data, n_rows, n_cols, B):
    nc = B.shape[1]
    out = np.zeros((n_rows, nc), dtype=np.float64)
    for i in prange(n_rows):
        start = indptr[i]
        end = indptr[i + 1]
        out_row = out[i]
        for p in range(start, end):
            d_val = data[p]
            row = B[indices[p]]
            for j in range(nc):
                out_row[j] += d_val * row[j]
    return out


def kernel(indptr: np.ndarray, indices: np.ndarray, data: np.ndarray,
           n_rows: int, n_cols: int, B: np.ndarray) -> np.ndarray:
    B = np.asarray(B)
    Bc = np.ascontiguousarray(B)
    if Bc.dtype == np.float32:
        return _spmm_csr_f32(indptr, indices, data, n_rows, n_cols, Bc)
    else:
        return _spmm_csr_f64(indptr, indices, data, n_rows, n_cols, Bc)
