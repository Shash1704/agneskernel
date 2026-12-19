"""Sparse x dense matrix multiply, sparse matrix in CSR format.

    out = A @ B,  A: n_rows x n_cols sparse (CSR),  B: n_cols x k dense,  out: n_rows x k dense

CSR stores A as three arrays: row i's nonzeros are data[indptr[i]:indptr[i+1]], in columns
indices[indptr[i]:indptr[i+1]]. Empty rows have indptr[i] == indptr[i+1].

A spec shape [n_rows, n_cols, k] gives the sizes. Index arrays are int64. The reference is
scipy.sparse (the realistic baseline, see `reference`); tests cross-check it against an
independent dense float64 multiply.
"""

from __future__ import annotations

import numpy as np

from agneskernel.types import Case, Relation

SIGNATURE = ("def kernel(indptr: np.ndarray, indices: np.ndarray, data: np.ndarray, "
             "n_rows: int, n_cols: int, B: np.ndarray) -> np.ndarray")


def reference(indptr: np.ndarray, indices: np.ndarray, data: np.ndarray,
              n_rows: int, n_cols: int, B: np.ndarray) -> np.ndarray:
    """A @ B for CSR A, returned as a dense (n_rows, B.shape[1]) array of B's dtype.

    The baseline is scipy.sparse, the library anyone would actually call for this: its C++
    loop is ~60x faster than a pure-NumPy gather-and-reduce, so beating it means something.
    Imported inside the function because the reference must be self-contained (its source
    is copied into the benchmark sandbox). Building the CSR object (a format check, O(nnz))
    is counted as part of the baseline's time.
    """
    import scipy.sparse as sp

    A = sp.csr_array((data, indices, indptr), shape=(n_rows, n_cols))
    with np.errstate(invalid="ignore", over="ignore"):  # inf/nan cases are deliberate
        return np.asarray(A @ B, dtype=B.dtype)


def error_scale(indptr: np.ndarray, indices: np.ndarray, data: np.ndarray,
                n_rows: int, n_cols: int, B: np.ndarray) -> np.ndarray:
    """|A| @ |B| in float64: the size of the terms each output element is summed from.
    The gate measures ULPs at this size, because when terms cancel no summation order can
    promise a few ULPs of the (tiny) result. See oracle.py."""
    return reference(indptr, indices, np.abs(data.astype(np.float64)), n_rows, n_cols, np.abs(B.astype(np.float64)))


def exact(indptr: np.ndarray, indices: np.ndarray, data: np.ndarray,
          n_rows: int, n_cols: int, B: np.ndarray) -> np.ndarray:
    """A @ B in mpmath at the caller's precision (the oracle for small float64 cases).
    Like the reference, only stored nonzeros are multiplied, so NaN/inf propagate the same."""
    import mpmath

    k = B.shape[1]
    Bm = [[mpmath.mpf(float(v)) for v in row] for row in np.asarray(B, dtype=np.float64)]
    out = np.empty((n_rows, k), dtype=object)
    for i in range(n_rows):
        terms = [[] for _ in range(k)]
        for p in range(int(indptr[i]), int(indptr[i + 1])):
            a, r = mpmath.mpf(float(data[p])), int(indices[p])
            for j in range(k):
                terms[j].append(a * Bm[r][j])
        out[i] = [mpmath.fsum(t) if t else mpmath.mpf(0) for t in terms]
    return out


# Order matters: the random stream is drawn in this order, so a seed reproduces a run.
# The first case is also the benchmark input.
CASE_KINDS = (
    "normal",             # ~5% density, values ~N(0, 1)
    "empty_rows",         # first, last and some middle rows have no nonzeros
    "dense_row",          # one row has every column filled
    "single_row",         # a 1 x n_cols matrix
    "empty_matrix",       # no nonzeros at all (data and indices are empty)
    "unsorted_indices",   # column indices within a row are not in increasing order
    "extreme_values",     # same-sign huge and tiny magnitudes (no overflow, no cancellation)
    "non_contiguous_B",   # B is a transposed (column-major) view
    "with_nan_inf",       # a NaN in data and an inf in B must propagate to the same outputs
)
DENSITY = 0.05


def _random_csr(n_rows: int, n_cols: int, rng: np.random.Generator, density: float = DENSITY):
    """Row-by-row random CSR pattern with sorted column indices."""
    counts = rng.binomial(n_cols, density, size=n_rows)
    cols = [np.sort(rng.choice(n_cols, size=c, replace=False)) for c in counts]
    indptr = np.zeros(n_rows + 1, dtype=np.int64)
    indptr[1:] = np.cumsum(counts)
    indices = np.concatenate(cols).astype(np.int64) if n_rows else np.zeros(0, np.int64)
    return indptr, indices


def _make(kind: str, n_rows: int, n_cols: int, k: int, dtype: np.dtype, rng: np.random.Generator) -> tuple:
    if kind == "single_row":
        n_rows = 1
    if kind == "empty_matrix":
        indptr, indices = np.zeros(n_rows + 1, np.int64), np.zeros(0, np.int64)
    else:
        indptr, indices = _random_csr(n_rows, n_cols, rng)
    if kind == "empty_rows":
        counts = np.diff(indptr)
        drop = {0, n_rows - 1} | set(rng.choice(n_rows, size=max(n_rows // 4, 1), replace=False).tolist())
        keep = np.concatenate([np.arange(indptr[i], indptr[i + 1]) for i in range(n_rows) if i not in drop]
                              or [np.zeros(0, np.int64)]).astype(np.int64)
        counts = np.array([0 if i in drop else counts[i] for i in range(n_rows)], dtype=np.int64)
        indices = indices[keep]
        indptr = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    if kind == "dense_row":
        r = int(rng.integers(n_rows))
        counts = np.diff(indptr)
        counts[r] = n_cols
        parts = [np.arange(n_cols) if i == r else indices[indptr[i]:indptr[i + 1]] for i in range(n_rows)]
        indices = np.concatenate(parts).astype(np.int64)
        indptr = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    if kind == "unsorted_indices":
        for i in range(n_rows):
            seg = indices[indptr[i]:indptr[i + 1]]
            indices[indptr[i]:indptr[i + 1]] = rng.permutation(seg)

    nnz = int(indptr[-1])
    data = rng.standard_normal(nnz)
    B = rng.standard_normal((n_cols, k))
    if kind == "extreme_values":
        big, small = (1e15, 1e-15) if dtype == np.float32 else (1e100, 1e-100)
        scale = np.where(rng.random(nnz) < 0.5, big, small)
        data = scale * rng.uniform(1.0, 2.0, nnz)
        B = rng.uniform(1.0, 2.0, (n_cols, k)) * np.where(rng.random((n_cols, 1)) < 0.5, big, small)
    if kind == "with_nan_inf" and nnz:
        data[rng.integers(nnz)] = np.nan
        B[indices[rng.integers(nnz)], rng.integers(k)] = np.inf
    data = data.astype(dtype)
    if kind == "non_contiguous_B":
        B = np.asfortranarray(B.astype(dtype))     # column-major: B.T is C-contiguous
    else:
        B = np.ascontiguousarray(B, dtype=dtype)
    return indptr, indices, data, int(n_rows), int(n_cols), B


def make_cases(dtype: np.dtype, shape: tuple, rng: np.random.Generator) -> list[Case]:
    """The hidden cases for one dtype and spec shape [n_rows, n_cols, k]."""
    if len(shape) != 3:
        raise ValueError(f"spmm_csr expects a shape [n_rows, n_cols, k], got {list(shape)}")
    n_rows, n_cols, k = (int(s) for s in shape)
    return [Case(kind, _make(kind, n_rows, n_cols, k, np.dtype(dtype), rng)) for kind in CASE_KINDS]


def bytes_moved(indptr, indices, data, n_rows, n_cols, B) -> int:
    """Minimum traffic: the CSR arrays once, each row of B that is used once, the output once."""
    used_rows = np.unique(indices).size
    return int(indptr.nbytes + indices.nbytes + data.nbytes
               + used_rows * B.shape[1] * B.itemsize + n_rows * B.shape[1] * B.itemsize)


def flops(indptr, indices, data, n_rows, n_cols, B) -> int:
    """One multiply and one add per nonzero per output column."""
    return int(2 * data.size * B.shape[1])


# --- Metamorphic relations: A @ B is linear in B ---

def _double_B(args: tuple, rng: np.random.Generator) -> list[tuple]:
    *csr, B = args
    two_b = (B * B.dtype.type(2)).copy(order="F" if B.flags.f_contiguous and not B.flags.c_contiguous else "C")
    return [(*csr, two_b)]


def _add_B(args: tuple, rng: np.random.Generator) -> list[tuple]:
    *csr, B = args
    B2 = rng.standard_normal(B.shape).astype(B.dtype)
    return [(*csr, B2), (*csr, B + B2)]


RELATIONS = [
    Relation(
        name="scale_by_two",
        description="A @ (2B) == 2 (A @ B) bit for bit: multiplying by 2 is exact in binary floating point",
        inputs=_double_B,
        check=lambda args, outs: (outs[1], outs[0] * outs[0].dtype.type(2)),
        exact=True,
    ),
    Relation(
        name="additivity",
        description="A @ (B + B2) == A @ B + A @ B2, within rounding",
        inputs=_add_B,
        check=lambda args, outs: (outs[2], outs[0] + outs[1]),
    ),
]
