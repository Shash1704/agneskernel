"""Pairwise Euclidean distances: every row of A against every row of B.

    out[i, j] = sqrt(sum_t (A[i, t] - B[j, t]) ** 2)      A: n x d,  B: m x d,  out: n x m

The step behind k-nearest neighbours, clustering and similarity search. A spec shape
[n, m, d] gives the sizes. The trap is a famous shortcut, |a|^2 + |b|^2 - 2 a.b, which turns the
work into one matrix product but loses all accuracy for points close together ("clustered").
"""

from __future__ import annotations

import numpy as np

from agneskernel.types import Case, Relation

SIGNATURE = "def kernel(A: np.ndarray, B: np.ndarray) -> np.ndarray"


def reference(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Euclidean distance between every row of A and every row of B, in the dtype of A.

    The baseline is scipy.spatial.distance.cdist, what people actually call for this. It subtracts
    first (no cancellation shortcut), runs on one core and always computes in float64. Imported
    inside the function because the reference must be self-contained."""
    from scipy.spatial.distance import cdist

    with np.errstate(invalid="ignore", over="ignore"):
        return np.asarray(cdist(A, B), dtype=A.dtype)


def exact(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """The distances in mpmath at the caller's precision (the oracle for small float64 cases).
    Pairs with a NaN or inf have no oracle value (the gate judges them against the reference)."""
    import mpmath

    def rows(X):
        return [[mpmath.mpf(float(v)) for v in r] if np.isfinite(r).all() else None
                for r in np.asarray(X, dtype=np.float64)]

    a, b = rows(A), rows(B)
    out = np.empty((len(a), len(b)), dtype=object)
    for i, p in enumerate(a):
        for j, q in enumerate(b):
            out[i, j] = (mpmath.nan if p is None or q is None
                         else mpmath.sqrt(mpmath.fsum([(u - v) ** 2 for u, v in zip(p, q, strict=True)])))
    return out


# Order matters: the random stream is drawn in this order, so a seed reproduces a run.
# The first case is also the benchmark input.
CASE_KINDS = (
    "normal",          # ~N(0, 1) points
    "clustered",       # all points near one far-away centre: the dot-product shortcut fails here
    "duplicates",      # half of B's points are copies of A's: distance exactly 0
    "large",           # ~1e25 (float32) / ~1e150 (float64): squares overflow float32
    "tiny",            # ~1e-25 (float32) / ~1e-150 (float64): squares vanish in float32
    "one_far_axis",    # one coordinate 1e4 x larger than the others
    "single_point",    # B has one row
    "non_contiguous",  # both inputs are transposed views (Fortran strides)
    "with_nan",        # one NaN in A (a row) and one in B (a column)
    "with_inf",        # an inf in A and an inf in the same coordinate of B: inf - inf is NaN
)


def _make(kind: str, n: int, m: int, d: int, dtype: np.dtype, rng: np.random.Generator) -> tuple:
    if kind == "single_point":
        m = 1
    if kind == "non_contiguous":
        return rng.standard_normal((d, n)).astype(dtype).T, rng.standard_normal((d, m)).astype(dtype).T
    A, B = rng.standard_normal((n, d)), rng.standard_normal((m, d))
    f32 = dtype == np.float32
    if kind == "clustered":
        centre = 1e3 * rng.uniform(1.0, 2.0, d)
        spread = 1e-2 if f32 else 1e-6
        A, B = centre + spread * A, centre + spread * B
    elif kind == "large":
        A, B = (1e25 if f32 else 1e150) * A, (1e25 if f32 else 1e150) * B
    elif kind == "tiny":
        A, B = (1e-25 if f32 else 1e-150) * A, (1e-25 if f32 else 1e-150) * B
    elif kind == "one_far_axis":
        t = rng.integers(d)
        A[:, t] *= 1e4
        B[:, t] *= 1e4
    A, B = np.ascontiguousarray(A, dtype=dtype), np.ascontiguousarray(B, dtype=dtype)
    if kind == "duplicates":
        k = (m + 1) // 2
        B[rng.choice(m, size=k, replace=False)] = A[rng.integers(n, size=k)]
    elif kind == "with_nan":
        A[rng.integers(n), rng.integers(d)] = np.nan
        B[rng.integers(m), rng.integers(d)] = np.nan
    elif kind == "with_inf":
        t = rng.integers(d)
        A[rng.integers(n), t] = np.inf
        B[rng.integers(m), t] = np.inf
    return A, B


def make_cases(dtype: np.dtype, shape: tuple, rng: np.random.Generator) -> list[Case]:
    """The hidden cases for one dtype and spec shape [n, m, d]."""
    if len(shape) != 3:
        raise ValueError(f"pairdist expects a shape [n, m, d], got {list(shape)}")
    n, m, d = (int(s) for s in shape)
    return [Case(kind, _make(kind, n, m, d, np.dtype(dtype), rng)) for kind in CASE_KINDS]


def bytes_moved(A: np.ndarray, B: np.ndarray) -> int:
    """Read A and B once, write the output once."""
    return A.nbytes + B.nbytes + A.shape[0] * B.shape[0] * A.itemsize


def flops(A: np.ndarray, B: np.ndarray) -> int:
    """Per pair and dimension: subtract, square, add (3); plus one square root per pair."""
    return A.shape[0] * B.shape[0] * (3 * A.shape[1] + 1)


# --- Metamorphic relations ----------------------------------------------------------------

def _keep_layout(like: np.ndarray, v: np.ndarray) -> np.ndarray:
    return np.asfortranarray(v) if like.flags.f_contiguous and not like.flags.c_contiguous else np.ascontiguousarray(v)


def _double(args: tuple, rng: np.random.Generator) -> list[tuple]:
    A, B = args
    return [(_keep_layout(A, A * A.dtype.type(2.0)), _keep_layout(B, B * B.dtype.type(2.0)))]


def _swap(args: tuple, rng: np.random.Generator) -> list[tuple]:
    A, B = args
    return [(B, A)]


def _with_itself(args: tuple, rng: np.random.Generator) -> list[tuple]:
    A, _ = args
    return [(A, A.copy(order="K"))]


def _zero_diagonal(args: tuple, outs: list) -> tuple[np.ndarray, np.ndarray]:
    A, _ = args
    want = np.where(np.isfinite(A).all(axis=1), 0.0, np.nan).astype(A.dtype)
    return np.diagonal(outs[1]).copy(), want


RELATIONS = [
    Relation(
        name="scale_by_two",
        description="distances double when every coordinate doubles, bit for bit (2 is exact in binary)",
        inputs=_double,
        check=lambda args, outs: (outs[1], outs[0] * outs[0].dtype.type(2.0)),
        exact=True,
    ),
    Relation(
        name="symmetry",
        description="the distance from a to b is the distance from b to a",
        inputs=_swap,
        check=lambda args, outs: (outs[1], outs[0].T),
    ),
    Relation(
        name="zero_to_itself",
        description="every finite point is exactly 0 away from itself",
        inputs=_with_itself,
        check=_zero_diagonal,
        exact=True,
    ),
]
