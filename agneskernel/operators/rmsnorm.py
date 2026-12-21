"""RMSNorm over the last axis, eps 1e-6, no affine (no weight).

    out = x / sqrt(mean(x ** 2) + 1e-6)

A spec shape [rows, cols] is a batch of `rows` vectors of length `cols`. Used instead of
LayerNorm in LLaMA-style models: no mean subtraction, so no cancellation, but the sum of
squares must still be accumulated accurately and eps must sit inside the square root.
"""

from __future__ import annotations

import numpy as np

from agneskernel.types import Case, Relation

SIGNATURE = "def kernel(x: np.ndarray) -> np.ndarray"


def reference(x: np.ndarray) -> np.ndarray:
    """RMSNorm over the last axis: x / sqrt(mean(x^2) + 1e-6). Output dtype equals input
    dtype. A row containing NaN becomes all NaN; a row containing inf becomes 0 for finite
    elements and NaN where the inf was (inf / inf)."""
    with np.errstate(invalid="ignore", over="ignore"):
        return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-6)


def exact(x: np.ndarray) -> np.ndarray:
    """RMSNorm in mpmath at the caller's precision (the oracle for small float64 cases).
    Rows with NaN or inf have no oracle value (the gate judges them against the reference)."""
    import mpmath

    eps = mpmath.mpf(float(np.float64(1e-6)))
    out = np.empty(x.shape, dtype=object)
    for i, row in enumerate(np.asarray(x, dtype=np.float64)):
        if not np.isfinite(row).all():
            out[i] = [mpmath.nan] * len(row)
            continue
        vals = [mpmath.mpf(float(v)) for v in row]
        s = mpmath.sqrt(mpmath.fsum([v * v for v in vals]) / len(vals) + eps)
        out[i] = [v / s for v in vals]
    return out


# Order matters: the random stream is drawn in this order, so a seed reproduces a run.
# The first case is also the benchmark input.
CASE_KINDS = (
    "normal",          # ~N(0, 1), like activations
    "large",           # ~1e15 (float32) / ~1e100 (float64): big, but the sum of squares fits
    "tiny",            # ~1e-4: mean square ~1e-8, far below eps, so eps decides
    "zero_rows",       # some rows all zero: output 0
    "spike",           # one value per row 1e3 x larger than the rest
    "mixed_sign",      # uniform in [-50, 50]
    "non_contiguous",  # a transposed view (Fortran strides)
    "with_nan",        # one NaN: its whole row becomes NaN
    "with_inf",        # one inf: the rest of its row becomes 0, the inf itself NaN
)


def _make(kind: str, shape: tuple[int, int], dtype: np.dtype, rng: np.random.Generator) -> np.ndarray:
    rows, cols = shape
    if kind == "non_contiguous":
        return rng.standard_normal((cols, rows)).astype(dtype).T
    x = rng.standard_normal(shape)
    if kind == "large":
        x = (1e15 if dtype == np.float32 else 1e100) * x
    elif kind == "tiny":
        x = 1e-4 * x
    elif kind == "zero_rows":
        x[rng.random(rows) < 0.5] = 0.0
    elif kind == "spike":
        x[np.arange(rows), rng.integers(cols, size=rows)] *= 1e3
    elif kind == "mixed_sign":
        x = rng.uniform(-50.0, 50.0, shape)
    elif kind == "with_nan":
        x[rng.integers(rows), rng.integers(cols)] = np.nan
    elif kind == "with_inf":
        x[rng.integers(rows), rng.integers(cols)] = np.inf
    return np.ascontiguousarray(x, dtype=dtype)


def make_cases(dtype: np.dtype, shape: tuple, rng: np.random.Generator) -> list[Case]:
    """The hidden cases for one dtype and spec shape [rows, cols]."""
    if len(shape) != 2:
        raise ValueError(f"rmsnorm expects a 2D shape [rows, cols], got {list(shape)}")
    shape = (int(shape[0]), int(shape[1]))
    return [Case(kind, (_make(kind, shape, np.dtype(dtype), rng),)) for kind in CASE_KINDS]


def bytes_moved(x: np.ndarray) -> int:
    """Read x once, write the output once."""
    return 2 * x.nbytes


def flops(x: np.ndarray) -> int:
    """Per element: square, add, divide (3); the per-row sqrt is negligible."""
    return 3 * x.size


# --- Metamorphic relations ----------------------------------------------------------------

def _keep_layout(like: np.ndarray, v: np.ndarray) -> np.ndarray:
    return np.asfortranarray(v) if like.flags.f_contiguous and not like.flags.c_contiguous else np.ascontiguousarray(v)


def _double(args: tuple, rng: np.random.Generator) -> list[tuple]:
    (x,) = args
    return [(_keep_layout(x, x * x.dtype.type(2.0)),)]


def _negate(args: tuple, rng: np.random.Generator) -> list[tuple]:
    (x,) = args
    return [(_keep_layout(x, -x),)]


def _reverse_rows(args: tuple, rng: np.random.Generator) -> list[tuple]:
    (x,) = args
    return [(_keep_layout(x, x[::-1]),)]


RELATIONS = [
    Relation(
        name="scale_invariance",
        description="rmsnorm(2x) == rmsnorm(x), up to the effect of eps (the reference shows how much)",
        inputs=_double,
        check=lambda args, outs: (outs[1], outs[0]),
    ),
    Relation(
        name="sign_flip",
        description="rmsnorm(-x) == -rmsnorm(x) bit for bit: squares do not see the sign",
        inputs=_negate,
        check=lambda args, outs: (outs[1], -outs[0]),
        exact=True,
    ),
    Relation(
        name="row_permutation",
        description="reordering the rows reorders the output rows the same way, bit for bit",
        inputs=_reverse_rows,
        check=lambda args, outs: (outs[1], outs[0][::-1]),
        exact=True,
    ),
]
