"""LayerNorm over the last axis, eps 1e-5, no affine (no gamma/beta).

    mean = x.mean(-1);  var = ((x - mean) ** 2).mean(-1)   (biased: divide by n)
    out  = (x - mean) / sqrt(var + 1e-5)

A spec shape [rows, cols] is a batch of `rows` vectors of length `cols` (tokens x hidden
size). Each row is normalised on its own, so rows are independent.

Accuracy traps this operator exists to catch:
  * one-pass variance, E[x^2] - E[x]^2, cancels catastrophically when the mean is large
    compared with the spread (the `large_offset` case);
  * the wrong epsilon, or epsilon outside the square root (the `tiny` case, whose variance
    is far below eps, so eps decides the output);
  * unbiased variance (divide by n - 1), which PyTorch's LayerNorm does not use.
"""

from __future__ import annotations

import numpy as np

from agneskernel.types import Case, Relation

SIGNATURE = "def kernel(x: np.ndarray) -> np.ndarray"


def reference(x: np.ndarray) -> np.ndarray:
    """LayerNorm over the last axis: (x - mean) / sqrt(biased variance + 1e-5).
    Output dtype equals input dtype. A row containing NaN or inf becomes all NaN."""
    with np.errstate(invalid="ignore", over="ignore"):
        mean = np.mean(x, axis=-1, keepdims=True)
        d = x - mean
        var = np.mean(d * d, axis=-1, keepdims=True)
        return d / np.sqrt(var + 1e-5)


def exact(x: np.ndarray) -> np.ndarray:
    """LayerNorm in mpmath at the caller's precision (the oracle for small float64 cases).
    eps is float64(1e-5), the value the float64 reference really adds."""
    import mpmath

    eps = mpmath.mpf(float(np.float64(1e-5)))
    out = np.empty(x.shape, dtype=object)
    for i, row in enumerate(np.asarray(x, dtype=np.float64)):
        if not np.isfinite(row).all():
            out[i] = [mpmath.nan] * len(row)
            continue
        vals = [mpmath.mpf(float(v)) for v in row]
        m = mpmath.fsum(vals) / len(vals)
        var = mpmath.fsum([(v - m) ** 2 for v in vals]) / len(vals)
        s = mpmath.sqrt(var + eps)
        out[i] = [(v - m) / s for v in vals]
    return out


def error_scale(x: np.ndarray) -> np.ndarray:
    """(|x| + mean(|x|)) / sqrt(var + eps): the size of the terms behind each output.
    The mean is a sum that can cancel (N(0, 1) rows: terms ~300 in total, sum ~0.3), so any
    summation order, NumPy's included, gets it right only to a few ULPs of mean(|x|), not of
    the mean itself; and x - mean cancels when the mean is large and the spread small. No
    kernel can promise a few ULPs of such small results (see oracle.py), only of the terms."""
    v = np.asarray(x, dtype=np.float64)
    with np.errstate(invalid="ignore", over="ignore"):
        m = np.mean(v, axis=-1, keepdims=True)
        var = np.mean((v - m) ** 2, axis=-1, keepdims=True)
        return (np.abs(v) + np.mean(np.abs(v), axis=-1, keepdims=True)) / np.sqrt(var + 1e-5)


# Order matters: the random stream is drawn in this order, so a seed reproduces a run.
# The first case is also the benchmark input.
CASE_KINDS = (
    "normal",          # ~N(0, 1), like activations
    "large_offset",    # 1e4 + N(0, 1): one-pass variance (E[x^2] - E[x]^2) cancels here
    "tiny",            # ~1e-4 * N(0, 1): variance ~1e-8, far below eps, so eps decides
    "constant_rows",   # every element of a row equal: variance 0, output 0
    "wide_range",      # spread ~1e3 with a few outliers 1e2 x larger
    "mixed_sign",      # uniform in [-50, 50]
    "non_contiguous",  # a transposed view (Fortran strides)
    "with_nan",        # one NaN: its whole row becomes NaN
    "with_inf",        # one +inf and one -inf: their rows become NaN
)


def _make(kind: str, shape: tuple[int, int], dtype: np.dtype, rng: np.random.Generator) -> np.ndarray:
    rows, cols = shape
    if kind == "non_contiguous":
        return rng.standard_normal((cols, rows)).astype(dtype).T
    x = rng.standard_normal(shape)
    if kind == "large_offset":
        x = 1e4 + x
    elif kind == "tiny":
        x = 1e-4 * x
    elif kind == "constant_rows":
        x = np.repeat(rng.uniform(-10, 10, (rows, 1)), cols, axis=1)
    elif kind == "wide_range":
        x = 1e3 * x
        x[rng.random(shape) < 0.01] *= 100.0
    elif kind == "mixed_sign":
        x = rng.uniform(-50.0, 50.0, shape)
    elif kind == "with_nan":
        x[rng.integers(rows), rng.integers(cols)] = np.nan
    elif kind == "with_inf":
        x[rng.integers(rows), rng.integers(cols)] = np.inf
        x[rng.integers(rows), rng.integers(cols)] = -np.inf
    return np.ascontiguousarray(x, dtype=dtype)


def make_cases(dtype: np.dtype, shape: tuple, rng: np.random.Generator) -> list[Case]:
    """The hidden cases for one dtype and spec shape [rows, cols]."""
    if len(shape) != 2:
        raise ValueError(f"layernorm expects a 2D shape [rows, cols], got {list(shape)}")
    shape = (int(shape[0]), int(shape[1]))
    return [Case(kind, (_make(kind, shape, np.dtype(dtype), rng),)) for kind in CASE_KINDS]


def bytes_moved(x: np.ndarray) -> int:
    """Read x once, write the output once (a fused kernel keeps each row in cache)."""
    return 2 * x.nbytes


def flops(x: np.ndarray) -> int:
    """Per element: add to the mean, subtract, square, add to the variance, divide (5);
    the per-row sqrt is negligible."""
    return 5 * x.size


# --- Metamorphic relations ----------------------------------------------------------------

def _keep_layout(like: np.ndarray, v: np.ndarray) -> np.ndarray:
    return np.asfortranarray(v) if like.flags.f_contiguous and not like.flags.c_contiguous else np.ascontiguousarray(v)


def _shift(args: tuple, rng: np.random.Generator) -> list[tuple]:
    (x,) = args
    return [(_keep_layout(x, x + x.dtype.type(2.0)),)]


def _double(args: tuple, rng: np.random.Generator) -> list[tuple]:
    (x,) = args
    return [(_keep_layout(x, x * x.dtype.type(2.0)),)]


def _negate(args: tuple, rng: np.random.Generator) -> list[tuple]:
    (x,) = args
    return [(_keep_layout(x, -x),)]


RELATIONS = [
    Relation(
        name="shift_invariance",
        description="layernorm(x + c) == layernorm(x): adding a constant to a row changes nothing",
        inputs=_shift,
        check=lambda args, outs: (outs[1], outs[0]),
    ),
    Relation(
        name="scale_invariance",
        description="layernorm(2x) == layernorm(x), up to the effect of eps (the reference shows how much)",
        inputs=_double,
        check=lambda args, outs: (outs[1], outs[0]),
    ),
    Relation(
        name="sign_flip",
        description="layernorm(-x) == -layernorm(x) bit for bit: rounding is symmetric in sign",
        inputs=_negate,
        check=lambda args, outs: (outs[1], -outs[0]),
        exact=True,
    ),
]
