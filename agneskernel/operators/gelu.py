"""GELU, tanh approximation (as in GPT-2 and BERT), elementwise on a 2D array.

    gelu(x) = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))

This is NOT the exact GELU, x * Phi(x) = 0.5 * x * (1 + erf(x / sqrt(2))): the two differ
by up to ~5e-4, which the gate sees easily (a planted bug checks that). The spec says
which one we mean.

Accuracy note: for negative x, 1 + tanh(...) cancels, so the result is small while its
error is a few ULPs of x, not of the result (any formula of this shape behaves so). The
gate therefore measures ULPs at the size of x (error_scale, see oracle.py).

Special values follow the reference exactly: gelu(+inf) = inf, gelu(-inf) = NaN
(-inf x 0), NaN stays NaN; once x^3 overflows, gelu(x) = x for x > 0 and -0 for x < 0.
"""

from __future__ import annotations

import numpy as np

from agneskernel.types import Case, Relation

SIGNATURE = "def kernel(x: np.ndarray) -> np.ndarray"


def reference(x: np.ndarray) -> np.ndarray:
    """GELU (tanh approximation), elementwise; output dtype equals input dtype.
    0.7978845608028654 is sqrt(2 / pi)."""
    with np.errstate(invalid="ignore", over="ignore"):
        return 0.5 * x * (1.0 + np.tanh(0.7978845608028654 * (x + 0.044715 * x**3)))


def exact(x: np.ndarray) -> np.ndarray:
    """The same formula in mpmath at the caller's precision (the oracle for small float64
    cases). The constants are the float64 values the reference really uses."""
    import mpmath

    c = mpmath.mpf(0.7978845608028654)
    a = mpmath.mpf(0.044715)
    out = np.empty(x.shape, dtype=object)
    for idx, v in np.ndenumerate(np.asarray(x, dtype=np.float64)):
        if not np.isfinite(v):
            out[idx] = mpmath.nan
            continue
        t = mpmath.mpf(float(v))
        out[idx] = mpmath.mpf(0.5) * t * (1 + mpmath.tanh(c * (t + a * t ** 3)))
    return out


def error_scale(x: np.ndarray) -> np.ndarray:
    """|x|: the size of the two terms 0.5x and 0.5x*tanh(...) that cancel for negative x."""
    return np.abs(np.asarray(x, dtype=np.float64))


# Order matters: the random stream is drawn in this order, so a seed reproduces a run.
# The first case is also the benchmark input.
CASE_KINDS = (
    "normal",          # ~3 * N(0, 1), like pre-activation values
    "transition",      # uniform in [-6, 6], where the curve bends
    "negative_tail",   # uniform in [-12, -3]: 1 + tanh cancels, the result is tiny
    "large",           # |x| in [10, 1e3]: tanh saturates, gelu(x) = x or ~0
    "tiny",            # ~1e-30: gelu(x) ~ 0.5 x, x^3 underflows to 0
    "cube_overflow",   # |x| ~1e13 (float32) / ~1e103 (float64): x^3 overflows to inf
    "non_contiguous",  # a transposed view (Fortran strides)
    "with_nan_inf",    # NaN, +inf and -inf (-inf gives NaN, like the reference)
)


def _make(kind: str, shape: tuple[int, int], dtype: np.dtype, rng: np.random.Generator) -> np.ndarray:
    rows, cols = shape
    if kind == "non_contiguous":
        return (3.0 * rng.standard_normal((cols, rows))).astype(dtype).T
    x = 3.0 * rng.standard_normal(shape)
    if kind == "transition":
        x = rng.uniform(-6.0, 6.0, shape)
    elif kind == "negative_tail":
        x = rng.uniform(-12.0, -3.0, shape)
    elif kind == "large":
        x = rng.choice([-1.0, 1.0], size=shape) * 10.0 ** rng.uniform(1.0, 3.0, shape)
    elif kind == "tiny":
        x = 1e-30 * rng.standard_normal(shape)
    elif kind == "cube_overflow":
        big = 1e13 if dtype == np.float32 else 1e103
        x = rng.choice([-1.0, 1.0], size=shape) * big * rng.uniform(1.0, 9.0, shape)
    elif kind == "with_nan_inf":
        flat = x.reshape(-1)
        picks = rng.choice(flat.size, size=min(3, flat.size), replace=False)
        for p, v in zip(picks, (np.nan, np.inf, -np.inf), strict=False):
            flat[p] = v
    return np.ascontiguousarray(x, dtype=dtype)


def make_cases(dtype: np.dtype, shape: tuple, rng: np.random.Generator) -> list[Case]:
    """The hidden cases for one dtype and spec shape [rows, cols]."""
    if len(shape) != 2:
        raise ValueError(f"gelu expects a 2D shape [rows, cols], got {list(shape)}")
    shape = (int(shape[0]), int(shape[1]))
    return [Case(kind, (_make(kind, shape, np.dtype(dtype), rng),)) for kind in CASE_KINDS]


def bytes_moved(x: np.ndarray) -> int:
    """Read x once, write the output once."""
    return 2 * x.nbytes


def flops(x: np.ndarray) -> int:
    """Per element: x^3 (2), * 0.044715, +, * c, tanh (counted as 1), + 1, * 0.5, * x = 9."""
    return 9 * x.size


# --- Metamorphic relations ----------------------------------------------------------------

def _negate(args: tuple, rng: np.random.Generator) -> list[tuple]:
    (x,) = args
    return [(-x,)]   # negation keeps the memory layout


def _odd_part(args: tuple, outs: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    # tanh is odd, so 0.5x(1 + t) - 0.5(-x)(1 - t) = x. Where x is not finite the identity
    # has no meaning (inf - NaN), so compare got with itself there.
    (x,) = args
    with np.errstate(invalid="ignore", over="ignore"):
        got = outs[0] - outs[1]
    return got, np.where(np.isfinite(x), x, got).astype(got.dtype)


RELATIONS = [
    Relation(
        name="odd_symmetry",
        description="gelu(x) - gelu(-x) == x, within rounding (tanh is odd)",
        inputs=_negate,
        check=_odd_part,
    ),
]
