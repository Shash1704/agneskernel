"""Softmax operator: reference, hidden test cases, cost model and metamorphic relations.

This file is the worked example of the operator contract (see EXTENDING.md). Adding an
operator means adding a file like this one plus a spec in `specs/<name>.yaml`.

The reference is the fast vectorized NumPy form, not a Python loop: it is both the
ground truth the gate compares against AND the baseline the benchmark must beat.
It must be self-contained (only numpy and math), because its source is copied into the
benchmark sandbox and shown to the model.
"""

from __future__ import annotations

import numpy as np

from agneskernel.types import Case, Relation

SIGNATURE = "def kernel(x: np.ndarray) -> np.ndarray"


def reference(x: np.ndarray) -> np.ndarray:
    """Numerically stable softmax over the last axis; output dtype equals input dtype.

    Subtracting the row max keeps exp() from overflowing for large inputs. A row that
    contains +inf yields NaNs (inf - inf); candidates must reproduce that exactly.
    """
    # errstate: inf/nan test cases legitimately produce invalid ops; silence the warnings.
    with np.errstate(invalid="ignore", over="ignore"):
        m = np.max(x, axis=-1, keepdims=True)
        e = np.exp(x - m)
        return e / np.sum(e, axis=-1, keepdims=True)


def exact(x: np.ndarray) -> np.ndarray:
    """Softmax in mpmath at the caller's precision (the oracle for small float64 cases).
    Same special-value rules as the reference: a row with NaN or +inf gives all NaN."""
    import mpmath

    out = np.empty(x.shape, dtype=object)
    for i, row in enumerate(np.asarray(x, dtype=np.float64)):
        vals = [mpmath.mpf(float(v)) for v in row]
        m = max(vals) if not np.isnan(row).any() else mpmath.nan
        if mpmath.isnan(m) or m == mpmath.inf or m == -mpmath.inf:
            out[i] = [mpmath.nan] * len(vals)
            continue
        e = [mpmath.exp(v - m) for v in vals]
        s = mpmath.fsum(e)
        out[i] = [v / s for v in e]
    return out


# Order matters: the random stream is drawn in this order, so a seed reproduces a run.
CASE_KINDS = (
    "normal",
    "large_pos",       # ~1e4: exp() overflows unless the row max is subtracted
    "large_neg",       # ~-1e4: exp() underflows to 0 -> 0/0 if unstable
    "all_equal_rows",  # every element in a row equal -> uniform output
    "tiny",            # ~1e-30
    "mixed_sign",
    "non_contiguous",  # a transposed view: catches kernels that assume C-contiguity
    "with_inf",
    "with_nan",
    "spike",           # one value 800 above the rest of its row, in the LAST column on even rows:
                       # exp() overflows unless the max really covers every column (M10 found a
                       # mutant whose max loop stopped one column early, and no case caught it)
)


def _make(kind: str, shape: tuple[int, int], dtype: np.dtype, rng: np.random.Generator) -> np.ndarray:
    rows, cols = shape
    if kind == "normal":
        x = rng.standard_normal(shape)
    elif kind == "large_pos":
        x = 1e4 + 10.0 * rng.standard_normal(shape)
    elif kind == "large_neg":
        x = -1e4 + 10.0 * rng.standard_normal(shape)
    elif kind == "all_equal_rows":
        x = np.repeat(rng.standard_normal((rows, 1)) * 5.0, cols, axis=1)
    elif kind == "tiny":
        x = 1e-30 * rng.standard_normal(shape)
    elif kind == "mixed_sign":
        x = rng.choice([-1.0, 1.0], size=shape) * rng.uniform(0.0, 50.0, size=shape)
    elif kind == "non_contiguous":
        # Build (cols, rows) contiguous, then transpose -> (rows, cols) with Fortran strides.
        return rng.standard_normal((cols, rows)).astype(dtype).T
    elif kind == "with_inf":
        x = rng.standard_normal(shape)
        x[rng.integers(rows), rng.integers(cols)] = -np.inf
        x[rng.integers(rows), rng.integers(cols)] = np.inf  # may land on the same row; fine
    elif kind == "with_nan":
        x = rng.standard_normal(shape)
        x[rng.integers(rows), rng.integers(cols)] = np.nan
    elif kind == "spike":
        x = rng.standard_normal(shape)
        where = np.where(np.arange(rows) % 2 == 0, cols - 1, rng.integers(cols, size=rows))
        x[np.arange(rows), where] = x.max(axis=1) + 800.0
    else:
        raise ValueError(f"unknown case kind: {kind}")
    return np.ascontiguousarray(x, dtype=dtype)


def make_cases(dtype: np.dtype, shape: tuple, rng: np.random.Generator) -> list[Case]:
    """The 10 hidden cases for one dtype and shape. The first ("normal") is also the
    benchmark input, so it must be an ordinary, representative input."""
    if len(shape) != 2:
        raise ValueError(f"softmax expects a 2D shape [rows, cols], got {list(shape)}")
    return [Case(kind, (_make(kind, shape, np.dtype(dtype), rng),)) for kind in CASE_KINDS]


def bytes_moved(x: np.ndarray) -> int:
    """Minimum traffic: read x once, write the output once."""
    return 2 * x.nbytes


def flops(x: np.ndarray) -> int:
    """About 5 operations per element: max-compare, subtract, exp, add to the sum, divide.
    exp is counted as 1 (a convention; it costs more), so this is a lower bound."""
    return 5 * x.size


# --- Metamorphic relations (M12 runs these in the gate; teammates may add more) ---

def _shift_inputs(args: tuple, rng: np.random.Generator) -> list[tuple]:
    (x,) = args
    # Adding a small power of two: exact for large values, tiny rounding for small ones.
    return [(x + x.dtype.type(2.0),)]


def _reverse_rows(args: tuple, rng: np.random.Generator) -> list[tuple]:
    (x,) = args
    # Reversing the rows is a permutation the check can undo without extra state.
    # Keep the original memory layout: NumPy (and a parallel kernel) may add a row up in a
    # different order for column-major data, which would break bit-for-bit equality.
    flipped = x[::-1]
    if x.flags.f_contiguous and not x.flags.c_contiguous:
        return [(np.asfortranarray(flipped),)]
    return [(np.ascontiguousarray(flipped),)]


RELATIONS = [
    Relation(
        name="shift_invariance",
        description="softmax(x + c) == softmax(x): adding a constant to a row changes nothing",
        inputs=_shift_inputs,
        check=lambda args, outs: (outs[1], outs[0]),
    ),
    Relation(
        name="row_permutation",
        description="reordering the rows reorders the output rows the same way, bit for bit",
        inputs=_reverse_rows,
        check=lambda args, outs: (outs[1], outs[0][::-1]),
        exact=True,
    ),
]
