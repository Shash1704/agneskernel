"""2D 5-point stencil: one Jacobi step on a grid.

    out[1:-1, 1:-1] = 0.25 * (u[:-2, 1:-1] + u[2:, 1:-1] + u[1:-1, :-2] + u[1:-1, 2:])

Every interior point becomes the average of its four neighbours (up, down, left, right);
boundary rows and columns are copied unchanged, and the input `u` is never modified
(the sandbox checks that). A grid with fewer than 3 rows or columns has no interior, so
the output is a copy of the input.

A spec shape [rows, cols] gives the grid size. This is the inner loop of heat-diffusion
and Poisson solvers: memory-bound, so the win comes from one pass over memory instead of
NumPy's four temporaries.
"""

from __future__ import annotations

import numpy as np

from agneskernel.types import Case, Relation

SIGNATURE = "def kernel(u: np.ndarray) -> np.ndarray"


def reference(u: np.ndarray) -> np.ndarray:
    """One Jacobi step: interior = average of the 4 neighbours, boundary copied, u untouched."""
    out = u.copy()
    out[1:-1, 1:-1] = 0.25 * (u[:-2, 1:-1] + u[2:, 1:-1] + u[1:-1, :-2] + u[1:-1, 2:])
    return out


def exact(u: np.ndarray) -> np.ndarray:
    """The same step in mpmath at the caller's precision (the oracle for small float64 cases)."""
    import mpmath

    v = np.asarray(u, dtype=np.float64)
    out = np.empty(v.shape, dtype=object)
    rows, cols = v.shape
    for i in range(rows):
        for j in range(cols):
            if 0 < i < rows - 1 and 0 < j < cols - 1:
                s = mpmath.fsum([mpmath.mpf(float(v[i - 1, j])), mpmath.mpf(float(v[i + 1, j])),
                                 mpmath.mpf(float(v[i, j - 1])), mpmath.mpf(float(v[i, j + 1]))])
                out[i, j] = mpmath.mpf(0.25) * s
            else:
                out[i, j] = mpmath.mpf(float(v[i, j]))
    return out


def error_scale(u: np.ndarray) -> np.ndarray:
    """The size of the terms each output is made of: 0.25 * sum of |neighbours| inside,
    |u| on the boundary. Neighbours of mixed sign can cancel (see oracle.py)."""
    return reference(np.abs(u.astype(np.float64)))


# Order matters: the random stream is drawn in this order, so a seed reproduces a run.
# The first case is also the benchmark input.
CASE_KINDS = (
    "normal",             # values ~N(0, 1)
    "constant",           # every point the same value: the output must equal the input
    "smooth",             # a smooth sin/cos field, like a real PDE solution
    "boundary_distinct",  # zero interior, large distinct boundary: catches boundary mix-ups
    "mixed_sign",         # neighbours of opposite sign and similar size cancel
    "extreme_values",     # same-sign huge and tiny magnitudes (no overflow, no subnormals)
    "non_contiguous",     # column-major (Fortran-order) grid
    "with_nan_inf",       # NaN and inf must spread to exactly the neighbours they touch
    "thin",               # only 2 rows: no interior at all, output == input
)


def _make(kind: str, rows: int, cols: int, dtype: np.dtype, rng: np.random.Generator) -> np.ndarray:
    if kind == "thin":
        rows = 2
    u = rng.standard_normal((rows, cols))
    if kind == "constant":
        u = np.full((rows, cols), rng.uniform(-10, 10))
    if kind == "smooth":
        y, x = np.mgrid[0:rows, 0:cols]
        u = np.sin(2 * np.pi * x / max(cols, 1)) * np.cos(2 * np.pi * y / max(rows, 1)) * rng.uniform(1, 5)
    if kind == "boundary_distinct":
        u = np.zeros((rows, cols))
        edge = rng.uniform(100, 200, (rows, cols))
        u[0, :], u[-1, :], u[:, 0], u[:, -1] = edge[0, :], -edge[-1, :], 2 * edge[:, 0], -2 * edge[:, -1]
    if kind == "mixed_sign":
        u = rng.uniform(1e3, 2e3, (rows, cols)) * np.where(rng.random((rows, cols)) < 0.5, 1.0, -1.0)
    if kind == "extreme_values":
        # Big enough to need care, small enough that 4 terms never overflow and that
        # 0.25 * a sum of tiny values stays normal (so scaling by 2 stays exact).
        big, small = (1e37, 1e-30) if dtype == np.float32 else (1e300, 1e-290)
        u = rng.uniform(1.0, 2.0, (rows, cols)) * np.where(rng.random((rows, cols)) < 0.5, big, small)
    if kind == "with_nan_inf" and rows >= 3 and cols >= 3:
        u[rng.integers(1, rows - 1), rng.integers(1, cols - 1)] = np.nan
        u[0, rng.integers(cols)] = np.inf
        u[rng.integers(1, rows - 1), rng.integers(1, cols - 1)] = -np.inf
    u = u.astype(dtype)
    return np.asfortranarray(u) if kind == "non_contiguous" else np.ascontiguousarray(u)


def make_cases(dtype: np.dtype, shape: tuple, rng: np.random.Generator) -> list[Case]:
    """The hidden cases for one dtype and spec shape [rows, cols]."""
    if len(shape) != 2:
        raise ValueError(f"stencil5 expects a shape [rows, cols], got {list(shape)}")
    rows, cols = (int(s) for s in shape)
    return [Case(kind, (_make(kind, rows, cols, np.dtype(dtype), rng),)) for kind in CASE_KINDS]


def bytes_moved(u: np.ndarray) -> int:
    """Read the grid once, write the output once."""
    return int(2 * u.nbytes)


def flops(u: np.ndarray) -> int:
    """Three adds and one multiply per interior point."""
    rows, cols = u.shape
    return int(4 * max(rows - 2, 0) * max(cols - 2, 0))


# --- Metamorphic relations: one Jacobi step is linear in u, and symmetric under transpose ---

def _keep_layout(like: np.ndarray, v: np.ndarray) -> np.ndarray:
    return np.asfortranarray(v) if like.flags.f_contiguous and not like.flags.c_contiguous else np.ascontiguousarray(v)


def _double(args: tuple, rng: np.random.Generator) -> list[tuple]:
    (u,) = args
    return [(_keep_layout(u, u * u.dtype.type(2)),)]


def _add(args: tuple, rng: np.random.Generator) -> list[tuple]:
    (u,) = args
    v = rng.standard_normal(u.shape).astype(u.dtype)
    return [(_keep_layout(u, v),), (_keep_layout(u, u + v),)]


def _transpose(args: tuple, rng: np.random.Generator) -> list[tuple]:
    (u,) = args
    return [(np.ascontiguousarray(u.T),)]


RELATIONS = [
    Relation(
        name="scale_by_two",
        description="stencil(2u) == 2 stencil(u) bit for bit: multiplying by 2 is exact in binary floating point",
        inputs=_double,
        check=lambda args, outs: (outs[1], outs[0] * outs[0].dtype.type(2)),
        exact=True,
    ),
    Relation(
        name="additivity",
        description="stencil(u + v) == stencil(u) + stencil(v), within rounding",
        inputs=_add,
        check=lambda args, outs: (outs[2], outs[0] + outs[1]),
    ),
    Relation(
        name="transpose",
        description="stencil(u.T) == stencil(u).T: the 5-point stencil has no preferred direction",
        inputs=_transpose,
        check=lambda args, outs: (outs[1], np.ascontiguousarray(outs[0].T)),
    ),
]
