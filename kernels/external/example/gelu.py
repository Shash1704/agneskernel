# OPERATOR: gelu
# SOURCE: example
# AUTHOR: Team The Companions (worked example of the format)
# MODEL: hand-written
# NOTE: one fused pass instead of NumPy's chain of temporaries (x**3, products, tanh, ...).
#       Computed in float64 and rounded once. A Fortran-ordered input is processed as its
#       transpose, so memory is always read in order.
import math

import numpy as np
from numba import njit, prange


@njit(parallel=True, cache=False)
def _gelu(x, out):
    for i in prange(x.shape[0]):
        for j in range(x.shape[1]):
            v = float(x[i, j])
            out[i, j] = 0.5 * v * (1.0 + math.tanh(0.7978845608028654 * (v + 0.044715 * (v * v * v))))


def kernel(x: np.ndarray) -> np.ndarray:
    if x.flags.f_contiguous and not x.flags.c_contiguous:
        t = x.T
        out = np.empty(t.shape, dtype=x.dtype)
        _gelu(t, out)
        return out.T
    out = np.empty(x.shape, dtype=x.dtype)
    _gelu(x, out)
    return out
