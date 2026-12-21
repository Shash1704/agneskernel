# OPERATOR: gelu
# BUG: the exact GELU, 0.5 x (1 + erf(x / sqrt(2))), instead of the tanh approximation the spec
#      asks for. Teaching point: both are "GELU", and they differ by at most 4.7e-4 (at x ~ 2.7,
#      1.8e-4 relative). That is ~2,000 float32 ULPs where NumPy is within 1, so the gate
#      rejects it on every seed: the spec must say which GELU, and ours does
# EXPECT: gate
import math

import numpy as np
from numba import njit, prange


@njit(parallel=True, cache=False)
def _gelu(x, out):
    for i in prange(x.shape[0]):
        for j in range(x.shape[1]):
            v = float(x[i, j])
            out[i, j] = 0.5 * v * (1.0 + math.erf(v / math.sqrt(2.0)))


def kernel(x):
    out = np.empty(x.shape, dtype=x.dtype)
    _gelu(x, out)
    return out
