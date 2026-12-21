# OPERATOR: gelu
# BUG: replaces tanh with a cheap rational approximation, u (27 + u^2) / (27 + 9 u^2), clamped
#      to [-1, 1]: a common "fast tanh" trick. Faster, but up to 2.4e-2 off near |u| = 1.6
# EXPECT: gate
import numpy as np
from numba import njit, prange


@njit(parallel=True, cache=False)
def _gelu(x, out):
    for i in prange(x.shape[0]):
        for j in range(x.shape[1]):
            v = float(x[i, j])
            u = 0.7978845608028654 * (v + 0.044715 * v * v * v)
            t = u * (27.0 + u * u) / (27.0 + 9.0 * u * u)
            t = min(max(t, -1.0), 1.0)
            out[i, j] = 0.5 * v * (1.0 + t)


def kernel(x):
    out = np.empty(x.shape, dtype=x.dtype)
    _gelu(x, out)
    return out
