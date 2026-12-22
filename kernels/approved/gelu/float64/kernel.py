import numpy as np
import numba
from numba import njit, prange
import math


@njit(parallel=True, fastmath=False)
def _gelu_f32(x):
    out = np.empty_like(x)
    n, m = x.shape
    for i in prange(n):
        for j in range(m):
            v = x[i, j]
            v3 = v * v * v
            arg = 0.7978845608028654 * (v + 0.044715 * v3)
            t = np.tanh(arg)
            out[i, j] = 0.5 * v * (1.0 + t)
    return out


@njit(parallel=True, fastmath=False)
def _gelu_f64(x):
    out = np.empty_like(x)
    n, m = x.shape
    for i in prange(n):
        for j in range(m):
            v = x[i, j]
            v3 = v * v * v
            arg = 0.7978845608028654 * (v + 0.044715 * v3)
            t = np.tanh(arg)
            out[i, j] = 0.5 * v * (1.0 + t)
    return out


def kernel(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x)
    if x.dtype == np.float32:
        out = _gelu_f32(x)
    elif x.dtype == np.float64:
        out = _gelu_f64(x)
    else:
        raise TypeError("Only float32 and float64 are supported.")
    return out
