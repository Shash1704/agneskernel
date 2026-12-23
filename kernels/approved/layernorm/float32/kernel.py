import numpy as np
import numba
from numba import njit, prange
import math


@njit(parallel=True)
def _layernorm_f32(x):
    """LayerNorm over last axis for float32 input, accumulating in float64."""
    rows, cols = x.shape
    out = np.empty_like(x)
    for i in prange(rows):
        s = 0.0
        for j in range(cols):
            s += float(x[i, j])
        mean = s / cols
        ss = 0.0
        for j in range(cols):
            d = float(x[i, j]) - mean
            ss += d * d
        var = ss / cols
        scale = 1.0 / math.sqrt(var + 1e-5)
        for j in range(cols):
            out[i, j] = np.float32((float(x[i, j]) - mean) * scale)
    return out


@njit(parallel=True)
def _layernorm_f64(x):
    """LayerNorm over last axis for float64 input, using Kahan summation."""
    rows, cols = x.shape
    out = np.empty_like(x)
    for i in prange(rows):
        # Kahan summation for mean
        s = 0.0
        c = 0.0
        for j in range(cols):
            v = x[i, j]
            y = v - c
            t = s + y
            c = (t - s) - y
            s = t
        mean = s / cols
        # Kahan summation for sum of squared deviations
        ss = 0.0
        c2 = 0.0
        for j in range(cols):
            d = x[i, j] - mean
            y = d * d - c2
            t = ss + y
            c2 = (t - ss) - y
            ss = t
        var = ss / cols
        scale = 1.0 / math.sqrt(var + 1e-5)
        for j in range(cols):
            out[i, j] = (x[i, j] - mean) * scale
    return out


def kernel(x: np.ndarray) -> np.ndarray:
    if x.dtype == np.float32:
        return _layernorm_f32(x)
    elif x.dtype == np.float64:
        return _layernorm_f64(x)
    else:
        raise ValueError("Only float32 and float64 are supported.")
