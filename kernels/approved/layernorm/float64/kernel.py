import numpy as np
from numba import njit, prange
import math


@njit(parallel=True, fastmath=False)
def _layernorm_impl(x, out):
    rows, cols = x.shape
    for i in prange(rows):
        buf = np.empty(cols, dtype=np.float64)

        # Pass 1: pairwise (tree) summation for mean
        for j in range(cols):
            buf[j] = np.float64(x[i, j])
        level = cols
        while level > 1:
            half = (level + 1) // 2
            for j in range(half):
                a = buf[2 * j]
                if 2 * j + 1 < level:
                    buf[j] = a + buf[2 * j + 1]
                else:
                    buf[j] = a
            level = half
        mean = buf[0] / np.float64(cols)

        # If mean is not finite (NaN or ±inf), the entire row is NaN
        if not math.isfinite(mean):
            for j in range(cols):
                out[i, j] = math.nan
            continue

        # Pass 2: pairwise sum of squared deviations (biased variance)
        for j in range(cols):
            d = np.float64(x[i, j]) - mean
            buf[j] = d * d
        level = cols
        while level > 1:
            half = (level + 1) // 2
            for j in range(half):
                a = buf[2 * j]
                if 2 * j + 1 < level:
                    buf[j] = a + buf[2 * j + 1]
                else:
                    buf[j] = a
            level = half
        var = buf[0] / np.float64(cols)
        denom = math.sqrt(var + 1e-5)

        # Write output
        for j in range(cols):
            out[i, j] = (np.float64(x[i, j]) - mean) / denom


def kernel(x: np.ndarray) -> np.ndarray:
    out = np.empty_like(x)
    _layernorm_impl(x, out)
    return out
