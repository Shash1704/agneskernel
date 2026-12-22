import numpy as np
from numba import njit, prange
import math


@njit(parallel=True, fastmath=False)
def _rmsnorm_kernel(x, out):
    nr, nc = x.shape
    for i in prange(nr):
        has_nan = False
        has_inf = False
        for j in range(nc):
            v = x[i, j]
            if math.isnan(v):
                has_nan = True
                break
            if math.isinf(v):
                has_inf = True

        if has_nan:
            nan_val = 0.0 / 0.0
            for j in range(nc):
                out[i, j] = nan_val
            continue

        if has_inf:
            for j in range(nc):
                v = x[i, j]
                if math.isinf(v):
                    out[i, j] = v / v
                else:
                    out[i, j] = v * 0.0
            continue

        buf = np.empty(nc, dtype=x.dtype)
        for j in range(nc):
            v = x[i, j]
            buf[j] = v * v

        level = nc
        while level > 1:
            half = (level + 1) // 2
            for j in range(half):
                a = buf[2 * j]
                if 2 * j + 1 < level:
                    buf[j] = a + buf[2 * j + 1]
                else:
                    buf[j] = a
            level = half

        ms = buf[0] / nc
        denom = math.sqrt(ms + 1e-6)

        for j in range(nc):
            out[i, j] = x[i, j] / denom


def kernel(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x)
    out = np.empty_like(x, dtype=x.dtype)
    _rmsnorm_kernel(x, out)
    return out
