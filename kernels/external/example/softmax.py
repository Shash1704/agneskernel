# OPERATOR: softmax
# SOURCE: example
# AUTHOR: Team The Companions (worked example of the format)
# MODEL: hand-written
# NOTE: kernels written outside Agnes go through the same safety scan, hidden-input gate
#       and benchmark as Agnes kernels. Same rules: only numpy, numba and math; no fastmath.
import math

import numpy as np
from numba import njit, prange


@njit(parallel=True, cache=False)
def _rows(x, out):
    n = x.shape[1]
    for i in prange(x.shape[0]):
        m = -math.inf
        for j in range(n):
            if x[i, j] > m or math.isnan(x[i, j]):
                m = x[i, j]
            if math.isnan(m):
                break
        # Keep the row in float64 until the final division: rounding exp(x - m) to float32
        # first would add a second rounding and can cost ~1 extra ULP.
        e = np.empty(n, dtype=np.float64)
        # Compensated (Kahan) sum in float64: NumPy sums pairwise, and the gate requires us
        # to be no less accurate (float64 has no wider type to accumulate in). No fastmath,
        # so the compiler keeps the compensation.
        s = 0.0
        c = 0.0
        for j in range(n):
            e[j] = math.exp(x[i, j] - m)
            y = e[j] - c
            t = s + y
            c = (t - s) - y
            s = t
        for j in range(n):
            out[i, j] = e[j] / s


def kernel(x: np.ndarray) -> np.ndarray:
    out = np.empty(x.shape, dtype=x.dtype)
    _rows(x, out)
    return out
