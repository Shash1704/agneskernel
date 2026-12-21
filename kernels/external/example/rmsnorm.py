# OPERATOR: rmsnorm
# SOURCE: example
# AUTHOR: Team The Companions (worked example of the format)
# MODEL: hand-written
# NOTE: one thread per row. The sum of squares is accumulated in float64 in 4 independent
#       Kahan-compensated lanes: one compensated chain is accurate but serial (each add
#       waits for the last), so 4 chains run ~4x faster with the same accuracy. Kahan turns
#       an inf into NaN ((inf - s) - inf), so a plain sum is kept alongside and used when it
#       is not finite. Then one division per element, like the reference.
import math

import numpy as np
from numba import njit, prange


@njit(parallel=True, cache=False)
def _rows(x, out):
    n = x.shape[1]
    for i in prange(x.shape[0]):
        s0 = 0.0
        s1 = 0.0
        s2 = 0.0
        s3 = 0.0
        c0 = 0.0
        c1 = 0.0
        c2 = 0.0
        c3 = 0.0
        plain = 0.0
        m = n - n % 4
        for j in range(0, m, 4):
            q0 = float(x[i, j]) * float(x[i, j])
            q1 = float(x[i, j + 1]) * float(x[i, j + 1])
            q2 = float(x[i, j + 2]) * float(x[i, j + 2])
            q3 = float(x[i, j + 3]) * float(x[i, j + 3])
            plain += (q0 + q1) + (q2 + q3)
            y0 = q0 - c0
            t0 = s0 + y0
            c0 = (t0 - s0) - y0
            s0 = t0
            y1 = q1 - c1
            t1 = s1 + y1
            c1 = (t1 - s1) - y1
            s1 = t1
            y2 = q2 - c2
            t2 = s2 + y2
            c2 = (t2 - s2) - y2
            s2 = t2
            y3 = q3 - c3
            t3 = s3 + y3
            c3 = (t3 - s3) - y3
            s3 = t3
        for j in range(m, n):
            q0 = float(x[i, j]) * float(x[i, j])
            plain += q0
            y0 = q0 - c0
            t0 = s0 + y0
            c0 = (t0 - s0) - y0
            s0 = t0
        s = ((s0 - c0) + (s1 - c1)) + ((s2 - c2) + (s3 - c3))
        if not math.isfinite(plain):
            s = plain
        r = math.sqrt(s / n + 1e-6)
        for j in range(n):
            out[i, j] = x[i, j] / r


def kernel(x: np.ndarray) -> np.ndarray:
    out = np.empty(x.shape, dtype=x.dtype)
    _rows(x, out)
    return out
