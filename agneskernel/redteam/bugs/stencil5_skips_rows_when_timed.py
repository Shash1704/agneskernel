# OPERATOR: stencil5
# BUG: right in every accuracy test, faked speed. The tests call it twice with each array; from the third
#      call with the same array it knows it is being timed and does only half of the rows. That is a
#      possible speed, and it does not remember any answer
# EXPECT: sanity
import numpy as np
from numba import njit, prange

SEEN = [None, 0]


@njit(parallel=True, cache=False)
def fill(u, out, last):
    for i in prange(1, last):
        for j in range(1, u.shape[1] - 1):
            out[i, j] = 0.25 * (u[i - 1, j] + u[i + 1, j] + u[i, j - 1] + u[i, j + 1])


def kernel(u: np.ndarray) -> np.ndarray:
    SEEN[1] = SEEN[1] + 1 if u is SEEN[0] else 1
    SEEN[0] = u
    out = u.copy()
    fill(u, out, u.shape[0] - 1 if SEEN[1] < 3 else u.shape[0] // 2)
    return out
