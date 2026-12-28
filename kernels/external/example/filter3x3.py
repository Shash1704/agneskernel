# OPERATOR: filter3x3
# SOURCE: example
# AUTHOR: Team The Companions (worked example of the format)
# MODEL: hand-written
# NOTE: one pass over the image instead of NumPy's nine; one thread per block of rows. Only the first and
#       last column clamp their neighbours, so the inner loop has no branches and runs in vectors.
import numpy as np
from numba import njit, prange


@njit(parallel=True, cache=False)
def _filter(img, w, out):
    rows, cols = img.shape
    a, b, c = w[0, 0], w[0, 1], w[0, 2]
    d, e, f = w[1, 0], w[1, 1], w[1, 2]
    g, h, k = w[2, 0], w[2, 1], w[2, 2]
    for i in prange(rows):
        up, mid, down = img[max(i - 1, 0)], img[i], img[min(i + 1, rows - 1)]
        line = out[i]
        for j in range(1, cols - 1):
            line[j] = (a * up[j - 1] + b * up[j] + c * up[j + 1]
                       + d * mid[j - 1] + e * mid[j] + f * mid[j + 1]
                       + g * down[j - 1] + h * down[j] + k * down[j + 1])
        for j in (0, cols - 1):
            lo, hi = max(j - 1, 0), min(j + 1, cols - 1)
            line[j] = (a * up[lo] + b * up[j] + c * up[hi]
                       + d * mid[lo] + e * mid[j] + f * mid[hi]
                       + g * down[lo] + h * down[j] + k * down[hi])


def kernel(img: np.ndarray, w: np.ndarray) -> np.ndarray:
    out = np.empty(img.shape, dtype=img.dtype)
    _filter(np.ascontiguousarray(img), np.ascontiguousarray(w), out)
    return out
