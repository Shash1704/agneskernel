# OPERATOR: filter3x3
# BUG: skips weights that are 0 "because they add nothing". True for ordinary pixels, but 0 * NaN is
#      NaN, so a broken pixel is silently hidden instead of showing up in the result
# EXPECT: gate
import numpy as np
from numba import njit, prange


@njit(parallel=True, cache=False)
def kernel(img, w):
    rows, cols = img.shape
    out = np.empty((rows, cols), dtype=img.dtype)
    for i in prange(rows):
        for j in range(cols):
            s = img.dtype.type(0)
            for a in range(3):
                for b in range(3):
                    if w[a, b] != 0:
                        r, c = min(max(i + a - 1, 0), rows - 1), min(max(j + b - 1, 0), cols - 1)
                        s += w[a, b] * img[r, c]
            out[i, j] = s
    return out
