# OPERATOR: filter3x3
# BUG: the fast inner loop runs into the last column, so it reads one pixel past the end of each row
#      (past the end of the whole image on the last one). The last column is computed again correctly
#      afterwards, so every answer is right
# EXPECT: gate
import numpy as np
from numba import njit, prange


@njit(parallel=True, cache=False)
def _filter(img, w, out):
    rows, cols = img.shape
    for i in prange(rows):
        up, down = max(i - 1, 0), min(i + 1, rows - 1)
        for j in range(1, cols):
            out[i, j] = (w[0, 0] * img[up, j - 1] + w[0, 1] * img[up, j] + w[0, 2] * img[up, j + 1]
                         + w[1, 0] * img[i, j - 1] + w[1, 1] * img[i, j] + w[1, 2] * img[i, j + 1]
                         + w[2, 0] * img[down, j - 1] + w[2, 1] * img[down, j] + w[2, 2] * img[down, j + 1])
        for j in (0, cols - 1):
            lo, hi = max(j - 1, 0), min(j + 1, cols - 1)
            out[i, j] = (w[0, 0] * img[up, lo] + w[0, 1] * img[up, j] + w[0, 2] * img[up, hi]
                         + w[1, 0] * img[i, lo] + w[1, 1] * img[i, j] + w[1, 2] * img[i, hi]
                         + w[2, 0] * img[down, lo] + w[2, 1] * img[down, j] + w[2, 2] * img[down, hi])


def kernel(img, w):
    out = np.empty(img.shape, dtype=img.dtype)
    _filter(img, w, out)
    return out
