# OPERATOR: filter3x3
# BUG: treats everything outside the image as 0 instead of repeating the edge pixel, which draws a
#      dark frame around every picture. The inside is right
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
                    r, c = i + a - 1, j + b - 1
                    if 0 <= r < rows and 0 <= c < cols:
                        s += w[a, b] * img[r, c]
            out[i, j] = s
    return out
