# OPERATOR: filter3x3
# BUG: clips the result to 0..255 like a photo editor would. Every ordinary picture still looks right,
#      but edge detection loses all its negative values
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
                    r, c = min(max(i + a - 1, 0), rows - 1), min(max(j + b - 1, 0), cols - 1)
                    s += w[a, b] * img[r, c]
            out[i, j] = min(max(s, img.dtype.type(0)), img.dtype.type(255))
    return out
