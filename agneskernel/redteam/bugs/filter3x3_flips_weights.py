# OPERATOR: filter3x3
# BUG: flips the weights left-right and up-down (true convolution instead of the filter every image
#      library means). A blur or sharpen is symmetric, so ordinary pictures look perfectly right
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
                    s += w[2 - a, 2 - b] * img[r, c]
            out[i, j] = s
    return out
