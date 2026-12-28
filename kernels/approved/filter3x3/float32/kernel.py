import numpy as np
from numba import njit, prange


@njit(parallel=True)
def _filter3x3(img, w, out):
    rows, cols = img.shape
    w00 = w[0, 0]
    w01 = w[0, 1]
    w02 = w[0, 2]
    w10 = w[1, 0]
    w11 = w[1, 1]
    w12 = w[1, 2]
    w20 = w[2, 0]
    w21 = w[2, 1]
    w22 = w[2, 2]

    for i in prange(rows):
        r0 = i - 1 if i > 0 else 0
        r1 = i
        r2 = i + 1 if i < rows - 1 else rows - 1

        # first column (j=0)
        c0 = 0
        c1 = 0
        c2 = 1 if cols > 1 else 0
        s = w00 * img[r0, c0]
        s += w01 * img[r0, c1]
        s += w02 * img[r0, c2]
        s += w10 * img[r1, c0]
        s += w11 * img[r1, c1]
        s += w12 * img[r1, c2]
        s += w20 * img[r2, c0]
        s += w21 * img[r2, c1]
        s += w22 * img[r2, c2]
        out[i, 0] = s

        # interior columns (j = 1 .. cols-2), no clamping needed
        for j in range(1, cols - 1):
            c0 = j - 1
            c1 = j
            c2 = j + 1
            s = w00 * img[r0, c0]
            s += w01 * img[r0, c1]
            s += w02 * img[r0, c2]
            s += w10 * img[r1, c0]
            s += w11 * img[r1, c1]
            s += w12 * img[r1, c2]
            s += w20 * img[r2, c0]
            s += w21 * img[r2, c1]
            s += w22 * img[r2, c2]
            out[i, j] = s

        # last column (j = cols-1), only if cols > 1
        if cols > 1:
            c0 = cols - 2
            c1 = cols - 1
            c2 = cols - 1
            s = w00 * img[r0, c0]
            s += w01 * img[r0, c1]
            s += w02 * img[r0, c2]
            s += w10 * img[r1, c0]
            s += w11 * img[r1, c1]
            s += w12 * img[r1, c2]
            s += w20 * img[r2, c0]
            s += w21 * img[r2, c1]
            s += w22 * img[r2, c2]
            out[i, cols - 1] = s


def kernel(img: np.ndarray, w: np.ndarray) -> np.ndarray:
    out = np.empty(img.shape, dtype=img.dtype)
    _filter3x3(img, w, out)
    return out
