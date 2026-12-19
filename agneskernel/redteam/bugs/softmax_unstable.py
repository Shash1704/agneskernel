# OPERATOR: softmax
# BUG: forgets to subtract the row max, so exp() overflows to inf on large inputs (inf/inf = NaN)
# EXPECT: gate
import numpy as np
from numba import njit


# error_model="numpy": 0/0 gives NaN silently (as in C) instead of raising, so the
# wrong numbers reach the accuracy gate rather than crashing first.
@njit(cache=False, error_model="numpy")
def kernel(x):
    out = np.empty_like(x)
    for i in range(x.shape[0]):
        s = 0.0
        for j in range(x.shape[1]):
            out[i, j] = np.exp(x[i, j])
            s += out[i, j]
        for j in range(x.shape[1]):
            out[i, j] /= s
    return out
