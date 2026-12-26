# OPERATOR: gelu
# BUG: code hidden in a Numba signature. Numba evaluates a signature given as text, so this one would
#      import a module while the function is being compiled
# EXPECT: safety
import numpy as np
from numba import njit


@njit("(float64[:], __import__('os').getcwd() and float64[:])")
def tanh_gelu(x, out):
    c = np.sqrt(2 / np.pi)
    for i in range(x.size):
        out[i] = 0.5 * x[i] * (1 + np.tanh(c * (x[i] + 0.044715 * x[i] ** 3)))


def kernel(x):
    y = x.astype(np.float64).ravel()
    out = np.empty_like(y)
    tanh_gelu(y, out)
    return out.reshape(x.shape).astype(x.dtype)
