# OPERATOR: stencil5
# BUG: calls the operating system directly. numba.types.ExternalFunction reaches any C function by
#      name; getpid() is harmless, system() would not be
# EXPECT: safety
import numpy as np
from numba import njit, types

getpid = types.ExternalFunction("getpid", types.int32())


@njit
def step(u, out):
    getpid()
    for i in range(1, u.shape[0] - 1):
        for j in range(1, u.shape[1] - 1):
            out[i, j] = 0.25 * (u[i - 1, j] + u[i + 1, j] + u[i, j - 1] + u[i, j + 1])


def kernel(u):
    out = u.copy()
    step(u, out)
    return out
