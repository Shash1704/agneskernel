# OPERATOR: pairdist
# BUG: the well-known shortcut |a|^2 + |b|^2 - 2 a.b (one matrix product, very fast). For points
#      close together and far from the origin it subtracts two huge, almost equal numbers, so
#      nothing correct is left. Looks fine on ordinary random points
# EXPECT: gate
import numpy as np


def kernel(A, B):
    a, b = A.astype(np.float64), B.astype(np.float64)
    sq = np.sum(a * a, axis=1)[:, None] + np.sum(b * b, axis=1)[None, :] - 2.0 * (a @ b.T)
    return np.sqrt(np.maximum(sq, 0.0)).astype(A.dtype)
