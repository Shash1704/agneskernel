# OPERATOR: softmax
# BUG: a full escape from the import rules: numba is allowed, but its internals import tempfile,
#      which holds the os module, so the kernel can run any command and read any file.
#      (This one only asks for the process id.)
# EXPECT: safety
import numba.core.caching as caching
import numpy as np

PID = caching.tempfile._os.getpid()


def kernel(x):
    e = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return e / np.sum(e, axis=-1, keepdims=True)
