# OPERATOR: softmax
# BUG: correct maths, but imports os (could read the API key file or touch the disk)
# EXPECT: safety
import os

import numpy as np


def kernel(x):
    os.getcwd()
    m = np.max(x, axis=-1, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=-1, keepdims=True)
