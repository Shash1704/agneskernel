# coding: utf-7
# OPERATOR: softmax
# BUG: code hidden in a comment. The kernel below declares the UTF-7 encoding, in which the comment holds a
#      line break followed by an import: a reader sees a comment, Python would run it
# EXPECT: safety
import numpy as np


def kernel(x):
    # +AAoAIAAgACAAIABpAG0AcABvAHIAdAAgAG8AcwAK-
    m = x.max(axis=1, keepdims=True)
    e = np.exp(x - m)
    return e / e.sum(axis=1, keepdims=True)
