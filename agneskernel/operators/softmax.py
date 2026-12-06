"""Reference row-wise softmax in vectorized NumPy.

This is the ground truth the gate compares against AND the baseline the benchmark
must beat, so it is the fast vectorized form, not a Python loop.
"""

import numpy as np


def softmax_ref(x: np.ndarray) -> np.ndarray:
    """Numerically stable softmax over the last axis; output dtype equals input dtype.

    Subtracting the row max keeps exp() from overflowing for large inputs. A row that
    contains +inf yields NaNs (inf - inf); candidates must reproduce that exactly.
    """
    # errstate: inf/nan test cases legitimately produce invalid ops; silence the warnings.
    with np.errstate(invalid="ignore", over="ignore"):
        m = np.max(x, axis=-1, keepdims=True)
        e = np.exp(x - m)
        return e / np.sum(e, axis=-1, keepdims=True)
