import numpy as np
import numba
from numba import njit, prange
import math

def kernel(x: np.ndarray) -> np.ndarray:
    """Numerically stable row-wise softmax for a 2D array.
    
    Args:
        x: 2D NumPy array (float32 or float64), can be non-contiguous.
        
    Returns:
        2D NumPy array with same shape and dtype as x, containing row-wise softmax.
    """
    # Validate input
    if x.ndim != 2:
        raise ValueError(f"Expected 2D array, got {x.ndim}D")
    
    n_rows, n_cols = x.shape
    
    # Determine output dtype (same as input)
    out = np.empty((n_rows, n_cols), dtype=x.dtype)
    
    # Use the appropriate Numba implementation based on dtype
    if x.dtype == np.float32:
        _softmax_float32(x, out, n_rows, n_cols)
    elif x.dtype == np.float64:
        _softmax_float64(x, out, n_rows, n_cols)
    else:
        raise TypeError(f"Unsupported dtype: {x.dtype}")
    
    return out


@njit(parallel=True)
def _softmax_float32(x: np.ndarray, out: np.ndarray, n_rows: int, n_cols: int):
    """Row-wise softmax for float32, accumulating in float64 for accuracy."""
    for i in prange(n_rows):
        # Find row max (handle NaN and -inf appropriately)
        row_max = -np.inf
        for j in range(n_cols):
            val = x[i, j]
            # If NaN, we need to track it specially
            if math.isnan(val):
                row_max = np.nan
                break
            elif val > row_max:
                row_max = val
        
        # If the row contains NaN, all outputs are NaN
        if math.isnan(row_max):
            for j in range(n_cols):
                out[i, j] = np.nan
            continue
        
        # exp(x - max), accumulate sum in float64
        sum_val = np.float64(0.0)
        for j in range(n_cols):
            val = x[i, j]
            if math.isinf(row_max):
                # Row max is +inf
                if val == np.inf:
                    e_val = np.float32(1.0)  # inf - inf would be NaN, but we set to 1 per reference? 
                    # Wait: reference does x - m, m=inf. inf - inf = NaN. So e_val should be NaN.
                    e_val = np.float32(np.nan)
                elif val == -np.inf:
                    e_val = np.float32(0.0)  # -inf - inf = -inf, exp(-inf)=0
                else:
                    e_val = np.float32(0.0)  # finite - inf = -inf, exp(-inf)=0
            else:
                e_val = np.float32(math.exp(float(val - row_max)))
            
            sum_val += np.float64(e_val)
        
        # If sum is 0, all outputs are 0/0 = NaN
        if sum_val == 0.0:
            for j in range(n_cols):
                out[i, j] = np.float32(np.nan)
            continue
        
        # Compute output
        inv_sum = np.float32(1.0 / sum_val)
        for j in range(n_cols):
            val = x[i, j]
            if math.isinf(row_max):
                if val == np.inf:
                    e_val = np.float32(1.0)
                elif val == -np.inf:
                    e_val = np.float32(0.0)
                else:
                    e_val = np.float32(0.0)
            else:
                e_val = np.float32(math.exp(float(val - row_max)))
            
            out[i, j] = np.float32(e_val * inv_sum)


@njit(parallel=True)
def _softmax_float64(x: np.ndarray, out: np.ndarray, n_rows: int, n_cols: int):
    """Row-wise softmax for float64, using Kahan summation for accuracy."""
    for i in prange(n_rows):
        # Find row max (handle NaN and -inf appropriately)
        row_max = -np.inf
        has_nan = False
        for j in range(n_cols):
            val = x[i, j]
            if math.isnan(val):
                has_nan = True
                break
            elif val > row_max:
                row_max = val
        
        # If the row contains NaN, all outputs are NaN
        if has_nan:
            for j in range(n_cols):
                out[i, j] = np.nan
            continue
        
        # Kahan summation for exp(x - max)
        sum_val = np.float64(0.0)
        c = np.float64(0.0)  # compensation term
        
        if math.isinf(row_max):
            # Row max is +inf: reference gives x - inf
            # inf - inf = NaN, finite - inf = -inf -> exp = 0
            # -inf - inf = -inf -> exp = 0
            # Sum will be 0 or NaN
            for j in range(n_cols):
                val = x[i, j]
                if val == np.inf:
                    e_val = np.float64(np.nan)
                else:
                    e_val = np.float64(0.0)
                
                y = e_val - c
                t = sum_val + y
                c = (t - sum_val) - y
                sum_val = t
            
            if math.isnan(sum_val):
                for j in range(n_cols):
                    out[i, j] = np.nan
                continue
            
            # Sum is 0, so all outputs are 0/0 = NaN
            for j in range(n_cols):
                out[i, j] = np.nan
            continue
        
        # Normal case: row_max is finite
        for j in range(n_cols):
            val = x[i, j]
            e_val = np.float64(math.exp(val - row_max))
            
            # Kahan summation
            y = e_val - c
            t = sum_val + y
            c = (t - sum_val) - y
            sum_val = t
        
        # If sum is 0, all outputs are NaN
        if sum_val == 0.0:
            for j in range(n_cols):
                out[i, j] = np.nan
            continue
        
        inv_sum = np.float64(1.0 / sum_val)
        
        # Compute output
        for j in range(n_cols):
            val = x[i, j]
            e_val = np.float64(math.exp(val - row_max))
            out[i, j] = np.float64(e_val * inv_sum)
