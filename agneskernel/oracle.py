"""Higher-precision "oracle" answers and ULP error: how accurate is a kernel, really?

Comparing a kernel with the NumPy reference using a tolerance (np.allclose) only says the
two are close. To ask "is the kernel as accurate as NumPy?" we need a third answer that
is much MORE accurate than both, then measure each one's distance from it:

    oracle      float32 kernels: the reference run in float64 on float64 copies of the inputs.
                float64 kernels: the reference run in np.longdouble when this machine has a
                    wider long double (x86 Linux: 64-bit mantissa); otherwise the operator's
                    optional `exact(*args)` in mpmath at 40 digits, on small outputs only
                    (<= 10,000 elements). Otherwise there is NO oracle, and the case falls
                    back to the tolerance check, which is reported, never hidden.
                    (Apple Silicon and Windows have no wider long double.)

    ULP error   |out - oracle| / spacing(oracle in the target dtype): "how many steps of the
                number line apart". The spacing is floored at the spacing of the smallest
                normal number, so zeros and subnormals don't blow the ratio up.

Sums that cancel. When large terms cancel to a small answer (SpMM, matmul), the spacing
of the tiny result is tiny, and two equally good summation orders differ by thousands of
"ULPs". No order can promise better than a few ULPs *of the terms' size*. So an operator
may export `error_scale(*args)`: the magnitude of the terms each output element is built
from (for SpMM, |A| @ |B|). The spacing is then taken at max(|oracle|, scale). Without
error_scale, it is the classic ULP of the result.

The gate then accepts a case only if the kernel's worst ULP error is at most k times
NumPy's own worst ULP error (at least 1 ULP): "as accurate as NumPy, measured".
"""

from __future__ import annotations

import hashlib
import threading
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cached_property

import numpy as np

MPMATH_MAX_ELEMENTS = 10_000
MPMATH_DIGITS = 40
ULP_CAP = 1e300   # 'completely wrong'; keeps stored JSON finite


@dataclass(frozen=True)
class Oracle:
    kind: str                     # "float64" | "longdouble" | "mpmath" | "none"
    values: np.ndarray | None     # float64 / longdouble array, or an object array of mpf
    note: str = ""                # why there is no oracle, when kind == "none"

    @cached_property
    def split(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """An mpmath oracle as plain arrays: each value rounded to float64, what that rounding lost (in ULPs), and
        the size of that ULP. Kept together they still hold 32 digits, and whole arrays can be compared at once."""
        with _forty_digits():
            flat = self.values.ravel()
            near = np.array([float(v) for v in flat], dtype=np.float64)
            ulp = _spacing(near, np.dtype(np.float64))
            lost = np.array([float((v - n) / u) if np.isfinite(n) else 0.0
                             for v, n, u in zip(flat, near.tolist(), ulp.tolist(), strict=True)])
        return near, lost, ulp


def wider_long_double() -> bool:
    """True when np.longdouble really has more precision than float64 (x86 Linux)."""
    return np.finfo(np.longdouble).nmant > np.finfo(np.float64).nmant


def _cast(args: tuple, dtype: type) -> tuple:
    """Copies of the floating-point array arguments in `dtype`; indices and scalars unchanged."""
    return tuple(a.astype(dtype) if isinstance(a, np.ndarray) and a.dtype.kind == "f" else a for a in args)


def compute_oracle(module, args: tuple, ref: np.ndarray, wider: bool | None = None) -> Oracle:
    """The oracle for one case. `module` is the operator module, `ref` the reference output
    in the target dtype (it says which dtype we are judging and the output size)."""
    dtype = ref.dtype
    if dtype == np.float32:
        return Oracle("float64", np.asarray(module.reference(*_cast(args, np.float64)), dtype=np.float64))
    if dtype != np.float64:
        return Oracle("none", None, f"no oracle for {dtype}")
    if wider_long_double() if wider is None else wider:
        try:
            # Some libraries silently compute in float64 (scipy.sparse returns float64 for
            # long double input): only a long double result counts as an oracle.
            vals = np.asarray(module.reference(*_cast(args, np.longdouble)))
            if vals.dtype == np.longdouble:
                return Oracle("longdouble", vals)
        except Exception:  # a reference library without long double support: fall through
            pass
    exact = getattr(module, "exact", None)
    if exact is None:
        return Oracle("none", None, "no wider precision on this machine and the operator has no exact()")
    if ref.size > MPMATH_MAX_ELEMENTS:
        return Oracle("none", None, f"float64 large cases: tolerance check only (no wider precision on this "
                                    f"machine, and over {MPMATH_MAX_ELEMENTS:,} elements is too slow for mpmath)")
    return _exact_answer(exact, args)


# 40-digit arithmetic is the slowest part of checking a kernel, and all kernels of a round (and all mutants of
# an operator) are checked on the same inputs. The key is the inputs' own bytes, so only equal inputs share an
# answer; kernels run in another process and never see it.
_EXACT_ANSWERS: OrderedDict[tuple, Oracle] = OrderedDict()
_EXACT_KEEP = 128           # each holds at most MPMATH_MAX_ELEMENTS numbers
_MPMATH_LOCK = threading.Lock()


@contextmanager
def _forty_digits():
    """mpmath's precision is one setting for the whole process. Re-checks run in several threads, and without
    the lock the first to finish would drop the others from 40 digits to 15 in the middle of a calculation."""
    import mpmath

    with _MPMATH_LOCK, mpmath.workdps(MPMATH_DIGITS):
        yield


def _exact_answer(exact, args: tuple) -> Oracle:
    key = (exact, *((a.dtype.str, a.shape, hashlib.sha256(a.tobytes()).digest()) if isinstance(a, np.ndarray)
                    else (type(a), repr(a)) for a in args))
    with _forty_digits():
        if key not in _EXACT_ANSWERS:
            _EXACT_ANSWERS[key] = Oracle("mpmath", np.asarray(exact(*args), dtype=object))
            _EXACT_ANSWERS[key].values.setflags(write=False)
            while len(_EXACT_ANSWERS) > _EXACT_KEEP:
                _EXACT_ANSWERS.popitem(last=False)
        _EXACT_ANSWERS.move_to_end(key)
        return _EXACT_ANSWERS[key]


def error_scale(module, args: tuple) -> np.ndarray | None:
    """The operator's per-element term magnitude (float64), or None if it does not define one."""
    fn = getattr(module, "error_scale", None)
    return None if fn is None else np.asarray(fn(*args), dtype=np.float64)


def _spacing(values: np.ndarray, dtype: np.dtype, scale: np.ndarray | None = None) -> np.ndarray:
    """ULP size at each value (or at `scale`, if larger), in `dtype`, floored at the smallest
    normal number's spacing."""
    d = np.dtype(dtype)
    with np.errstate(over="ignore", invalid="ignore"):
        mag = np.abs(values.astype(np.float64))
        if scale is not None:
            mag = np.maximum(mag, scale)
        sp = np.spacing(mag.astype(d))
    floor = np.spacing(d.type(np.finfo(d).tiny))
    return np.maximum(sp, floor)


def _max_ulp_mp(out: np.ndarray, oracle: Oracle, dtype: np.dtype,
                scale: np.ndarray | None) -> tuple[float, int | None]:
    near, lost, ulp = oracle.split
    got = out.ravel().astype(np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        unit = _spacing(near, dtype, None if scale is None else scale.ravel())       # at least `ulp`
        # got - near is exact for close values, and both units are powers of two, so nothing is rounded away.
        err = np.abs((got - near) / unit - lost * (ulp / unit))
    err = np.where(np.isfinite(got) & np.isfinite(near), err, 0.0)
    at = int(np.argmax(err)) if err.size else 0
    worst = min(float(err[at]), ULP_CAP) if err.size else 0.0
    return worst, at if worst > 0 else None


def max_ulp_error(out: np.ndarray, oracle: Oracle,
                  scale: np.ndarray | None = None) -> tuple[float | None, list[int] | None]:
    """(worst ULP error over positions finite in both, its index), or (None, None) without
    an oracle. NaN/Inf positions are judged separately (against the reference)."""
    if oracle.kind == "none" or oracle.values is None:
        return None, None
    if scale is not None:
        scale = np.where(np.isfinite(scale), scale, 0.0)
    if oracle.kind == "mpmath":
        worst, flat = _max_ulp_mp(np.asarray(out), oracle, out.dtype, scale)
    else:
        wide = oracle.values.dtype
        with np.errstate(over="ignore", invalid="ignore"):
            mask = np.isfinite(out) & np.isfinite(oracle.values)
            diff = np.abs(out.astype(wide) - oracle.values)
            ulps = np.where(mask, diff / _spacing(oracle.values, out.dtype, scale).astype(wide), 0.0)
        if not mask.any():
            return 0.0, None
        flat = int(np.argmax(ulps))
        worst = min(float(ulps.ravel()[flat]), ULP_CAP)
    if flat is None:
        return worst, None
    return worst, [int(i) for i in np.unravel_index(flat, out.shape)]


def ulp_gaps(a: np.ndarray, b: np.ndarray, scale: np.ndarray | None = None) -> np.ndarray:
    """Elementwise |a - b| in ULPs of b's dtype (at max(|b|, scale)); 0 where either is
    not finite. Used by metamorphic relations: got vs expected."""
    if scale is not None:
        scale = np.where(np.isfinite(scale), scale, 0.0)
    with np.errstate(over="ignore", invalid="ignore"):
        mask = np.isfinite(a) & np.isfinite(b)
        diff = np.abs(a.astype(np.float64) - b.astype(np.float64))
        return np.where(mask, diff / _spacing(b, b.dtype, scale), 0.0)
