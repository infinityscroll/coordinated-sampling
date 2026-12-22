"""Optional C++17/Boost accelerator with NumPy RNG. Pure SciPy in quantile.py."""

import ctypes as ct
from pathlib import Path
import numpy as np

_I = ct.c_int
_P = ct.c_void_p
_f = ct.CDLL(str(Path(__file__).with_name("race_rows.so"))).race_rows
_f.argtypes = [_I, _I, _I, _I, _P, _P, _P, _P]
_f.restype = _I


def race(q, first, k, extra=None):
    """Return arrival-ordered marks. For quantile events these require shuffling."""
    q, e = [
        np.require(z, dtype=np.float64, requirements=["A", "C"]) for z in (q, first)
    ]
    if (
        q.shape != e.shape
        or q.ndim < 1
        or not (0 < q.shape[-1] < 2**31 and 0 < k <= 10**6)
    ):
        raise ValueError("invalid shapes or k")
    d = q.shape[-1]
    n = q.size // d
    if not 0 < n < 2**31:
        raise ValueError("invalid batch size")
    if extra is not None:
        extra = np.require(extra, dtype=np.float64, requirements=["A", "C"])
        if extra.shape != (*q.shape[:-1], k - 1):
            raise ValueError("expected k-1 repeat clocks")
    z = np.empty((*q.shape[:-1], k), np.int32)
    err = _f(
        n,
        d,
        k,
        int(extra is None),
        q.ctypes.data,
        e.ctypes.data,
        0 if extra is None else extra.ctypes.data,
        z.ctypes.data,
    )
    if err:
        raise ValueError("native race rejected row or configuration", err)
    return z


def draw(q, k, rng):
    """Independent marks in the required list order. Second output is Exp(1)."""
    e = rng.exponential(size=q.shape)
    return rng.permuted(race(q, e, k), axis=-1), e


def counts(q, k, rng):
    """Counts represented by a list of marks in arbitrary order."""
    e = rng.exponential(size=q.shape)
    return race(q, e, k), e


def poisson(q, k, rng):
    e = rng.exponential(size=q.shape)
    extra = rng.exponential(size=(*q.shape[:-1], k - 1))
    return race(q, e, k, extra), e
