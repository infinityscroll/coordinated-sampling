"""Numerical evaluation of the Gamma-quantile coupling for widths 1..4."""

import ctypes as ct
from pathlib import Path
import sys
import numpy as np
from scipy.special import roots_legendre

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sampler"))
from quantile import gamma_time

ptr = ct.c_void_p
integer = ct.c_int
lib = ct.CDLL(str(Path(__file__).with_name("quant_eval_kernels.so")))
lib.qtail.argtypes = [integer, integer, ptr, ptr, integer, ptr, ptr, ptr, ptr]
lib.qtail.restype = integer
lib.qhits.argtypes = [integer, integer, ptr, ptr, ptr, integer, ptr, ptr, ptr]
lib.qhits.restype = integer


def grid(n=20, shift=False):
    # Equal order on each interval in t^(1/12). Endpoints vary for a
    # convergence check, including changes in all internal boundaries.
    if not 2 <= n <= 256:
        raise ValueError(n)
    ends = (
        [0, 0.03, 0.19, 0.6, 1.4, 3.3, 6, 11, 23, 48]
        if not shift
        else [0, 0.02, 0.09, 0.31, 0.87, 1.82, 3.92, 8, 15, 31, 48]
    )
    ends = np.array(ends) ** (1 / 12)
    u, w = roots_legendre(n)
    z = ends[:-1, None] + np.diff(ends)[:, None] * (u + 1) / 2
    xs = (z**12).ravel()
    wt = (12 * z**11 * np.diff(ends)[:, None] * w / 2).ravel()
    assert abs(np.dot(wt, np.exp(-xs)) - 1) < 1e-8
    return xs, wt


def tails(x, y, n=20, shift=False, batch=320):
    x = np.require(x, dtype=np.float64, requirements=["A", "C"])
    y = np.require(y, dtype=np.int32, requirements=["A", "C"])
    if x.ndim < 2 or x.shape[-2] != 2 or x.shape[:-2] != y.shape:
        raise ValueError("need (...,2,V) and (...)")
    v = x.shape[-1]
    if (
        v >= 2**29
        or batch < 1
        or batch > 100000
        or np.any(y < 0)
        or np.any(y >= v)
        or not np.all(x >= 0)
        or not np.all(np.abs(x.sum(-1) - 1.0) < 1e-11)
    ):
        raise ValueError("expected normalized weights and a valid target column")
    t, wt = grid(n, shift)
    wt *= np.exp(-t)
    out = np.zeros(y.shape + (10,))
    x = x.reshape(-1, 2, v)
    y = y.ravel()
    a = out.reshape(-1, 10)
    for j in range(0, len(y), batch):
        row = x[j : j + batch]
        col = y[j : j + batch]
        pi = row[np.arange(len(col)), 0, col]
        if np.any(pi <= 0):
            raise ValueError("impossible target draw")
        tm = gamma_time(np.arange(2, 5)[None, :, None], pi[:, None, None] * t)
        err = lib.qtail(
            len(row),
            v,
            row.ctypes.data,
            col.ctypes.data,
            len(t),
            t.ctypes.data,
            wt.ctypes.data,
            tm.ctypes.data,
            a[j].ctypes.data,
        )
        if err:
            raise ValueError("bad row", j + err - 1)
    if not np.all(np.isfinite(out)):
        raise ArithmeticError("nonfinite result")
    return out


def hit_bounds(p, q, keep=128, step=2e-5, n=20, shift=False):
    """Brackets grouping error and replacing tail clocks only.
    Time integration and floating error must be checked separately.
    """
    p, q = [np.asarray(vec, dtype=float) for vec in (p, q)]
    if (
        p.shape != q.shape
        or p.ndim != 1
        or min(p.min(), q.min()) < 0
        or not (abs(p.sum() - 1) < 1e-12 and abs(q.sum() - 1) < 1e-12)
        or keep < 1
        or len(p) >= 2**29
        or step < 0
    ):
        raise ValueError("need normalized probabilities and a positive budget")
    ids = np.flatnonzero(q > 0)
    order = np.argsort(p[ids] / q[ids])
    ix = ids[order]
    r = p[ix] / q[ix]
    # Integrate the slope rather than subtracting close positive masses.
    d = np.cumsum(np.diff(r, prepend=0.0) * np.cumsum(np.r_[0.0, q[ix][:-1]]))
    pos = p[ix] > 0
    r = r[pos]
    d = d[pos]
    w = p[ix][pos]
    if not len(r):
        return np.zeros(4), np.zeros(4), np.zeros(4), 0
    if step > 0:
        # A group of consecutive items whose cumulative mass ends in the
        # same cell. Split *before* every jump, so every nonsingleton
        # group has mass <= step.
        end = np.floor(np.cumsum(w) / step)
        start = np.r_[0.0, end[:-1]]
        split = start != end
        keep_ids = np.flatnonzero(split)
        edges = np.unique(np.r_[0, keep_ids, keep_ids + 1, len(w)])
    else:
        edges = np.arange(len(w) + 1)
    left = edges[:-1]
    right = edges[1:] - 1
    mass = np.add.reduceat(w, left)
    idx = np.unique(np.concatenate([left, right, (left + right) // 2]))
    if step:
        assert np.max(mass[right > left], initial=0) <= step + 1e-11
    heavy = np.argsort(-q)
    heavy = heavy[q[heavy] > 0]
    tail = np.sum(q[heavy[keep:]] ** 2)
    items = heavy[:keep]
    data = np.stack([p[items], q[items]], axis=-1)
    nodes, wt = grid(n, shift)
    s = np.empty((len(idx), 4))
    ri, di = r[idx], d[idx]
    code = lib.qhits(
        len(idx),
        len(items),
        data.ctypes.data,
        ri.ctypes.data,
        di.ctypes.data,
        len(wt),
        nodes.ctypes.data,
        wt.ctypes.data,
        s.ctypes.data,
    )
    if code:
        raise ArithmeticError("bad row", code)
    # Quadrature noise can have microscopic nonmonotonicity. Do not repair it.
    base = mass @ s[np.searchsorted(idx, (left + right) // 2)]
    lower = mass @ s[np.searchsorted(idx, right)]
    upper = (
        mass @ s[np.searchsorted(idx, left)] + np.arange(4) * np.arange(1, 5) / 2 * tail
    )
    return lower, base, upper, len(idx)
