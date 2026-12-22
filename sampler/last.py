"""Threshold the last proposal of an iid list while sharing first clocks.

Weights q are nonnegative normalized probabilities with positive finite mass.
The target uses first only, exactly as in clocks.target. The conditional
law of the old first k-1 marked arrivals is the ordinary Poisson race.
"""

import math
import numpy as np


def last(q, first, refresh, mark, *, reference=False):
    """Array reference implementation for a single shared row of probabilities.

    first is (B,V) Exp(1). refresh is (B,k-1) Exp(1), independent of first.
    mark is a vector of independent uniforms. Only k-2 refresh values are
    required in the new rule. The last column sizes the reference call.
    Return k iid proposals. The comparison uses the same first k-1 labels.
    """
    q = np.asarray(q, dtype=np.float64)
    if q.ndim != 1 or not (np.all(q >= 0) and np.isfinite(q.sum()) and q.sum() > 0):
        raise ValueError("invalid weights")
    q = q / q.sum()
    n, d = first.shape
    k = refresh.shape[1] + 1
    if d != len(q) or refresh.shape[0] != n or np.shape(mark) != (n,):
        raise ValueError("incompatible shapes")
    r = np.arange(n)
    times = np.divide(
        first, q, out=np.full_like(first, np.inf, dtype=np.float64), where=q > 0.0
    )
    ids = np.empty((n, k), dtype=np.int64)
    seen = np.zeros((n, d), bool)
    if k == 1:
        return times.argmin(axis=1)[:, None]
    for j in range(k - 1):
        i = ids[:, j] = times.argmin(-1)
        s = times[r, i]
        seen[r, i] = True
        if j < k - 2:
            times[r, i] += refresh[:, j] / q[i]
    unseen = np.where(seen, np.inf, times)
    new = unseen.argmin(axis=1)
    wait = unseen[r, new] - s
    cdf = np.cumsum(np.where(seen, q, 0.0), axis=-1)
    m = cdf[:, -1]
    u = np.sum(np.where(seen, 0.0, q), axis=-1)
    # Sample a prospective repeat before deciding which outcome to use.
    old = (cdf < np.minimum(mark * m, np.nextafter(m, 0.0))[:, None]).sum(axis=1)
    old = np.where(mark == 0.0, seen.argmax(axis=1), old)
    if reference:
        use = wait < refresh[:, -1] / m
    else:
        # log1p is accurate for u near zero. Use log(m) for u near one.
        cutoff = np.ones(n)
        small = (u > 0) & (u < 0.5)
        cutoff[small] = -np.log1p(-u[small]) / u[small]
        rest = u >= 0.5
        cutoff[rest] = -np.log(m[rest]) / u[rest]
        use = wait <= cutoff
    ids[:, -1] = np.where((u > 0) & use, new, old)
    return ids


def gain_two(p, q, i):
    # Integrated over the first mark and target time. Conditional on Y=i.
    p, q = [np.array(x, dtype=float) / np.sum(x) for x in (p, q)]
    if not p[i]:
        raise ValueError("conditioning on zero mass")
    if not q[i]:
        return 0.0
    r = p[i] / q[i]
    d = np.maximum(0, r * q - p).sum()
    v = []
    for j, (x, m) in enumerate(zip(p, q)):
        if j == i or m == 0 or x / m >= r:
            continue
        rate = (1 + d) / (r - x / m)
        a = -math.log(m) / (1 - m)
        v.append(m / (1 + d) * (-math.expm1(-a * (rate - m)) / (rate - m) - 1 / rate))
    return math.fsum(v)
