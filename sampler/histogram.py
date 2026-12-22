"""Select counts in a Gamma race without advancing one event per draw.

The normal approximation is a starting guess only. The final cut is
certified by checking the largest selected event against the earliest
unselected event on each row. No fractional counts are returned.
"""

import numpy as np
from scipy.special import ndtri, gammainccinv


def boundary(weights, counts, u):
    # u = exp(-E) is the survival probability for every Gamma shape.
    tt = np.zeros(counts.shape)
    active = (weights > 0) & (counts > 0)
    if np.any(active):
        tt[active] = gammainccinv(counts[active], u[active]) / weights[active]
    tt[weights == 0] = np.inf
    return tt


def propose(p, k, u):
    # Gamma and Poisson normal approximations to the final time and count.
    z = ndtri(u)
    offset = np.sum(np.sqrt(p) * z, axis=1, keepdims=True)
    t = np.maximum(0.1, k - np.sqrt(k) * offset + 0.5 * (offset**2 - 1))
    mean = t * p
    guess = np.where(
        p > 0, np.maximum(0, mean + np.sqrt(mean) * z + (z * z - 1) / 6), 0.0
    )
    # First arrivals are known exactly. Fix small counts and leave zeros out.
    guess = np.where(-np.log(u) <= mean, np.maximum(1.0, guess), 0.0)
    total = guess.sum(-1, keepdims=True)
    guess = np.where(total > 0, guess * (k / np.maximum(1.0, total)), k * p)
    base = np.floor(guess).astype(np.int64)
    deficit = k - base.sum(-1)
    frac = np.where(p > 0, guess - base, -np.inf)
    order = np.argsort(-frac, axis=-1)
    base[np.arange(len(p))[:, None], order] += (
        np.arange(p.shape[-1])[None, :] < deficit[:, None]
    )
    return base


def histogram(p, k, u, *, diagnostics=None):
    """Return exact integer histograms for supplied unit uniforms, shape (B,V).

    Weights p may be a broadcastable single distribution (V,). Zeros are
    allowed. Use positive finite inputs for active weights. Inputs are
    interpreted in floating arithmetic. Integers above 2**48 are excluded.
    """
    p, u = np.broadcast_arrays(
        np.asarray(p, dtype=np.float64), np.asarray(u, dtype=np.float64)
    )
    if not (
        1 <= k < 2**48
        and k == int(k)
        and p.ndim == 2
        and p.shape[-1]
        and np.all((u > 0) & (u < 1))
        and np.all(p >= 0)
        and np.all(np.isfinite(p.sum(-1)))
        and np.all(p.sum(-1) > 0)
    ):
        raise ValueError(
            "need valid row weights, open-interval uniforms and positive integer k"
        )
    p = p / p.sum(-1, keepdims=True)
    h = propose(p, k, u)
    if not np.all(h.sum(-1) == k) or np.any((p == 0) & (h != 0)):
        raise ArithmeticError("initial apportionment outside supported numerical range")
    last = boundary(p, h, u)
    last[h == 0] = 0.0
    following = boundary(p, h + 1, u)
    rows = np.arange(len(h))
    moves = np.zeros(len(h), dtype=int)
    while rows.size:
        src = np.argmax(last[rows], axis=1)
        dst = np.argmin(following[rows], axis=1)
        wrong = last[rows, src] > following[rows, dst]
        rows = rows[wrong]
        if not len(rows):
            break
        src, dst = src[wrong], dst[wrong]
        h[rows, src] -= 1
        h[rows, dst] += 1
        following[rows, src] = last[rows, src]
        last[rows, dst] = following[rows, dst]
        last[rows, src] = boundary(p[rows, src], h[rows, src], u[rows, src])
        following[rows, dst] = boundary(p[rows, dst], h[rows, dst] + 1, u[rows, dst])
        moves[rows] += 1
        if np.any(moves[rows] > k):
            raise ArithmeticError("inconsistent cut after more than k exchanges")
    if not (
        np.all(np.isfinite(last))
        and np.all(np.max(last, axis=1) <= np.min(following, axis=1))
    ):
        raise ArithmeticError("non-finite or inconsistent final cut")
    if diagnostics is not None:
        diagnostics["moves"] = moves
    return h
