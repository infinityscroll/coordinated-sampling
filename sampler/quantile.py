"""Independent Gamma marginals with one first exponential per label.

NumPy and SciPy reference. Do not treat unshuffled output as iid. The entire
unordered count vector is multinomial. A uniform independent permutation of
the chosen marks produces iid labels. For a context tree use only the counts.
"""

from __future__ import annotations
import numpy as np
from scipy.special import gammaincinv, gammainccinv


def gamma_time(shape, first):
    """Solve Q(shape,x)=exp(-first) for x. Avoid 1-exp(-tiny)."""
    a, b = np.broadcast_arrays(np.asarray(shape), np.asarray(first, np.float64))
    out = np.empty(b.shape)
    mask = b < 0.7
    out[mask] = gammaincinv(a[mask], -np.expm1(-b[mask]))
    out[~mask] = gammainccinv(a[~mask], np.exp(-b[~mask]))
    if not np.all(np.isfinite(out)):
        raise ValueError("ill-scaled exponential variates")
    return out


def race(q, first, k):
    """Unshuffled count representative, ordered by arrival time."""
    q, first = np.broadcast_arrays(
        np.asarray(q, np.float64), np.asarray(first, np.float64)
    )
    if q.ndim < 1 or not q.shape[-1] or not isinstance(k, (int, np.integer)) or k < 1:
        raise ValueError("positive integer k and nonempty vocabulary required")
    k = int(k)
    if (
        not np.isfinite(q).all()
        or not (q >= 0).all()
        or not (q > 0).any(axis=-1).all()
        or not np.isfinite(first).all()
        or not (first > 0).all()
    ):
        raise ValueError(
            "need finite nonnegative rows with positive mass and positive clocks"
        )
    shape = q.shape
    q = q.reshape(-1, shape[-1])
    e = first.reshape(q.shape)
    if k == 1:
        return (q / e).argmax(-1).reshape(*shape[:-1], 1)
    width = min(q.shape[-1], k)
    r = np.arange(len(q))[:, None]
    scores = q / e
    best = np.argpartition(-scores, width - 1, axis=-1)[:, :width]
    eb = e[r, best]
    qb = q[r, best]
    a = gamma_time(np.arange(2, k + 1)[:, None], eb[:, None, :])
    # Reciprocal times. Ignore zero rates without manufacturing infinities.
    other = qb[:, None, :] / a
    flat = np.concatenate([scores[r, best], other.reshape(len(q), -1)], axis=-1)
    winner = np.argpartition(-flat, k - 1, axis=-1)[:, :k]
    winner = winner[r, np.argsort(-flat[r, winner], axis=-1)]
    return best[r, winner % width].reshape(*shape[:-1], k)


def sample(q, k, rng):
    """Return an ordered iid list and its target-side randomness."""
    q = np.asarray(q, dtype=np.float64)
    first = rng.exponential(size=q.shape)
    marks = race(q, first, k)
    return rng.permuted(marks, axis=-1), first


def target(p, first):
    """Draw from the target weights on exactly the same vocabulary."""
    p, first = np.broadcast_arrays(
        np.asarray(p, dtype=np.float64), np.asarray(first, dtype=np.float64)
    )
    if not p.ndim or not np.isfinite(first).all() or not (first > 0).all():
        raise ValueError("require finite positive times on a nonempty vocabulary")
    if not np.isfinite(p).all() or not (p >= 0).all() or not (p > 0).any(axis=-1).all():
        raise ValueError("invalid target weights")
    return (p / first).argmax(-1)
