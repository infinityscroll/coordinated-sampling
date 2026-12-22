"""Uniform shuffle, survival order and an independent gamma-free analytic check."""

import itertools
from math import prod
from pathlib import Path
import sys
import numpy as np
from scipy.integrate import quad_vec
from scipy.special import gammaincc

base = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(base / "src"), str(base / "sampler")]
from exact import mpfr
from quantile import race, sample, target, gamma_time


def conditional(p0, q0, i, k, eps=5e-9):
    """Integrate over target first time. Direct convolution at each node."""
    p, q = [np.asarray(w, dtype=float) / sum(w) for w in (p0, q0)]
    assert p[i] > 0
    other = np.arange(len(q)) != i
    if q[i] == 0:
        return np.zeros(k)

    def inner(t):
        a = p[i] * t
        s = gamma_time(np.arange(1, k + 1), a) / q[i]
        all_prob = []
        for m, stop in enumerate(s, start=1):
            degree = k - m
            j = np.arange(1, degree + 2)
            logs = np.minimum(
                np.log(np.clip(gammaincc(j, stop * q[other, None]), 1.0e-300, 1))
                + p[other, None] * t,
                0.0,
            )
            cdf = np.exp(logs)
            total = np.array([1.0])
            for v in cdf:
                total = np.convolve(total, np.diff(v, prepend=0.0))[: degree + 1]
            all_prob.append(total.sum())
        return np.exp(-t) * np.array(all_prob)

    x, e = quad_vec(
        inner, 0.0, 42.0, points=np.logspace(-16, 1, 18), epsabs=eps, epsrel=eps
    )
    assert e < eps * 1.1, e
    return x


def trial(p, q, k, rng, n=131072):
    d = len(p)
    codes = d ** np.arange(k - 1, -1, -1)
    hist = np.zeros(d**k, np.int64)
    raw = np.zeros(d**k, np.int64)
    overlap = np.zeros((d, k), np.int64)
    for batch in range(0, n, 8192):
        b = min(8192, n - batch)
        xs, first = sample(np.broadcast_to(q, (b, d)), k, rng)
        y = target(p, first)
        unshuffled = race(q, first, k)
        assert np.array_equal(np.sort(unshuffled), np.sort(xs))
        assert np.array_equal(unshuffled[:, 0], target(q, first))
        raw += np.bincount(unshuffled @ codes, minlength=d**k)
        hist += np.bincount(xs @ codes, minlength=d**k)
        copies = (xs == y[:, None]).sum(-1)
        for m in range(1, k + 1):
            overlap[:, m - 1] += np.bincount(y[copies >= m], minlength=d)

    def check(got, ref):
        assert not np.any(got[ref == 0])
        z = np.max(abs(got - n * ref) / np.sqrt(np.maximum(1, n * ref * (1 - ref))))
        assert z < 6.5, z
        return z

    freq = np.array(
        [prod(q[i] / sum(q) for i in w) for w in itertools.product(range(d), repeat=k)]
    )
    if p == q == [1, 1] and k == 3:
        assert raw[3] == raw[4] == 0 and hist[3] * hist[4] > 0
        print(
            "equal coin 011,100 before",
            raw[[3, 4]],
            "after",
            hist[[3, 4]],
            "intended",
            int(n / 8),
        )
    z = check(hist, freq)
    ref = np.zeros_like(overlap, dtype=float)
    prior = np.zeros_like(ref)
    for i in range(d):
        if p[i] > 0:
            ref[i] = p[i] / sum(p) * conditional(p, q, i, k)
            prior[i] = p[i] / sum(p) * np.asarray(mpfr(p, q, i, k)[1:], dtype=float)
    z = max(z, check(overlap, ref))
    assert np.min(ref - prior) > -2e-8, (ref, prior)
    print(
        p,
        q,
        k,
        "MPFR",
        round(prior[:, 0].sum(), 8),
        "gamma",
        round(ref[:, 0].sum(), 8),
        "observed",
        round(overlap[:, 0].sum() / n, 6),
        "max |z|",
        round(z, 3),
        flush=True,
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    rng = np.random.default_rng(32301)
    for p, q, k in [
        ([1, 1], [1, 1], 3),
        ([1, 1], [9, 1], 2),
        ([1, 1], [9, 1], 4),
        ([1, 1], [1, 0], 3),
        ([1, 0, 1], [1, 1, 0], 2),
        ([2, 2, 1], [1, 8, 2], 4),
        ([15, 1, 1, 2, 0], [1, 8, 3, 4, 4], 3),
        ([9, 1], [1, 5], 6),
    ]:
        trial(p, q, k, rng)
