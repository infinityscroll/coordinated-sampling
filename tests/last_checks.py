"""Paired direct simulation with an independent exact last-step calculation."""

import itertools
import sys
from pathlib import Path

import numpy as np

base = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(base / "src"), str(base / "sampler")]
from exact import mpfr
from last import last, gain_two


def compare(p0, q0, k, n, seed):
    rng = np.random.default_rng(seed)
    p = np.array(p0, float) / sum(p0)
    q = np.array(q0, float) / sum(q0)
    d = len(q)
    first = rng.exponential(size=(n, d))
    clock = rng.exponential(size=(n, k - 1))
    u = rng.random(n)
    y = np.argmax(p / first, axis=1)
    a, b = [last(q, first, clock, u, reference=ref) for ref in (True, False)]
    assert (a[:, :-1] == b[:, :-1]).all()
    freq = np.array(
        [np.prod(q[list(word)]) for word in itertools.product(range(d), repeat=k)]
    )

    def zcheck(a, b):
        err = np.max(abs(a - b * n) / np.sqrt(np.maximum(1, n * b * (1 - b))))
        assert err < 6.0, err
        return err

    errors = []
    for tape in [a, b]:
        counts = np.bincount(tape @ (d ** np.arange(k)), minlength=d**k)
        errors.append(zcheck(counts, freq))
    c1 = (a == y[:, None]).sum(axis=1)
    c2 = (b == y[:, None]).sum(axis=1)
    for i in range(d):
        if p[i] == 0:
            continue
        init = np.array(mpfr(p0, q0, i, k)[1:], dtype=float)
        for cutoff in range(1, k + 1):
            old = (y == i) & (c1 >= cutoff)
            new = (y == i) & (c2 >= cutoff)
            errors.append(zcheck(old.sum(), p[i] * init[cutoff - 1]))
            diff = new.astype(int) - old
            assert diff.mean() > -5 * diff.std() / np.sqrt(n) - 2.0 / n
            if k == 2 and cutoff == 1:
                gain = gain_two(p0, q0, i)
                assert gain >= -1.0e-14
                errors.append(zcheck(new.sum(), p[i] * (init[0] + gain)))
                assert (
                    abs(diff.mean() - p[i] * gain)
                    <= 6 * diff.std() / np.sqrt(n) + 2.0 / n
                )
    print(
        p0,
        q0,
        k,
        n,
        "direct rates",
        round(np.mean(c1 > 0), 6),
        round(np.mean(c2 > 0), 6),
        "worst |z|",
        round(max(errors), 3),
        flush=True,
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    print(
        "binary MPFR and improvement",
        float(mpfr([1, 1], [9, 1], 1, 2)[1]),
        gain_two([1, 1], [9, 1], 1),
    )
    n = 0
    cases = [
        ([1, 1], [9, 1]),
        ([7, 1], [1, 4]),
        ([3, 1, 0], [1, 4, 3]),
        ([2, 8, 1], [0, 6, 4]),
        ([1, 1], [1, 0]),
        ([1, 9, 7, 3], [6, 1, 11, 9]),
    ]
    for a, (p, q) in enumerate(cases):
        for k in (1, 2, 3, 4):
            trials = 262144
            compare(p, q, k, trials, 8412 + a * 4 + k)
            n += trials
    print("paired trials", n)
