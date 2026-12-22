"""Rational upper and lower sums for the central-hit frontier and gap."""

from fractions import Fraction as F
from itertools import combinations
from random import Random


def cdf(k, z):
    return (z / (1 + z)) ** k


def loss_sums(k, delta, n=512):
    # Every summand is increasing, and the mesh is uniform in t.
    step = (1 - delta) / n
    f = [cdf(k, k * delta + (k - 1) * step * j) for j in range(n + 1)]
    return step * sum(f[:-1]), step * sum(f[1:])


def lattice(k, n=256):
    # All delta in [a/n,(a+1)/n]. Extend the interval left to a/n,
    # substitute (a+1)/n for delta in the integrand, right sums in t.
    # Rounding every summand upward to the next billionth suffices.
    M = 10**9
    vals = [(M * j**k + (j + n) ** k - 1) // (j + n) ** k for j in range(k * n + 1)]
    return F(
        max(
            sum(vals[(a + 1) + (k - 1) * j] for j in range(a + 1, n + 1))
            for a in range(n)
        ),
        n * M,
    )


def tail(k=9, n=256):
    # On t>=delta, D<=kt. (1+1/(kt))**k increases with k.
    return sum(F(k * j, n + k * j) ** k for j in range(1, n + 1)) / n


def extreme_match(k, n, delta):
    # The first coordinate is the target-only mass, q is uniform on n labels.
    prev = F(0)
    D = F(0)
    total = F(0)
    for j in range(1, n + 1):
        below = max(F(0), F(j, n) ** k - delta)
        p = below - prev
        D = (j - 1) * p - prev
        assert D >= 0
        total += p * (1 - cdf(k, D))
        prev = below
    assert prev == 1 - delta
    return total


def unweighted(p, q, k):
    # Independent max-flow-free reference by enumerating all cuts.
    sp, sq = sum(p), sum(q)
    ratios = [F(a * sq, b * sp) if b else None for a, b in zip(p, q)]
    D = lambda t: sum(max(F(0), t * b / sq - F(a, sp)) for a, b in zip(p, q))
    H = sum(F(a, sp) * (1 - cdf(k, D(x))) for a, x in zip(p, ratios) if x is not None)
    failure = max(
        F(sum(p[i] for i in s), sp) - 1 + (1 - F(sum(q[i] for i in s), sq)) ** k
        for n in range(len(q) + 1)
        for s in combinations(range(len(q)), n)
    )
    return failure, H


def exact_audit():
    rng = Random(123701)
    pairs = steps = cuts = 0
    for k in range(1, 9):
        for _ in range(400):
            n = rng.randrange(2, 7)
            p, q = ([rng.randrange(0, 7) for i in range(n)] for j in range(2))
            if not sum(p) or not sum(q):
                continue
            d, h = unweighted(p, q, k)
            # Upper bound on sharp loss integrates to lower bound on match.
            low, high = loss_sums(k, d, 32)
            assert 1 - d >= h >= 1 - d - high
            pairs += 1
            cuts += 2**n
            # Random lumping with a deterministic map.
            part = [rng.randrange(3) for i in p]

            def collapse(w):
                return [
                    sum(w[i] for i, g in enumerate(part) if g == j) for j in range(3)
                ]

            d2, h2 = unweighted(collapse(p), collapse(q), k)
            assert d2 <= d and h2 >= h
            steps += 1
    print(
        "exact weighted probability pairs",
        pairs,
        "all cuts",
        cuts,
        "coarsenings",
        steps,
        flush=True,
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    for k in range(2, 9):
        b = lattice(k)
        print("uniform gap bound", k, str(b), float(b))
        assert b < F(171, 1000)
    b = tail()
    print("uniform gap bound", 9, "and above", float(b))
    assert b < F(171, 1000) and (3 - F(171, 1000)) ** 2 > 8
    for k in (1, 2, 4, 8):
        for d in [F(0), F(1, 5), F(1, 2)]:
            l, h = loss_sums(k, d, 256)
            extremal = [extreme_match(k, n, d) for n in (8, 32, 128)]
            print(
                "k",
                k,
                "A",
                float(1 - d),
                "guarantee",
                float(1 - d - h),
                float(1 - d - l),
                "finite example",
                *[round(float(v), 9) for v in extremal],
                flush=True,
            )
            assert 1 - d >= extremal[0] >= extremal[1] >= extremal[2] >= 1 - d - h
    exact_audit()
