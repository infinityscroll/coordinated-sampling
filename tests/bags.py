"""Rational checks of expected shared counts and the minimax curve."""

from fractions import Fraction as F
from functools import lru_cache
from itertools import product
from math import comb
from random import Random


def value(k, l, a, b, c):
    # Mean time to failure as the two counts approach their limits.
    @lru_cache(None)
    def step(i, j):
        if min(i, j) == 0:
            return F(0)
        return (
            1
            + c * step(i - 1, j - 1)
            + (a - c) * step(i - 1, j)
            + (b - c) * step(i, j - 1)
        ) / (a + b - c)

    return step(k, l)


def curve(k, l, u):
    u = F(u)
    return u * value(k, l, F(k), F(l), u)


def expansion(k, l, u):
    u = F(u)
    return u * sum(
        comb(c + x + y, c)
        * comb(x + y, x)
        * u**c
        * (k - u) ** x
        * (l - u) ** y
        / (k + l - u) ** (c + x + y + 1)
        for c in range(min(k, l))
        for x in range(k - c)
        for y in range(l - c)
    )


def poisson(p, q, k, l):
    # Insert a point on token i. Elapsed base time for this label is
    # measured directly so no additional rate factor is needed.
    score = F(0)
    for x, y in zip(p, q):
        if x * y == 0:
            continue
        common = sum(min(a / x, b / y) for a, b in zip(p, q))
        score += value(k, l, 1 / x, 1 / y, common)
    return score


def check():
    for k, l in product(range(1, 9), repeat=2):
        prior = F(0)
        for j in range(11):
            u = F(j * min(k, l), 10)
            g = curve(k, l, u)
            assert g == expansion(k, l, u)
            assert prior <= g <= u
            assert g >= u * value(k, l, F(k), F(l), F(0))
            if k == 1:
                assert g == u * (1 - ((l - u) / (l + 1 - u)) ** l)
            # Common component and distinct private remainders.
            assert g == poisson(
                [u / k, 1 - u / k, F(0)], [u / l, F(0), 1 - u / l], k, l
            )
            prior = g
        if k == l:
            assert value(k, l, F(k), F(l), F(0)) == 1 - F(comb(k + l, k), 4**k)
    print("704 rational overlap cases and equality witnesses")
    rng = Random(44223)
    for _ in range(3000):
        n = rng.randrange(2, 9)
        k = rng.randrange(1, 8)
        l = rng.randrange(1, 8)

        def law():
            w = [rng.randint(0, 20) for j in range(n)]
            if not sum(w):
                w[0] = 1
            return [F(x, sum(w)) for x in w]

        p, q = law(), law()
        u = sum(min(k * x, l * y) for x, y in zip(p, q))
        h = poisson(p, q, k, l)
        assert curve(k, l, u) <= h <= u
    print("3000 further exact overlaps")
    for k in [1, 2, 4, 8, 16, 64, 128]:
        print(k, "equal-budget ratio", float(1 - F(comb(2 * k, k), 4**k)))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    check()
