"""Closed-form binary comparison and a separate scalar integral."""

from math import comb, exp, log, prod, isclose
from pathlib import Path
from fractions import Fraction
import json
import sys
from random import Random

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from exact import gls, mpfr


def poly(x, k):
    term = total = 1.0
    for j in range(1, k):
        term *= x / j
        total += term
    return total


def curves(p, q, k):
    """Probability of either proposed label equalling the target (any match)."""
    assert 0 <= p <= 1 and 0 <= q <= 1 and k >= 1
    if p > q:
        p, q = 1 - p, 1 - q
    if p == q:
        return [1.0] * 4
    if q == 1.0:
        return [p] * 4
    if p == 0.0:
        return [1 - q**k] * 4
    x = (q - p) / (1 - p)
    d = (q - p) / (1 - q)
    gls_miss = (1 - p) * sum(
        comb(k - 1, l)
        * q ** (k - 1 - l)
        * (1 - q) ** l
        * prod(j * d / (k + j * d) for j in range(1, l + 2))
        for l in range(k)
    )
    poisson_miss = (1 - p) * x**k
    lo = 0.0
    if k > 1:
        hi = 1.0
        while x * hi < log(poly(q * hi, k)):
            hi *= 2
        for _ in range(85):
            y = (hi + lo) / 2
            if x * y >= log(poly(q * y, k)):
                hi = y
            else:
                lo = y
    t = lo
    first = (1 - p) * exp(-t * (1 - q) / (1 - p))
    second = (1 - q) * exp(-t) * sum(q**j * poly(t, j + 1) for j in range(k))
    gamma_miss = first - second
    return [1 - gls_miss, 1 - poisson_miss, 1 - gamma_miss, 1 - max(0, q**k - p)]


def check(adaptive):
    rng = Random(56064)
    pairs = []
    for k in (1, 2, 3, 4, 8, 16):
        for a, b in [
            (50, 90),
            (90, 50),
            (99, 100),
            (0, 100),
            (0, 0),
            (100, 100),
            (0, 9),
            (99, 98),
            (50, 51),
            (1, 99),
        ] + [(rng.randrange(101), rng.randrange(101)) for _ in range(12)]:
            row = curves(a / 100, b / 100, k)
            assert all(-1e-12 <= x <= 1 + 1e-12 for x in row) and all(
                x <= y + 1e-12 for x, y in zip(row, row[1:])
            )
            assert (
                max(
                    abs(x - y)
                    for x, y in zip(row, curves((100 - a) / 100, (100 - b) / 100, k))
                )
                < 1e-12
            )
            for t, f in enumerate((gls, mpfr)):
                r = sum(
                    Fraction(w, 100) * f([a, 100 - a], [b, 100 - b], i, k)[1]
                    for i, w in enumerate((a, 100 - a))
                    if w
                )
                assert abs(row[t] - float(r)) < 1e-12
            pairs.append([a, b, k, *row])
    print("binary probabilities for 50%, 90%, k=4", curves(0.5, 0.9, 4))
    print(
        len(pairs), "binary checks against exact active-row and Poisson probabilities"
    )
    if adaptive:
        from scipy.integrate import quad
        from scipy.optimize import brentq

        peak = 0.0
        for a, b, k, *probs in pairs:
            p, q = a / 100, b / 100
            if p > q:
                p, q = 1 - p, 1 - q
            if q == 1 or p == 0 or p == q:
                continue

            def miss(x):
                lam = q * x / (1 - q)
                return exp(-x) * max(
                    0.0, exp(-p * x / (1 - p)) - exp(-lam) * poly(lam, k)
                )

            # Locate the corner in the integration variable independently.
            # Evaluating the two positive exponentials at a few Gauss nodes
            # can miss a narrow positive interval at the end of a panel.
            def sign(x):
                lam = q * x / (1 - q)
                return lam - p * x / (1 - p) - log(poly(lam, k))

            corner = brentq(sign, 1e-8, 60) if k > 1 and sign(60) > 0 else 0.0
            a, e = quad(
                miss,
                0,
                60,
                points=[
                    corner,
                    0.00001,
                    0.0001,
                    0.001,
                    0.01,
                    0.05,
                    0.1,
                    0.2,
                    0.5,
                    1,
                    2,
                    4,
                    8,
                    16,
                    32,
                ],
                epsabs=1e-12,
                epsrel=1e-12,
                limit=400,
            )
            peak = max(peak, abs(1 - a - probs[2]))
        print("direct quadrature, largest deviation", peak)
        assert peak < 2e-12
    if "--json" in sys.argv:
        print(json.dumps(pairs))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    check("--adaptive" in sys.argv)
