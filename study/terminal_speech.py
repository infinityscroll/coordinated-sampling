"""Conditional Monte Carlo over the identity of marks preceding a last hit.

Integrate all waiting times and the target draw analytically except for
the mixture choice of the target label. See notes/LAST-INTEGRAL.md.
"""

from pathlib import Path
import sys, csv, time
import numpy as np
from scipy.special import gammainc
from voice import scores

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sampler"))
from last import gain_two


def calc(p, q, k, rng, n):
    both = q > 0
    x, y = p[both], q[both]
    labels = np.argsort(x / y)
    x, y = x[labels], y[labels]
    r = x / y
    a = y.cumsum()
    b = x.cumsum()
    D = np.maximum(0.0, a * r - b)
    w = x / (1 + D) * (D / (1 + D)) ** (k - 1)
    mp = x @ (1 - (D / (1 + D)) ** k)
    total = w.sum()
    if total < 1e-16:
        return mp, 0.0, 0.0, 0.0
    ii = rng.choice(len(x), n, p=w / total)
    ri = r[ii, None]
    z = rng.random((n, k - 1)) * D[ii, None]
    left = np.zeros_like(z, dtype=int)
    right = np.broadcast_to(ii[:, None], z.shape).copy()
    for _ in range((len(x) - 1).bit_length()):
        mid = (left + right) // 2
        inside = (a[mid] * ri - b[mid]) > z
        right = np.where(inside, mid, right)
        left = np.where(inside, left, mid + 1)
    assert np.array_equal(left, right)
    j = np.sort(left, axis=1)
    gap = ri - r[j]
    assert gap.min() > 0
    m = y[j[:, 0]].copy()
    for d in range(1, k - 1):
        m += y[j[:, d]] * (j[:, d] != j[:, d - 1])
    c = gap[:, -1]
    v = (1 + D[ii]) / c
    assert v.min() > 1 - 1.0e-12 and m.max() < 1
    u = 1 - m
    h = -np.log(m) / u

    # Each term is the expectation of exp(m W) 1{W<=h} under Erlang W.
    def f(shape):
        return (v / (v - m)) ** shape * gammainc(shape, (v - m) * h)

    if k == 2:
        gain = f(1) - 1
    elif k == 4:
        h1, h2 = (1 - c[:, None] / gap[:, :2]).T
        e1 = (h1 + h2) / 3
        e2 = h1 * h2 / 3
        gain = (1 - e1) * f(1) + (e1 - e2) * f(2) + e2 * f(3) - 1
    else:
        raise ValueError(k)
    assert gain.min() > -2e-8, gain.min()
    return mp, total * gain.mean(), total * gain.std(ddof=1) / np.sqrt(n), total


def run(src, dest, n=16384):
    start = time.perf_counter()
    with dest.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            ["row", "support", "k", "mpfr", "gain", "se", "last_mass", "exact_two"]
        )
        for j, (p, q) in enumerate(scores(src)):
            ids = [np.argpartition(-a, 49)[:50] for a in (p, q)]
            ix = np.union1d(*ids)
            a, b = [
                np.where(np.isin(ix, v), orig[ix], 0.0) for v, orig in zip(ids, [p, q])
            ]
            for scale, u, v in [("50", a / a.sum(), b / b.sum()), ("full", p, q)]:
                for k in (2, 4):
                    g = np.random.default_rng([120946, j, int(scale == "full"), k])
                    result = calc(u, v, k, g, n)
                    exact = (
                        sum(u[i] * gain_two(u, v, i) for i in np.flatnonzero(u > 0))
                        if k == 2 and scale == "50"
                        else None
                    )
                    if exact is not None:
                        assert abs(exact - result[1]) <= 7 * result[2] + 1e-11
                    w.writerow([j, scale, k, *result, exact])
            if j % 30 == 0:
                print(j, round(time.perf_counter() - start, 2), flush=True)
                f.flush()
    data = np.genfromtxt(dest, names=True, delimiter=",", encoding="utf-8", dtype='i8,U8,i8,f8,f8,f8,f8,f8')
    for scale in ("50", "full"):
        for k in (2, 4):
            d = data[(data["support"] == scale) & (data["k"] == k)]
            print(
                scale,
                k,
                len(d),
                "mpfr",
                d["mpfr"].mean(),
                "gain",
                d["gain"].mean(),
                "se",
                np.linalg.norm(d["se"]) / len(d),
            )


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:3]))
