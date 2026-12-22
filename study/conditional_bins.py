"""Strong batch baseline after seeing the single-pair comparison.

Sequentially generate each multinomial by conditional binomial quantiles
with shared uniforms. The canonical order here is the public token ID.
A second comparator sorts by the sum of both sets of weights, which grants
access to the two inputs. Every run produces exact multinomial marginals
up to floating errors and numerical inverse-CDF implementation.
"""

import sys, csv, time
from pathlib import Path
import numpy as np
from scipy.stats import binom
from voice import scores
from variance import baseline
from histogram import histogram


def cases(src):
    for j, (p0, q0) in enumerate(scores(src)):
        a = np.sort(np.argsort(-q0)[:50])
        b = np.sort(np.argsort(-p0)[:50])
        q = q0[a] / q0[a].sum()
        for scale in (1.01, 1.1):
            p = q ** (1 / scale)
            yield str(scale), j, p / p.sum(), q
        u = np.union1d(a, b)
        p = np.where(np.isin(u, b), p0[u], 0.0)
        q = np.where(np.isin(u, a), q0[u], 0.0)
        yield "models", j, p / p.sum(), q / q.sum()


def draw(w, k, u):
    rem = np.cumsum(w[::-1])[::-1]
    z = np.divide(w, rem, out=np.zeros_like(w), where=rem > 0)
    pending = np.full(len(u), k, dtype=np.int64)
    y = np.zeros(u.shape, np.int64)
    for i in np.flatnonzero(w):
        if z[i] == 1.0:
            y[:, i] = pending
            pending[:] = 0
            break
        a = binom.ppf(u[:, i], pending, z[i])
        if not (np.isfinite(a).all() and np.all((a >= 0) & (a <= pending))):
            raise ArithmeticError("invalid binomial quantile")
        y[:, i] = a
        pending -= y[:, i]
        if not np.any(pending):
            break
    assert (pending == 0).all()
    return y


def run(src, out, r=256, ks=(16, 256, 4096, 65536)):
    started = time.perf_counter()
    rng = np.random.default_rng(9096151)
    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "family",
                "row",
                "k",
                "reps",
                "method",
                "risk",
                "se",
                "dispersion",
                "expected_dispersion",
                "seconds",
            ]
        )
        for family, j, p, q in cases(src):
            b = baseline(p, q)
            for k in ks:
                u = rng.random((r, len(q)))
                for method in ["id", "combined", "gamma"]:
                    order = (
                        np.argsort(-(p + q))
                        if method == "combined"
                        else np.arange(len(p))
                    )
                    call = draw if method != "gamma" else histogram
                    z = u[:, order].copy()
                    a = p[order]
                    d = q[order]
                    t = time.perf_counter()
                    n1 = call(a, k, z)
                    n2 = call(d, k, z)
                    elapsed = time.perf_counter() - t
                    x = n1 - k * a
                    y = n2 - k * d
                    err = np.sum((x - y) ** 2, axis=1) / k
                    w.writerow(
                        [
                            family,
                            j,
                            k,
                            r,
                            method,
                            err.mean(),
                            err.std(ddof=1) / np.sqrt(r),
                            np.sum(x * x + y * y) / (r * k),
                            b["independent"],
                            elapsed,
                        ]
                    )
            if family == "models" and j % 10 == 0:
                f.flush()
                print(j, round(time.perf_counter() - started, 2), flush=True)
    summarize(out)


def summarize(out):
    z = np.genfromtxt(out, names=True, delimiter=",", dtype=None, encoding="utf-8")
    for family in ["1.01", "1.1", "models"]:
        for k in np.unique(z["k"]):
            a = z[(z["family"] == family) & (z["k"] == k)]
            y = []
            t = []
            m = []
            for method in ["id", "combined", "gamma"]:
                d = a[a["method"] == method]
                y.append(d["risk"].mean())
                t.append(d["seconds"].sum())
                m.append(d["dispersion"].mean() / d["expected_dispersion"].mean())
            print(
                family,
                k,
                len(d),
                "id/combined/gamma",
                np.round(y, 7),
                "factors",
                np.round(np.array(y[:2]) / y[-1], 3),
                "seconds",
                np.round(t, 3),
                "rel dispersion",
                np.round(m, 4),
            )
            assert len(d) == 198 and np.all(np.abs(np.array(m) - 1) < 0.05)


if __name__ == "__main__":
    if sys.argv[1] == "--summarize":
        summarize(Path(sys.argv[2]))
    else:
        run(*map(Path, sys.argv[1:3]))
