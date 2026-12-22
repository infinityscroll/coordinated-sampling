"""Risk of comparing two multinomial frequency vectors on the same vocabulary."""

import csv, sys, time
from pathlib import Path
import numpy as np
from voice import scores

base = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(base / "sampler"))
from histogram import histogram


def rows(src):
    if src is None:
        g = np.random.default_rng(129250)
        z = g.standard_normal((32, 2, 80)) * 2
        samples = np.exp(z)
        inp = samples / samples.sum(-1, keepdims=True)
    else:
        inp = scores(src)
    for index, (target, draft) in enumerate(inp):
        a = np.argsort(-draft)[:50]
        b = np.argsort(-target)[:50]
        ix = np.union1d(a, b)
        q = draft[a] / sum(draft[a])
        for temp in (1.01, 1.1):
            p = q ** (1 / temp)
            yield str(temp), index, p / p.sum(), q
        p = np.where(np.isin(ix, b), target[ix], 0.0)
        q = np.where(np.isin(ix, a), draft[ix], 0.0)
        yield "models", index, p / p.sum(), q / q.sum()


def baseline(p, q):
    norm = np.sum((p - q) ** 2)
    a, b = np.sqrt(p), np.sqrt(q)
    diff = np.diag(a - b) - np.outer(p, a) + np.outer(q, b)
    # Shared Gumbels one pair at a time. Conditional hit formula at k=1.
    mask = p * q > 0
    common = np.sum(
        1.0 / np.maximum(p[None, :] / p[mask, None], q[None, :] / q[mask, None]).sum(-1)
    )
    return {
        "independent": 2.0 - p @ p - q @ q,
        "paired": 2 * (1.0 - common) - norm,
        "maximal_pair": np.abs(p - q).sum() - norm,
        "limit": np.sum(diff**2),
    }


def evaluate(src, dst, repeats=512, seed=832889):
    with open(dst, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "perturbation",
                "row",
                "support",
                "k",
                "repeats",
                "independent",
                "paired",
                "maximal_pair",
                "limit",
                "risk",
                "se",
                "p_var",
                "q_var",
                "moves",
            ]
        )
        start = time.perf_counter()
        for job, j, p, q in rows(src):
            b = baseline(p, q)
            for k in (16, 256, 4096, 65536):
                g = np.random.default_rng(
                    [seed, j, k, {"1.01": 0, "1.1": 1, "models": 2}[job]]
                )
                u = g.random((repeats, len(p)))
                a = {}
                d = {}
                x = histogram(p, k, u, diagnostics=a) - k * p
                y = histogram(q, k, u, diagnostics=d) - k * q
                err = np.sum((x - y) ** 2, axis=1) / k
                pvar = np.mean(np.sum(x * x, axis=1)) / k
                qvar = np.mean(np.sum(y * y, axis=1)) / k
                w.writerow(
                    [
                        job,
                        j,
                        len(q),
                        k,
                        repeats,
                        *b.values(),
                        err.mean(),
                        err.std(ddof=1) / np.sqrt(repeats),
                        pvar,
                        qvar,
                        0.5 * np.mean(a["moves"] + d["moves"]),
                    ]
                )
            if j % 20 == 0 and job == "models":
                print(j, round(time.perf_counter() - start, 1), flush=True)
                f.flush()


def reduce(path):
    data = np.genfromtxt(path, names=True, delimiter=",", dtype=None, encoding="utf-8")
    for job in ("1.01", "1.1", "models"):
        for k in (16, 256, 4096, 65536):
            a = data[(data["perturbation"] == job) & (data["k"] == k)]
            mean = lambda name: np.mean(a[name])
            risk = mean("risk")
            se = np.linalg.norm(a["se"]) / len(a)
            margin = (mean("p_var") + mean("q_var")) / mean("independent") - 1
            print(
                job,
                k,
                len(a),
                "risk",
                round(risk, 7),
                "se",
                round(se, 7),
                "factors",
                *[
                    round(mean(t) / risk, 3)
                    for t in ("independent", "paired", "maximal_pair")
                ],
                "limit factor",
                round(mean("maximal_pair") / mean("limit"), 3),
                "dispersion relative",
                round(margin, 5),
                "exchanges",
                round(mean("moves"), 4),
            )
            assert abs(margin) < 0.05


if __name__ == "__main__":
    dst = Path(sys.argv[1])
    if len(sys.argv) > 2 and sys.argv[2] == "--summarize":
        reduce(dst)
    else:
        src = Path(sys.argv[2]) if len(sys.argv) > 2 else None
        evaluate(src, dst)
        reduce(dst)
