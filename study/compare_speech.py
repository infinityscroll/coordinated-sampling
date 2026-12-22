"""Independent widths, the best centralized iid coupling and scale of the gains."""

import sys, csv
from pathlib import Path
import numpy as np
from voice import scores, all_tokens
from scipy.integrate import quad


def oracle(p, q, k):
    # A prefix suffices because x^k is a supremum of its affine tangents.
    ids = np.flatnonzero(q)
    s = ids[np.argsort(p[ids] / q[ids])]
    return 1 - max(0.0, (q[s].cumsum() ** k - p[s].cumsum()).max())


def get(path):
    with path.open() as f:
        return {
            (int(r["row"]), r["support"], int(r["k"])): r for r in csv.DictReader(f)
        }


def run(src, dst):
    last = get(dst / "terminal_speech.csv")
    quant = get(dst / "qspeech40.csv")
    first = get(dst / "qspeech12.csv")
    assert len(last) == len(quant) == len(first) == 792
    table = {}
    with (dst / "speech.csv").open("w", newline="") as out:
        w = csv.writer(out)
        w.writerow(
            [
                "row",
                "support",
                "k",
                "gls",
                "mpfr",
                "last",
                "gamma",
                "central",
                "guarantee",
                "hybrid_lo",
                "hybrid_hi",
                "quadrature_change",
            ]
        )
        for j, (p, q) in enumerate(scores(src)):

            def top(x):
                z = np.zeros_like(x)
                a = np.argpartition(-x, 49)[:50]
                z[a] = x[a]
                return z / z.sum()

            for support, a, b in [("full", p, q), ("50", top(p), top(q))]:
                for k in (2, 4):
                    key = j, support, k
                    z = quant[key]
                    if support == "full":
                        m = float(last[key]["mpfr"])
                        if k == 2:
                            g = a @ all_tokens(a, b, k)[0]
                        else:
                            if j == 0:
                                with (dst / "speech-iid.csv").open() as f:
                                    prev = list(csv.DictReader(f))
                            g = float(prev[j]["gls"])
                            assert abs(m - float(prev[j]["mpfr"])) < 1e-10
                    else:
                        g, m = map(float, [z["gls"], z["mpfr"]])
                    c = float(z["gamma_mid"])
                    e = m + float(last[key]["gain"])
                    best = oracle(a, b, k)
                    delta = 1 - best
                    bound = quad(
                        lambda t: 1 - (1 - 1 / (1 + delta + (k - 1) * t)) ** k, delta, 1
                    )[0]
                    assert bound <= m + 1.0e-10 and m <= best + 1.0e-10
                    lo, hi = float(z["gamma_lo"]), float(z["gamma_hi"])
                    first_gap = c - float(first[key]["gamma_mid"])
                    v = [g, m, e, c, best, bound, lo, hi, first_gap]
                    table.setdefault((support, k), []).append(v)
                    w.writerow([*key, *v])
    for tag, v in table.items():
        a = np.array(v)
        print(
            tag,
            "means",
            a.mean(axis=0),
            "max |change|",
            np.max(np.abs(a[:, -1])),
            "central minus gamma min",
            (a[:, 4] - a[:, 3]).min(),
            "gap closed fraction",
            (a[:, 3] - a[:, 1]).mean() / (a[:, 4] - a[:, 1]).mean(),
        )


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
