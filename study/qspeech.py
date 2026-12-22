"""First-hit profiles, including numerical and tail checks."""

import csv, sys, time
from pathlib import Path
import numpy as np
from voice import scores, all_tokens
from quant_eval import hit_bounds


def measure(src, dest, keep, step, n, shift):
    start = time.perf_counter()
    rows = []
    with open(dest, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "row",
                "support",
                "k",
                "gamma_lo",
                "gamma_mid",
                "gamma_hi",
                "gls",
                "mpfr",
                "evaluations",
            ]
        )
        for j, (p, q) in enumerate(scores(src)):
            ids = []
            for a in (p, q):
                ids.append(np.argpartition(-a, 49)[:50])
            ix = np.union1d(*ids)
            a, b = [
                np.where(np.isin(ix, v), orig[ix], 0.0) for v, orig in zip(ids, [p, q])
            ]
            for support, u, v in [("50", a / a.sum(), b / b.sum()), ("full", p, q)]:
                lo, mid, hi, c = hit_bounds(
                    u,
                    v,
                    keep=keep,
                    step=step if support == "full" else 0,
                    n=n,
                    shift=shift,
                )
                for k in [2, 4]:
                    if support == "50":
                        g, m = all_tokens(u, v, k)
                        ga, ma = u @ g, u @ m
                    else:
                        ga = ma = None
                    w.writerow(
                        [j, support, k, lo[k - 1], mid[k - 1], hi[k - 1], ga, ma, c]
                    )
                rows.append([*lo, *mid, *hi])
            if j % 16 == 0:
                f.flush()
                print(j, round(time.perf_counter() - start, 2), c, flush=True)
    x = np.array(rows).reshape(-1, 2, 3, 4)
    print("seconds", time.perf_counter() - start, "averages", x.mean(0))


if __name__ == "__main__":
    measure(
        *map(Path, sys.argv[1:3]),
        int(sys.argv[3]),
        float(sys.argv[4]),
        int(sys.argv[5]),
        bool(int(sys.argv[6])),
    )
