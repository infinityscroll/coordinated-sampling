"""Native compact baseline and one-quantile competitor with identical RNG."""

import time, random, csv, sys
from pathlib import Path
import numpy as np
from voice import scores

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sampler"))
import native


def measure(src, out):
    data = [q[q > 0] for p, q in scores(src)]
    py = random.Random(12344)
    rng = np.random.default_rng(1827921)
    with out.open("w", newline="") as file:
        w = csv.writer(file)
        w.writerow(["support", "k", "pass", "batch", "repeat", "order", "method", "ns"])
        for full in (False, True):
            q = []
            for d in sorted(set(map(len, data))):
                r = np.stack([v for v in data if len(v) == d], axis=0)
                if not full:
                    r = -np.sort(-r)[:, :50]
                    r /= r.sum(-1, keepdims=True)
                q += list(np.split(np.ascontiguousarray(r), len(r) // 3))
            assert len(q) == 66
            fns = [native.poisson, native.counts, native.draw]
            for k in (2, 4, 8, 16, 32):
                n = 1 if full else 15
                ns = {fn.__name__: [] for fn in fns}
                for fn in fns:
                    for j in range(3):
                        b = q[j]
                        x, e = fn(b, k, rng)
                        assert x.shape == (3, k)
                        assert np.all(
                            (x == np.argmax(b / e, axis=1)[:, None]).any(axis=-1)
                        )
                for epoch in range(3):
                    for j, b in enumerate(q):
                        order = list(fns)
                        py.shuffle(order)
                        for i, fn in enumerate(order):
                            s = time.perf_counter_ns()
                            for _ in range(n):
                                fn(b, k, rng)
                            dur = (time.perf_counter_ns() - s) / n
                            w.writerow(
                                [b.shape[1], k, epoch, j, n, i, fn.__name__, dur]
                            )
                            ns[fn.__name__].append(dur)
                file.flush()
                m = np.array([np.median(a) for a in ns.values()]) / 1e3
                print(
                    "full" if full else "50",
                    k,
                    "poisson/counts/shuffled µs",
                    m.round(3),
                    "ratio",
                    np.round(m[1:] / m[0], 3),
                    flush=True,
                )


if __name__ == "__main__":
    measure(*map(Path, sys.argv[1:3]))
