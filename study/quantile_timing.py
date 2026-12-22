"""Matched CPU timings with all methods under a second randomization."""

import sys, csv, time, random
from pathlib import Path
import torch
import numpy as np
from bench import dense, dense_last, compact, data, check_weights
from torch_quantile import draw, counts, from_clocks
from quantile import race


def test(g):
    for d in (1, 2, 7, 50, 2048):
        for k in (1, 2, 4, 8, 16, 32):
            for dtype in (torch.float32, torch.float64):
                x = torch.rand((12, d), generator=g, dtype=dtype)
                x[:, 1::2] = 0.0
                x = x / x.sum(-1, keepdim=True)
                z, e = draw(x, k, generator=g)
                assert torch.equal(z.sort().values, from_clocks(x, e, k).sort().values)
                h = race(x.numpy(), e.numpy(), k)
                assert np.array_equal(z.sort().values.numpy(), np.sort(h))
    print("720 count-vector comparisons passed", flush=True)


def compare(src, out):
    torch.set_num_threads(1)
    g = torch.Generator().manual_seed(400729)
    test(g)
    rng = random.Random(192280)
    logits = data(src)
    sizes = logits.isfinite().sum(-1)
    fns = [dense, dense_last, compact, counts, draw]
    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "support",
                "width",
                "pass",
                "batch",
                "repeats",
                "order",
                "method",
                "ns_per_batch",
            ]
        )
        for scale in ("50", "full"):
            batches = []
            for count in sizes.unique():
                a = logits[sizes == count]
                z = (
                    a[a.isfinite()].view(len(a), int(count))
                    if scale == "full"
                    else a.topk(50).values
                )
                q = z.softmax(-1)
                check_weights(q)
                assert torch.all(q > 0) and q.is_contiguous()
                batches.extend(q.split(3))
            for k in (2, 4, 8, 16, 32):
                times = {fn.__name__: [] for fn in fns}
                n = 6 if scale == "50" else 1
                for fn in fns:
                    for b in batches[:3]:
                        x, e = fn(b, k, generator=g)
                        assert x.shape == (3, k) and torch.all(
                            (x == (b / e).argmax(-1, keepdim=True)).any(-1)
                        )
                        del x, e
                for p in range(3):
                    for j, b in enumerate(batches):
                        order = list(fns)
                        rng.shuffle(order)
                        for i, fn in enumerate(order):
                            t = time.perf_counter_ns()
                            for _ in range(n):
                                fn(b, k, generator=g)
                            delta = (time.perf_counter_ns() - t) / n
                            w.writerow([b.shape[-1], k, p, j, n, i, fn.__name__, delta])
                            times[fn.__name__].append(delta)
                f.flush()
                m = [np.median(v) / 1000 for v in times.values()]
                print(
                    scale,
                    k,
                    "µs",
                    np.round(m, 2),
                    "dense / shuffled",
                    round(min(m[:2]) / m[-1], 2),
                    "compact / shuffled",
                    round(m[2] / m[-1], 3),
                    flush=True,
                )


if __name__ == "__main__":
    compare(*map(Path, sys.argv[1:3]))
