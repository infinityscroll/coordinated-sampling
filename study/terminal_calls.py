"""Paired conditional integration for the separate last-slot variant."""

import ctypes as ct
from pathlib import Path
import sys, hashlib, csv, time
import numpy as np
from rounds import kernels, costs, backwards, SETS
from panel import digest

lib = ct.CDLL(str(Path(__file__).resolve().parents[1] / "src/terminal.so"))
f = lib.terminal
f.argtypes = [
    ct.c_int,
    ct.c_int,
    ct.c_void_p,
    ct.c_void_p,
    ct.c_int,
    ct.c_uint64,
    ct.c_void_p,
]
f.restype = ct.c_int


def evaluate(x, y, n, seed):
    x = np.require(x, dtype=np.float64, requirements=["C", "A"])
    y = np.require(y, dtype=np.int32, requirements=["C", "A"])
    if (
        x.shape[:-2] != y.shape
        or x.shape[-2] != 2
        or x.shape[-1] >= 2**30
        or y.size >= 2**31
        or not np.all(x >= 0)
        or np.max(abs(x.sum(-1) - 1)) > 1e-10
        or not 1 <= n < 2**31
    ):
        raise ValueError("input mismatch")
    dest = np.zeros((*y.shape, 2, 10))
    err = f(
        y.size, x.shape[-1], x.ctypes.data, y.ctypes.data, n, seed, dest.ctypes.data
    )
    if err:
        raise ValueError("invalid row", err)
    return dest


def check():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sampler"))
    from exact import mpfr
    from last import gain_two

    for j, (p, q) in enumerate(
        [
            ([1, 1], [9, 1]),
            ([1, 1], [0, 1]),
            ([1, 4, 2], [2, 1, 0]),
            ([1, 3, 0], [9, 1, 11]),
        ]
    ):
        a, b = [np.array(v) / sum(v) for v in [p, q]]
        for i in np.flatnonzero(a):
            m, g = evaluate(
                np.stack([a, b], axis=0), np.array(i), 150000, 1900 + 99 * j + int(i)
            )
            ex = np.concatenate(
                [np.array(mpfr(p, q, i, k)[1:], float) for k in (1, 2, 3, 4)]
            )
            assert np.max(abs(m - ex)) < 0.005, (p, q, i, m, ex)
            assert np.min(g - m) > -0.004
            assert abs(g[1] - m[1] - gain_two(a, b, i)) < 0.002
    print("small conditional tests passed", flush=True)


def run(src, dest, reps=12, n=96):
    check()
    z = np.load(src, allow_pickle=False)
    assert hashlib.sha256(src.read_bytes()).hexdigest() == digest
    x = z["weights"]
    y = z["columns"]
    summary = []
    start = time.perf_counter()
    with dest.open("w", newline="") as out:
        w = csv.writer(out)
        w.writerow(
            [
                "replicate",
                "samples_per_position",
                "dataset",
                "poisson",
                "last",
                "difference",
            ]
        )
        for b in range(reps):
            t = evaluate(x, y, n, 187713012 + b)
            vals = []
            for m in (0, 1):
                a = kernels(t[:, :, m, :], 4)
                v = costs(a, 4)
                assert np.max(np.abs(v - backwards(a, 4))) < 2e-9
                vals.append(v)
            means = []
            idx = 0
            for tag, r in SETS:
                p, g = [v[idx : idx + r].mean() for v in vals]
                means.append([p, g, p - g])
                w.writerow([b, n, tag, p, g, p - g])
                idx += r
            summary.append(np.mean(means, axis=0))
            out.flush()
            print(b, round(time.perf_counter() - start, 1), summary[-1], flush=True)
    print(
        "means",
        np.mean(summary, axis=0),
        "MC SE",
        np.std(summary, axis=0, ddof=1) / np.sqrt(reps),
    )


if __name__ == "__main__":
    if len(sys.argv) == 1:
        check()
    else:
        run(*map(Path, sys.argv[1:3]))
