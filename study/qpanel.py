"""Replay the third coupling on every retained target token."""

from pathlib import Path
import sys, time, hashlib
import numpy as np
from panel import digest
from numeric import width
from quant_eval import tails


def run(src, prior, dest, n, shift):
    assert hashlib.sha256(src.read_bytes()).hexdigest() == digest
    z = np.load(src, allow_pickle=False)
    x = z["weights"]
    y = z["columns"]
    assert x.shape == (344, 128, 2, 101) and np.array_equal(
        z["indices"], np.arange(344)
    )
    mat = np.load(prior, allow_pickle=False)[..., 1, :10]
    t = time.perf_counter()
    g = []
    for j in range(0, 344, 8):
        g.append(tails(x[j : j + 8], y[j : j + 8], n=n, shift=shift))
        if not (j % 64):
            print(j, round(time.perf_counter() - t, 2), flush=True)
    out = np.concatenate(g)
    print(
        "seconds",
        time.perf_counter() - t,
        "shape",
        out.shape,
        "range",
        out.min(),
        out.max(),
    )
    for k in range(1, 5):
        diff = width(out - mat, k)
        print(
            k,
            "min",
            np.min(diff, axis=(0, 1)),
            "max",
            np.max(diff, axis=(0, 1)),
            "count < -1e-7",
            (diff < -1e-7).sum(axis=(0, 1)),
        )
    np.save(dest, out, allow_pickle=False)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:4]), int(sys.argv[4]), bool(int(sys.argv[5])))
