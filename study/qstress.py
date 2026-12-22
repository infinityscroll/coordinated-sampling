"""Stress all apparent tail ordering violations against a different grid.

Recomputes only rows with negative gaps exceeding a fixed tolerance, plus
independent direct-convolution quadrature for the most extreme cases.
"""

import argparse
from pathlib import Path
import sys
import numpy as np
from panel import digest
from quant_eval import tails
from rounds import width

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
from quantile_checks import conditional


def main():
    import hashlib

    ap = argparse.ArgumentParser()
    ap.add_argument("source", type=Path)
    ap.add_argument("poisson", type=Path)
    ap.add_argument("gamma", type=Path)
    ap.add_argument("other", type=Path)
    ap.add_argument("dest", type=Path)
    args = ap.parse_args()
    assert hashlib.sha256(args.source.read_bytes()).hexdigest() == digest
    data = np.load(args.source, allow_pickle=False)
    xx = data["weights"]
    cols = data["columns"]
    ref = np.load(args.poisson, allow_pickle=False)[:, :, 1, :10]
    test = np.load(args.gamma, allow_pickle=False)
    initial = np.load(args.other, allow_pickle=False)
    print(
        "max absolute residual two grids, per tail",
        np.abs(test - initial).max(axis=(0, 1)),
        flush=True,
    )
    gap = np.min(test - ref, axis=-1)
    hard = gap < -5e-12
    print(hard.sum(), "rows with a tail residual below -5e-12", flush=True)
    if hard.any():
        updated = tails(xx[hard], cols[hard], n=120, shift=False)
        print(
            "lowest new gap",
            np.min(updated - ref[hard]),
            "max change",
            np.max(abs(updated - test[hard])),
            flush=True,
        )
        test[hard] = updated
    np.save(args.dest, test, allow_pickle=False)
    print(
        "remaining residuals larger than 1e-10",
        np.sum(test < ref - 1.0e-10),
        flush=True,
    )
    for j in np.argsort(gap.ravel())[:3]:
        ix = np.unravel_index(j, gap.shape)
        p, q = xx[ix]
        i = cols[ix]
        direct = conditional(p, q, i, 4, eps=1.0e-10)
        print(
            *ix,
            "direct",
            direct,
            "gaps",
            direct - width(ref[ix], 4),
            "error",
            direct - width(test[ix], 4),
            flush=True,
        )
        assert np.min(direct - width(ref[ix], 4)) > -1e-10
        assert np.max(abs(direct - width(test[ix], 4))) < 2e-7
    print("stress checks passed")


if __name__ == "__main__":
    main()
