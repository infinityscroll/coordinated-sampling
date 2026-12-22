"""Evaluate speculative hit rates on paired next-token scores kept on your computer."""

from __future__ import annotations
import argparse
import csv
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from numeric import all_tokens
from quant_eval import hit_bounds
from compare_speech import oracle


def probabilities(row, logits, top):
    row = np.asarray(row, dtype=float)
    if row.ndim != 1 or not len(row):
        raise ValueError("Expected a nonempty vector")
    if logits:
        if not np.isfinite(np.max(row)):
            raise ValueError(
                "Each logit row requires a finite maximum. Only -inf masks are allowed."
            )
        row = np.exp(row - row.max())
    if np.any(row < 0) or not np.isfinite(row.sum()) or row.sum() <= 0:
        raise ValueError("Invalid weight vector")
    if top and top < len(row):
        # Break exact ties in increasing column order.
        ids = np.argsort(-row, kind="stable")[top:]
        row = row.copy()
        row[ids] = 0
    return row / row.sum()


def compare(p, q, k, keep=192, step=1.5e-5, order=40):
    a, b = all_tokens(p, q, k)
    x = float(p @ a)
    y = float(p @ b)
    z = oracle(p, q, k)
    # For small vocabularies turn off grouping and the tail approximation.
    step = 0.0 if np.sum(q > 0) <= keep else step
    lo, mid, hi, points = hit_bounds(p, q, keep=keep, step=step, n=order, shift=True)
    alt = hit_bounds(p, q, keep=keep, step=step, n=max(12, order // 2), shift=False)[1]
    gamma = mid[k - 1]
    return dict(
        active_rows=x,
        poisson=y,
        quantile=gamma,
        central=z,
        quantile_minus_poisson=gamma - y,
        group_low=lo[k - 1],
        group_high=hi[k - 1],
        grid_difference=abs(gamma - alt[k - 1]),
        locations=points,
    )


def inputs(path):
    if path is None:
        return (
            np.array([[0.5, 0.5], [1.0, 0.0], [0.2, 0.8], [0.5, 0.5]]),
            np.array([[0.9, 0.1], [0.0, 1.0], [0.2, 0.8], [1.0, 0.0]]),
            False,
        )
    with np.load(path, allow_pickle=False) as f:
        if "p_logits" in f and "q_logits" in f:
            return f["p_logits"], f["q_logits"], True
        return f["p"], f["q"], False


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "file",
        nargs="?",
        type=Path,
        help="npz with paired arrays p,q or p_logits,q_logits of shape [rows,vocabulary]",
    )
    ap.add_argument(
        "-k", type=int, default=4, choices=range(1, 5), help="number of iid proposals"
    )
    ap.add_argument(
        "--draft-top",
        type=int,
        default=0,
        help="trim and renormalize q only (0 keeps all)",
    )
    ap.add_argument(
        "--order", type=int, default=40, help="Gauss points per panel, 12 through 256"
    )
    ap.add_argument(
        "--keep",
        type=int,
        default=192,
        help="use quantile clocks for this many largest q entries",
    )
    ap.add_argument(
        "--step",
        type=float,
        default=1.5e-5,
        help="maximum mass of a ratio group, 0 for exact grouping",
    )
    ap.add_argument(
        "--out",
        type=Path,
        help="new CSV for per-row statistics, no token IDs or weights",
    )
    args = ap.parse_args()
    if (
        args.draft_top < 0
        or args.keep < 1
        or not 0 <= args.step <= 1
        or not 12 <= args.order <= 256
    ):
        ap.error("invalid support or integration settings")
    x, y, logits = inputs(args.file)
    if x.shape != y.shape or x.ndim != 2 or not min(x.shape):
        ap.error("supply two matching 2D arrays with nonzero dimensions")
    records = []
    for i, (a, b) in enumerate(zip(x, y, strict=True)):
        p = probabilities(a, logits, 0)
        q = probabilities(b, logits, args.draft_top)
        records.append(compare(p, q, args.k, args.keep, args.step, args.order))
    if args.out:
        with args.out.open("x", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["row", *records[0]])
            w.writeheader()
            for i, r in enumerate(records):
                w.writerow(dict(row=i, **r))
    print("One-step results for", len(x), "paired rows at width", args.k)
    print("Means, except the largest grid discrepancy. Probabilities are on [0,1].")
    for key in records[0]:
        if key == "locations":
            continue
        vals = np.array([r[key] for r in records])
        v = max(vals) if key == "grid_difference" else np.mean(vals)
        print(f"{key:<28} {v: .9f}")
    print(
        "Grouping and tail bounds exclude quadrature error. The grid discrepancy is a diagnostic."
    )
    print(
        "A hit does not measure wall time. Preserve the original target draw on a miss."
    )


if __name__ == "__main__":
    main()
