"""Recompute published table entries from the public numeric records only."""

from pathlib import Path
import csv
import json
import math
import statistics
from collections import defaultdict

ROOT = Path(__file__).resolve().parents[1] / "results"


def read(name):
    with (ROOT / name).open(newline="") as f:
        return list(csv.DictReader(f))


def average(rows, name):
    return statistics.fmean(float(r[name]) for r in rows)


def check_speech():
    rows = read("speech.csv")
    assert len(rows) == 792
    for support in ("full", "50"):
        for k in (2, 4):
            subset = [r for r in rows if r["support"] == support and int(r["k"]) == k]
            assert [int(r["row"]) for r in subset] == list(range(198))
            for r in subset:
                lo, x, hi = [float(r[t]) for t in ("hybrid_lo", "gamma", "hybrid_hi")]
                assert lo - 1e-12 <= x <= hi + 1e-12
                assert float(r["gls"]) <= float(r["mpfr"]) + 1e-10
                assert float(r["central"]) + 1e-7 >= x
            m = [
                average(subset, key)
                for key in ("gls", "mpfr", "gamma", "central", "hybrid_lo", "hybrid_hi")
            ]
            frac = (m[2] - m[1]) / (m[3] - m[1])
            print(
                "Whisper, %s, k=%d." % (support, k),
                *(round(x * 100, 5) for x in m),
                "gap closed",
                round(frac, 4),
            )
            if (support, k) == ("full", 4):
                assert abs(m[2] - 0.919042015) < 1e-8 and abs(frac - 0.30690595) < 1e-7
    distinct = read("speech-distinct.csv")
    assert len(distinct) == 198
    print("Distinct, different law", round(100 * average(distinct, "distinct"), 5))


def check_path(bootstrap=False):
    data = read("cost44.csv")
    assert len(data) == 344 * 4
    expected = json.loads((ROOT / "cost44.json").read_text())
    for k, d in [(4, 4), (2, 4), (4, 1), (4, 2)]:
        paths = [r for r in data if (int(r["width"]), int(r["depth"])) == (k, d)]
        assert len(paths) == 344
        for key in ("gls", "mpfr"):
            entry = expected[f"{k}-{d}-{key}"]
            means = []
            for tag, n in [("HumanEval", 164), ("GSM8K", 100), ("MT-Bench", 80)]:
                group = [r for r in paths if r["dataset"] == tag]
                assert [int(r["prompt"]) for r in group] == list(range(n))
                pair = [average(group, name) for name in (key, "gamma")]
                assert (
                    abs(pair[0] - entry["sets"][tag][key]) < 1e-10
                    and abs(pair[1] - entry["sets"][tag]["gamma"]) < 1e-10
                )
                means.append(pair)
            x, y = map(statistics.fmean, zip(*means))
            count = sum(float(r[key]) > float(r["gamma"]) for r in paths)
            saving = 100 * (1 - y / x)
            assert count == 344 and abs(saving - entry["pct"]) < 1e-10
            print(
                f"Qwen {k}x{d} {key} {x:.6f} to {y:.6f}, {saving:.6f}% fewer calls, {count} paths lower"
            )
            if bootstrap:
                import numpy as np
                from rounds import summary

                series = [
                    np.array([float(r[t]) for r in paths]) for t in (key, "gamma")
                ]
                out = summary(*series)
                np.testing.assert_allclose(
                    out["bootstrap_pct"], entry["bootstrap_pct"], atol=1e-9, rtol=0
                )


def check_time():
    for table, names in [
        ("native_timing.csv", ("poisson", "counts", "draw")),
        ("quantile_timing.csv", ("dense", "dense_last", "compact", "counts", "draw")),
    ]:
        grouped = defaultdict(list)
        time = "ns" if table.startswith("native") else "ns_per_batch"
        for r in read(table):
            key = (
                "50" if r["support"] == "50" else "full",
                int(r.get("k", r.get("width"))),
                r["method"],
            )
            s = float(r[time]) / 1000
            assert math.isfinite(s) and s > 0
            grouped[key].append(s)
        assert len(grouped) == 10 * len(names) and all(
            len(t) == 198 for t in grouped.values()
        )
        print(table, "microseconds per three rows", *names)
        for v in ("50", "full"):
            for k in (4, 16):
                print(
                    v,
                    k,
                    *(
                        round(statistics.median(grouped[v, k, name]), 3)
                        for name in names
                    ),
                )


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--bootstrap",
        action="store_true",
        help="also rerun paired intervals, requiring NumPy",
    )
    args = ap.parse_args()
    if not __debug__:
        raise RuntimeError("run without -O")
    check_speech()
    check_path(args.bootstrap)
    check_time()
