"""Compare three transitions without conflating labels of replayed methods."""

from pathlib import Path
import sys, json, csv
import numpy as np
from rounds import kernels, costs, backwards, summary, SETS


def run(path, ref, out):
    a = np.load(path, allow_pickle=False)
    b = np.load(ref, allow_pickle=False)
    assert a.shape == (344, 128, 10) and b.shape == (344, 128, 2, 36)
    results = {}
    with out.with_suffix(".csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["width", "depth", "dataset", "prompt", "gls", "mpfr", "gamma"])
        for k, d in [(4, 4), (2, 4), (4, 1), (4, 2)]:
            start = 0
            values = []
            for j, x in enumerate((b[:, :, 0], b[:, :, 1], a)):
                mat = kernels(x, k)
                y = costs(mat, d)
                assert np.max(np.abs(y - backwards(mat, d))) < 1e-9
                values.append(y)
            for tag, n in SETS:
                for j in range(n):
                    w.writerow([k, d, tag, j, *[v[start + j] for v in values]])
                start += n
            for j, label in enumerate(("gls", "mpfr")):
                r = summary(values[j], values[-1])
                r = json.loads(
                    json.dumps(r)
                    .replace('"mpfr"', '"gamma"')
                    .replace('"gls"', '"' + label + '"')
                )
                print(
                    k,
                    d,
                    label,
                    round(r[label], 5),
                    round(r["gamma"], 5),
                    round(r["pct"], 6),
                    np.round(r["bootstrap_pct"], 6),
                    np.round(r["range"], 6),
                )
                results[f"{k}-{d}-{label}"] = r
        out.with_suffix(".json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
