"""Cross-check all compiled kernels on synthetic distributions. No model files."""

from pathlib import Path
import sys
import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root / d) for d in ("src", "study")]
import exact, numeric, quant_eval
from rounds import kernels, costs, backwards
from quantile_checks import conditional


def check():
    rng = np.random.default_rng(210020)
    checks = 0
    largest = 0.0
    cases = [
        ([1, 1], [9, 1]),
        ([2, 1, 1], [4, 2, 2]),
        ([4, 1, 0], [0, 0, 2]),
        ([0, 4, 2], [1, 1, 0]),
        ([1], [1]),
        ([7, 6, 1, 2, 3, 1], [1, 3, 3, 7, 3, 3]),
        ([1, 3, 17, 0, 4, 0], [9, 4, 1, 3, 7, 1]),
    ]
    for _ in range(10):
        d = int(rng.integers(2, 7))
        u = rng.integers(0, 9, size=(2, d))
        u[:, 0] += 1
        cases.append(u.tolist())
    for row, (a, b) in enumerate(cases):
        p, q = [np.asarray(x, float) / sum(x) for x in (a, b)]
        ids = np.flatnonzero(p)
        inputs = np.broadcast_to(np.stack([p, q]), (len(ids), 2, len(p)))
        vals = numeric.tails(inputs, ids)
        four = numeric.distinct4(p, q)
        np.testing.assert_allclose(
            four, numeric.distinct4(p, q, direct=True), atol=2e-11, rtol=0
        )
        quant = quant_eval.tails(inputs, ids, n=256)
        assert np.min(quant - vals[:, 1, :10]) >= -3e-7
        lo, mid, hi, _ = quant_eval.hit_bounds(p, q, keep=len(p), step=0, n=256)
        np.testing.assert_allclose(lo, mid, atol=1e-14, rtol=0)
        np.testing.assert_allclose(hi, mid, atol=1e-14, rtol=0)
        np.testing.assert_allclose(
            p[ids] @ quant[:, [0, 1, 3, 6]], mid, atol=3e-7, rtol=0
        )
        assert mid[-1] <= float(exact.optimum(a, b, 4, replace=True)) + 3e-7
        widths = (1, 2, 3, 4, 8) if row < 5 else (1, 2, 3, 4)
        for w in widths:
            means = np.array(numeric.all_tokens(p, q, w))
            for j, i in enumerate(ids):
                ref = np.array(
                    [f(a, b, i, w)[1:] for f in (exact.gls, exact.mpfr)], float
                )
                observed = numeric.width(vals[j], w)
                diff = max(
                    np.max(abs(ref - observed)), np.max(abs(ref[:, 0] - means[:, i]))
                )
                largest = max(largest, diff)
                assert diff < 1e-11, (row, w, i, diff)
                if w == 4:
                    assert abs(float(exact.distinct(a, b, i, w)) - four[i]) < 1e-10
                    if row in (0, 3, 5) and i == ids[-1]:
                        direct = conditional(a, b, i, w)
                        np.testing.assert_allclose(
                            numeric.width(quant[j], w), direct, rtol=0, atol=2e-7
                        )
                checks += 2 * w
        for x in (vals[:, 0], vals[:, 1], quant):
            # Conditional kernels for the same four paths, of different lengths.
            paths = x[rng.integers(len(x), size=(4, 9))]
            for steps in (1, 3, 9):
                trans = kernels(paths[:, :steps], 4)
                for depth in (1, 2, 4):
                    f = costs(trans, depth)
                    bwd = backwards(trans, depth)
                    np.testing.assert_allclose(f, bwd, rtol=0, atol=3e-12)
                    assert (
                        np.min(f) >= np.ceil(steps / (depth + 1)) - 1e-12
                        and np.max(f) <= steps + 1e-12
                    )
    print(
        len(cases), "pairs,", checks, "rational tails, largest absolute error", largest
    )
    print(
        "all-token hits, distinct ranks, quantile bounds and two path recurrences passed"
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run with assertions enabled")
    check()
