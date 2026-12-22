"""Input handling and comparison against exhaustive centralized verification."""

from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "study"))
from on_your_data import probabilities, compare
from exact import optimum


def main():
    rng = np.random.default_rng(1544)
    for weights in ([0.3, 0.7, 0], [1, 1, 1], [0, 1, 0]):
        w = np.array(weights, dtype=float)
        logits = np.full(w.shape, -np.inf)
        np.log(w, out=logits, where=w > 0)
        np.testing.assert_allclose(probabilities(logits, True, 0), w / w.sum())
    assert np.array_equal(probabilities([1, 1, 1], False, 2), [0.5, 0.5, 0])
    for x, flag in [
        ([-np.inf, -np.inf], True),
        ([np.inf, 0], True),
        ([np.nan, 1], False),
        ([-1, 2], False),
    ]:
        try:
            probabilities(x, flag, 0)
        except ValueError:
            continue
        raise AssertionError("invalid input accepted")
    n = 0
    for _ in range(12):
        d = int(rng.integers(2, 9))
        a, b = rng.integers(0, 10, size=(2, d))
        a[0] += 1
        b[-1] += 1
        p, q = probabilities(a, False, 0), probabilities(b, False, 0)
        for k in range(1, 5):
            m = compare(p, q, k, order=80)
            exact = float(optimum(a.tolist(), b.tolist(), k, replace=True))
            assert abs(m["central"] - exact) < 1.0e-12
            assert m["active_rows"] <= m["poisson"] + 1.0e-11
            assert m["poisson"] <= m["quantile"] + 2.0e-7
            assert m["quantile"] <= m["central"] + 2.0e-7
            assert abs(m["group_high"] - m["group_low"]) < 1.0e-12
            n += 1
    print(n, "input comparisons and exhaustive central cuts passed")


if __name__ == "__main__":
    main()
