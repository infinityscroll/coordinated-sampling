"""Compare native lazy heaps with explicit SciPy order and a Python event loop."""

import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sampler"))
from quantile import race as expanded
import native


def test():
    g = np.random.default_rng(1701192)
    n = 0
    for size in (1, 2, 5, 21, 50, 200):
        for k in (1, 2, 4, 8, 16, 32):
            for rep in range(8):
                q = g.random((95, size)) ** (1 + rep / 2)
                q[:, 2::5] = 0
                q /= q.sum(-1, keepdims=True)
                e = g.exponential(size=q.shape)
                extra = g.exponential(size=(len(q), k - 1))
                actual = native.race(q, e, k)
                ref = expanded(q, e, k)
                assert np.array_equal(actual, ref)
                y = native.race(q, e, k, extra)
                t = np.divide(e, q, out=np.full_like(e, np.inf), where=q > 0.0)
                rows = np.arange(len(q))
                for j in range(k):
                    mark = t.argmin(-1)
                    assert np.array_equal(y[:, j], mark)
                    if j < k - 1:
                        t[rows, mark] += extra[:, j] / q[rows, mark]
                n += len(q)
    print("paired full-order checks, both laws", n, flush=True)
    for val in [np.array([0.0, 0.0]), np.array([1.0, -1.0]), np.array([np.nan, 1.0])]:
        try:
            native.race(val, np.ones(2), 3)
        except ValueError:
            continue
        raise AssertionError("malformed input accepted")
    print("bad row checks passed")


if __name__ == "__main__":
    test()
