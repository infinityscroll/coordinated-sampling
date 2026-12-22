from pathlib import Path
import sys
import numpy as np
from scipy.special import gammaincc

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sampler"))
from quantile import race
from histogram import histogram, boundary


def run():
    rng = np.random.default_rng(576756)
    total = 0
    for d in (1, 2, 5, 17, 50):
        for k in (1, 2, 4, 8, 15, 32, 65, 127):
            p = np.exp(-rng.exponential(5.0, size=(105, d)))
            p[:, 1::4] = 0.0
            p /= p.sum(-1, keepdims=True)
            u = rng.random(p.shape)
            h = histogram(p, k, u)
            z = race(p, -np.log(u), k)
            g = np.array([np.bincount(y, minlength=d) for y in z])
            assert np.array_equal(h, g)
            total += len(u)
    print("fully expanded race matches", total, flush=True)
    for k in (16, 256, 4096, 65536, 10**6, 10**8, 10**10):
        p = rng.exponential(size=(512, 50)) ** 5
        p /= p.sum(-1, keepdims=True)
        u = rng.random(p.shape)
        a = {}
        h = histogram(p, k, u, diagnostics=a)
        # Use the direct CDF at a separating time instead of Gamma quantiles.
        before = boundary(p, h, u).max(-1)
        after = boundary(p, h + 1, u).min(-1)
        assert np.all(before < after)
        x = p * ((before + after) / 2)[:, None]
        assert np.all((h <= 0) | (gammaincc(h, x) <= u)) and np.all(
            gammaincc(h + 1, x) > u
        )
        assert np.all(h.sum(-1) == k)
        print(
            k,
            len(h),
            "CDFs valid, exchanges mean/max",
            np.mean(a["moves"]),
            np.max(a["moves"]),
            flush=True,
        )


if __name__ == "__main__":
    run()
