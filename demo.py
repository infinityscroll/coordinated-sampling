"""Draw from two different distributions with the same first clocks."""
import numpy as np
from sampler.quantile import sample, target

rng = np.random.default_rng(20261222)
draft = np.array([0.90, 0.10])
p = np.array([0.50, 0.50])
k = 4
copies = 0
n = 0
for batch in range(32):
    proposals, clocks = sample(np.broadcast_to(draft, (2048, 2)), k, rng)
    chosen = target(p, clocks)
    hits = (proposals == chosen[:, None]).any(axis=1)
    copies += int(hits.sum())
    n += len(chosen)
print(f"{copies} / {n} hits ({copies/n:.3%}), analytic probability 82.974%")
print("For generation, emit chosen on every row, including misses.")
