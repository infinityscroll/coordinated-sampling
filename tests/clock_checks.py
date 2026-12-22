"""Independent oracle, law checks and edge cases for the proposal generators."""

import itertools
from pathlib import Path
import sys

import numpy as np
import torch

base = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(base / "sampler"), str(base / "src")]
from clocks import merge, draw, compact, dense, check_weights, target
from exact import mpfr


def mapped(n, d, k, seed):
    # Start with actual labelled unit-rate clocks. Invert the change of
    # measure for their repeat times. Reconstruct the exact same ordered
    # proposals *without* exposing the label sequence to the sampler.
    rng = np.random.default_rng(seed)
    q = rng.exponential(1.0, (n, d)) ** 3
    mask = rng.random((n, d)) < rng.random((n, 1))
    mask[:, 0] = False
    q[mask] = 0.0
    q /= q.sum(-1, keepdims=True)
    exp = rng.exponential(1.0, (n, k, d))
    gaps = np.empty((n, k - 1))
    marks = np.empty_like(gaps)
    pred = np.empty((n, k), int)
    for b in range(n):
        row = q[b]
        valid = [i for i in range(d) if row[i] > 0.0]
        first = exp[b, 0]
        times = {i: first[i] / row[i] for i in valid}
        seq = sorted(
            (float(z / row[i]), i, j)
            for i in valid
            for j, z in enumerate(exp[b, :, i].cumsum())
        )
        pred[b] = [i for _, i, _ in seq[:k]]
        repeat = [(t, i) for t, i, j in seq if j > 0][: k - 1]
        epoch = 0.0
        for j, (t, i) in enumerate(repeat):
            r = sum(row[l] * max(0.0, t - times[l]) for l in valid)
            live = sorted((times[l], l) for l in valid if times[l] < t)
            x = (sum(row[l] for s, l in live if s < times[i]) + 0.5 * row[i]) / sum(
                row[l] for _, l in live
            )
            marks[b, j] = x
            gaps[b, j] = r - epoch
            epoch = r
    assert np.all(gaps > 0)
    labels = merge(*map(torch.from_numpy, [q, exp[:, 0], gaps, marks]))
    assert np.array_equal(labels.numpy(), pred)
    return n


def loop(q, f, gaps, marks):
    # Direct incremental simulation. After each discovery, start a race
    # between time to next discovery and the remaining repeat hazard.
    j = 0
    t = 0.0
    w = 0.0
    order = []
    result = []
    r = 0
    discoveries = sorted((f[i] / v, i) for i, v in enumerate(q) if v)
    budget = gaps[0] if len(gaps) else np.inf
    while len(result) <= len(gaps):
        until, who = discoveries[j] if j < len(discoveries) else (np.inf, None)
        if not w or (until - t) * w < budget:
            budget -= (until - t) * w
            t = until
            order.append(who)
            w += q[who]
            j += 1
        else:
            t += budget / w
            u = marks[r] * w
            for who in order:
                u -= q[who]
                if u <= 0:
                    break
            r += 1
            if r < len(gaps):
                budget = gaps[r]
        result.append(who)
    return result


def direct(seed=31028):
    rng = np.random.default_rng(seed)
    n = 0
    for d, k in [(1, 1), (1, 32), (2, 8), (4, 8), (7, 4), (50, 16), (100, 64)]:
        shape = (2, 173)
        q = rng.random((*shape, d)) ** 5
        q[..., 1::3] = 0
        q /= q.sum(-1, keepdims=True)
        xs = [
            q,
            rng.exponential(1.0, q.shape),
            rng.exponential(1.0, (*shape, k - 1)),
            rng.random((*shape, k - 1)),
        ]
        actual = merge(*map(torch.from_numpy, xs))
        for ij in np.ndindex(shape):
            want = loop(*(x[ij] for x in xs))
            assert want == actual[ij].tolist()
            n += 1
    return n


def check_law(sampler, seed, p0, q0, k, n=131072):
    g = torch.Generator().manual_seed(seed)
    d = len(p0)
    p, q = [torch.tensor(a, dtype=torch.double) for a in [p0, q0]]
    p /= p.sum()
    q /= q.sum()
    a, f = sampler(q.expand(n, -1), k, generator=g)
    y = target(p.expand(n, -1), f)
    # Compare every ordered tuple, including collisions, and joint target
    # and multiplicity probabilities to exact integrals. Bound the worst
    # absolute deviation in units of binomial standard error with floor 1/n.
    index = (a * (d ** torch.arange(k))).sum(-1)
    counts = torch.bincount(index, minlength=d**k).numpy()
    want = np.array(
        [
            np.prod([float(q[i]) for i in w])
            for w in itertools.product(range(d), repeat=k)
        ]
    )

    def check(est, ref):
        assert np.max(np.abs(est[ref == 0]), initial=0) == 0
        z = np.abs(est - n * ref) / np.sqrt(np.maximum(1.0, n * ref * (1 - ref)))
        assert z.max() < 6.5, z.max()
        return float(z.max())

    score = check(counts, want)
    for i in range(d):
        if p[i] == 0:
            assert not (y == i).any()
            continue
        counts = (a[y == i] == i).sum(-1)
        observed = np.array([(counts >= r).sum().item() for r in range(k + 1)])
        probs = float(p[i]) * np.array(mpfr(p0, q0, i, k), float)
        score = max(score, check(observed, probs))
    return score


def supports():
    for t in [torch.float32, torch.float64]:
        for method in [draw, dense, compact]:
            for k in (1, 2, 4, 8, 32):
                for a in [
                    [1.0],
                    [0.0, 0.0, 0.5],
                    [0.3, 0.7, 0.0],
                    [1.0e-32, 1.0, 1.0e-31],
                ]:
                    x = torch.tensor(a, dtype=t)
                    check_weights(x)
                    labels, r = method(x, k)
                    assert labels.size() == (k,) and r.shape == x.shape
                    assert torch.all(x[labels] > 0)
                    assert labels[0] == target(x, r)
                    y, r = method(x.repeat(3, 2, 1), k)
                    assert y.size() == (3, 2, k)
                    assert torch.equal(y[..., 0], target(x.repeat(3, 2, 1), r))
    for x in [[], [0.0, 0.0], [1.0, -1.0], [1.0, float("nan")], [1.0, float("inf")]]:
        try:
            check_weights(torch.tensor(x))
        except ValueError:
            continue
        raise AssertionError("bad weights accepted")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    torch.set_num_threads(1)
    torch.manual_seed(118612)
    supports()
    print("independent incremental cases", direct())
    print(
        "inverted dense path cases",
        sum(
            mapped(160, d, k, 4201 + 190 * d + 7 * k)
            for d in (1, 2, 4, 12, 37)
            for k in (1, 2, 4, 8, 16, 32)
        ),
    )
    cases = [
        ([3, 2, 5], [1, 6, 3], 4),
        ([2, 8, 0], [5, 0, 5], 3),
        ([1, 4], [9, 1], 6),
        ([31, 8, 1], [1, 19, 20], 2),
        ([1, 3, 2], [1, 3, 2], 4),
    ]
    for ix, method in enumerate((draw, compact, dense)):
        print(
            method.__name__,
            "max binomial deviations",
            [
                round(check_law(method, 22044 + 100 * ix + i, *row), 3)
                for i, row in enumerate(cases)
            ],
        )
    print("all checks passed")
