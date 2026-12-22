"""Time proposal generation on stored Whisper scores or a synthetic control."""

from pathlib import Path
import argparse, csv, hashlib, json, platform, random, statistics, sys, time
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sampler"))
from clocks import draw, dense, compact, check_weights


@torch.no_grad()
def dense_last(q, k, *, generator):
    # The same algorithm with an alternative memory layout.
    a = q.new_empty((*q.shape, k)).exponential_(generator=generator)
    f = a[..., 0].contiguous()
    a.cumsum_(-1).div_(q.unsqueeze(-1))
    order = torch.topk(a.flatten(-2), k, dim=-1, largest=False, sorted=True).indices
    return torch.div(order, k, rounding_mode="floor"), f


def data(path):
    if path is None:
        g = torch.Generator().manual_seed(80356)
        return torch.randn(198, 50171, generator=g) * 3
    assert (
        hashlib.sha256(path.read_bytes()).hexdigest()
        == "43fee5b16652fe8b76147ea2b336d103b15ef33a3b3a57b59be5157c44b16fbb"
    )
    z = torch.tensor(np.load(path, allow_pickle=False)["q_logits"])
    return z


def run(path, out, passes):
    torch.set_num_threads(1)
    logits = data(path)
    meta = {
        "data": "synthetic" if path is None else "Whisper tiny.en",
        "device": "CPU",
        "machine": platform.machine(),
        "os": platform.system(),
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "intraop": torch.get_num_threads(),
        "dtype": str(logits.dtype),
        "passes": passes,
        "shape": list(logits.shape),
    }
    print(meta, flush=True)
    g = torch.Generator().manual_seed(918123)
    rng = random.Random(902141)
    out.mkdir(exist_ok=True, parents=True)
    (out / "benchmark.json").write_text(json.dumps(meta, indent=2) + "\n")
    methods = [dense, dense_last, compact, draw]
    names = [m.__name__ for m in methods]
    with (out / "timing.csv").open("w", newline="") as rec:
        w = csv.writer(rec)
        w.writerow(
            [
                "support",
                "width",
                "pass",
                "batch",
                "repeats",
                "order",
                "method",
                "ns_per_batch",
            ]
        )
        for v in (50, "full"):
            sizes = logits.isfinite().sum(-1)
            batches = []
            for count in sizes.unique():
                group = logits[sizes == count]
                r = (
                    group[group.isfinite()].view(len(group), int(count))
                    if v == "full"
                    else group.topk(50, dim=-1, sorted=True).values
                )
                q = torch.softmax(r, dim=-1)
                check_weights(q)
                assert (q > 0).all() and q.is_contiguous() and q.size(0) % 3 == 0
                batches.extend(q.split(3))
            assert len(batches) == 66
            for k in (2, 4, 8, 16, 32):
                ns = {m: [] for m in names}
                for fn in methods:
                    for _ in range(3):
                        x, e = fn(batches[0], k, generator=g)
                        assert x.shape == (3, k) and e.shape == batches[0].shape
                        assert torch.equal(x[:, 0], (batches[0] / e).argmax(dim=-1))
                        del x, e
                n = 15 if v == 50 else 1
                for b in range(passes):
                    for j, weights in enumerate(batches):
                        order = list(methods)
                        rng.shuffle(order)
                        for i, fn in enumerate(order):
                            t = time.perf_counter_ns()
                            for _ in range(n):
                                fn(weights, k, generator=g)
                            delta = (time.perf_counter_ns() - t) / n
                            w.writerow(
                                [weights.shape[1], k, b, j, n, i, fn.__name__, delta]
                            )
                            ns[fn.__name__].append(delta)
                rec.flush()
                med = {m: statistics.median(nums) for m, nums in ns.items()}
                ref = min(names[:2], key=med.get)
                ratios = np.array(ns[ref]) / ns["draw"]
                print(
                    v,
                    k,
                    "batch µs",
                    *[round(med[m] / 1000, 2) for m in names],
                    "factor",
                    round(med[ref] / med["draw"], 2),
                    "paired",
                    np.round(np.percentile(ratios, [10, 50, 90]), 2),
                    "vs compact",
                    round(med["compact"] / med["draw"], 3),
                    flush=True,
                )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path)
    ap.add_argument("--data", type=Path)
    ap.add_argument("--passes", type=int, default=3)
    args = ap.parse_args()
    run(args.data, args.output, args.passes)
