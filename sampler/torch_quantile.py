"""CPU PyTorch entry point. Torch owns random generation and the first race.

Use 'counts' for unordered marks in a multiplicity tree and 'draw' for an
ordered independent list. Call clocks.check_weights before passing untrusted
weights. Accelerators are intentionally excluded from this SciPy reference.
"""

import numpy as np
import torch
from quantile import gamma_time


@torch.no_grad()
def from_clocks(q, first, k):
    if (
        q.shape != first.shape
        or q.dtype != first.dtype
        or q.ndim == 0
        or q.device.type != "cpu"
        or first.device.type != "cpu"
        or q.dtype not in (torch.float32, torch.float64)
        or k < 1
    ):
        raise ValueError("need positive k and compatible float32/64 CPU tensors")
    w = min(k, q.shape[-1])
    initial, label = torch.topk(first / q, w, dim=-1, largest=False, sorted=True)
    if k == 1:
        return label
    # Only the earliest k labels can enter the final k arrivals.
    e = first.gather(-1, label).numpy()
    q0 = q.gather(-1, label).numpy()
    tail = gamma_time(np.arange(2, k + 1)[:, None], e[..., None, :])
    np.divide(tail, q0[..., None, :], out=tail, where=q0[..., None, :] > 0.0)
    tail = np.where(q0[..., None, :] > 0.0, tail, np.inf)
    t0 = np.divide(
        e,
        q0,
        out=np.full_like(e, np.inf, dtype=np.float64),
        where=q0 > 0.0,
        dtype=np.float64,
    )
    t = np.concatenate([t0, tail.reshape(*e.shape[:-1], -1)], axis=-1)
    ids = np.argpartition(t, k - 1, axis=-1)[..., :k]
    idx = torch.from_numpy(ids % w)
    return label.gather(-1, idx)


@torch.no_grad()
def counts(q, k, *, generator=None):
    first = torch.empty_like(q).exponential_(generator=generator)
    return from_clocks(q, first, k), first


@torch.no_grad()
def draw(q, k, *, generator=None):
    # Apply independent uniform permutations. Avoid ties from
    # sorting random floating-point keys. Draw indices independently by row.
    z, e = counts(q, k, generator=generator)
    # randperm produces exact permutations without float-key collisions.
    if k > 1:
        r = z.reshape(-1, k)
        a = torch.stack([torch.randperm(k, generator=generator) for _ in range(len(r))])
        z = r.gather(-1, a).reshape(z.shape)
    return z, e
