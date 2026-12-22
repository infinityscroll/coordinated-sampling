"""Batched, iid *with-replacement* proposals with a shared first clock.

This is the finite-vocabulary coupling of Liu et al., arXiv:2609.21858,
Algorithms 6 and 7. Only the first clock per token is needed by the target.
The repeat arrivals are simulated conditionally on those clocks. A single
draft distribution and a target draw are covered. No equivalence of the
repeat clocks across several different draft distributions is assumed.
"""

from __future__ import annotations

import torch
from torch import Tensor


def check_weights(weights: Tensor) -> None:
    """Use at application boundaries. The data check synchronizes the device."""
    if (
        weights.ndim < 1
        or not weights.shape[-1]
        or weights.dtype not in (torch.float32, torch.float64)
    ):
        raise ValueError(
            "expected nonempty floating weights (..., vocab) in float32/64"
        )
    if not (
        torch.all(torch.isfinite(weights))
        and torch.all(weights >= 0)
        and torch.all(torch.any(weights > 0, dim=-1))
    ):
        raise ValueError(
            "expected finite nonnegative weights with nonempty support in each row"
        )


def _exp(q: Tensor, shape, gen):
    return q.new_empty(shape).exponential_(generator=gen)


@torch.no_grad()
def target(p: Tensor, first: Tensor) -> Tensor:
    """One target label per row using only its weights and the first clocks."""
    if p.shape != first.shape:
        raise ValueError("vocabularies and batches must match")
    return (p / first).argmax(dim=-1)


def _race(q: Tensor, first: Tensor, k: int):
    """Times and labels of the first min(k,V) discoveries on each row."""
    return torch.topk(
        first / q, min(k, q.shape[-1]), dim=-1, largest=False, sorted=True
    )


@torch.no_grad()
def merge(q: Tensor, first: Tensor, gaps: Tensor, marks: Tensor) -> Tensor:
    """Deterministic transform for independent Exp(1), Exp(1), U[0,1) inputs.

    Last dimensions V, V, k-1, k-1, respectively. Require finite, nonnegative
    weights on a compatible scale (probabilities are ideal), positive clocks
    and a common device and dtype, float32 or float64. The caller validates
    inputs. Generated columns are in arrival order and preserve multiplicity.
    """
    k = gaps.size(-1) + 1
    if (
        first.shape != q.shape
        or gaps.shape != marks.shape
        or gaps.shape[:-1] != q.shape[:-1]
    ):
        raise ValueError("noise tensors and weight tensor have different shapes")
    if k == 1:
        return (q / first).argmax(dim=-1, keepdim=True)
    t, label = _race(q, first, k)
    d = t.shape[-1]
    mass = q.gather(-1, label).cumsum(-1)
    zero = t[..., :1].new_zeros(t[..., :1].shape)
    # Each discovery increases the instantaneous repeat rate. After the
    # last positive label all remaining discovery times are infinite.
    increments = (t[..., 1:] - t[..., :-1]) * mass[..., :-1]
    # inf-inf can only follow an infinite increment, so it must not
    # contaminate the prefix scan. No missing discovery can enter the list.
    increments = increments.masked_fill(t[..., 1:] == torch.inf, torch.inf)
    arrivals = torch.cat([zero, increments.cumsum(-1), gaps.cumsum(-1)], dim=-1)
    order = torch.topk(arrivals, k, dim=-1, largest=False, sorted=True).indices
    repeats = order >= d
    # A repeat can draw only from previously discovered labels. Use a
    # uniform point on that prefix of the cumulative proposal mass.
    stop = (~repeats).long().cumsum(-1) - 1
    which = (order - d).clamp_min_(0)
    x = mass.gather(-1, stop) * marks.gather(-1, which)
    rank = torch.searchsorted(mass, x)
    rank = torch.minimum(rank, stop)
    return label.gather(-1, torch.where(repeats, rank, order))


@torch.no_grad()
def draw(q: Tensor, k: int, *, generator=None) -> tuple[Tensor, Tensor]:
    """Return ordered draft labels and first clocks for a later target call.

    Call check_weights once when needed. For unnormalized, extreme or
    low-precision logits, convert to well-scaled float64 probabilities first.
    """
    if k < 1:
        raise ValueError("k must be positive")
    first = _exp(q, q.shape, generator)
    shape = (*q.shape[:-1], k - 1)
    return merge(
        q,
        first,
        _exp(q, shape, generator),
        q.new_empty(shape).uniform_(generator=generator),
    ), first


@torch.no_grad()
def dense(q: Tensor, k: int, *, generator=None) -> tuple[Tensor, Tensor]:
    """Direct generation of all k clocks per vocabulary item, then top-k.

    A single tensor of exponentials with in-place accumulation along its
    penultimate axis is used. The first clocks are copied for the target.
    """
    if k < 1:
        raise ValueError("k must be positive")
    a = _exp(q, (*q.shape[:-1], k, q.shape[-1]), generator)
    first = a[..., 0, :].clone()
    a.cumsum_(-2).div_(q.unsqueeze(-2))
    order = torch.topk(a.flatten(-2), k, dim=-1, largest=False, sorted=True).indices
    return order.remainder(q.shape[-1]), first


@torch.no_grad()
def compact(q: Tensor, k: int, *, generator=None) -> tuple[Tensor, Tensor]:
    """Competitive baseline. First k distinct labels suffice, then a k² race.

    The j-th smallest first arrival can have at most k-j+1 clocks in
    the answer. Rectangular padding saves Python loops and variable shapes.
    """
    if k < 1:
        raise ValueError("k must be positive")
    first = _exp(q, q.shape, generator)
    t, label = _race(q, first, k)
    d = t.shape[-1]
    extra = _exp(q, (*q.shape[:-1], k - 1, d), generator)
    extra.cumsum_(-2).div_(q.gather(-1, label).unsqueeze(-2)).add_(t.unsqueeze(-2))
    all_times = torch.cat([t, extra.flatten(-2)], dim=-1)
    order = torch.topk(all_times, k, dim=-1, largest=False, sorted=True).indices
    return label.gather(-1, order.remainder(d)), first
