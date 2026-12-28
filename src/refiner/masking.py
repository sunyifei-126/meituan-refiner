"""Candidate isolation and history-query extraction for Refiner, Figure 1."""

import torch
from torch import Tensor


def history_queries(states: Tensor, valid: Tensor, count: int) -> tuple[Tensor, Tensor]:
    """Gather the last valid states in chronological order, right padding short histories."""
    if count < 0:
        raise ValueError("negative query count")
    b, t, d = states.shape
    n = min(t, count)
    lengths = valid.sum(1, keepdim=True)
    offset = torch.arange(n, device=states.device)[None, :]
    idx = (lengths - n).clamp_min(0) + offset
    mask = idx < lengths
    selected = states.gather(1, idx[..., None].expand(b, n, d))
    return selected * mask.unsqueeze(-1), mask


def visibility(history: Tensor, candidates: Tensor, queries: Tensor, steps: int) -> Tensor:
    """Return [B,N,N] with True at visible keys. Column 0 is a context token.

    Invalid query rows still see context, so softmax always has a finite denominator.
    Invalid keys never participate. Token order is context, history, candidates,
    history queries and then one block of K tokens per reasoning step.
    """
    if steps < 0 or (steps == 0 and queries.size(1)):
        raise ValueError("history queries belong to refinement steps only")
    b, k = candidates.shape
    device = history.device
    first = 1 + history.size(1)
    hq = first + k
    start = hq + queries.size(1)
    n = start + steps * k
    mask = torch.zeros(n, n, dtype=torch.bool, device=device)
    mask[:first, :first] = torch.ones(first, first, dtype=torch.bool, device=device).tril()
    mask[first:, :first] = True
    eye = torch.eye(k, dtype=torch.bool, device=device)
    mask[first:hq, first:hq] = eye
    mask[hq:start, hq:start] = torch.ones(
        start - hq, start - hq, dtype=torch.bool, device=device
    ).tril()
    for r in range(steps):
        row = slice(start + r * k, start + (r + 1) * k)
        mask[row, first:hq] = eye
        mask[row, hq:start] = True
        mask[row, start : start + (r + 1) * k] = eye.repeat(1, r + 1)
    keys = torch.cat(
        [
            torch.ones(b, 1, dtype=torch.bool, device=device),
            history,
            candidates,
            queries,
            candidates.repeat(1, steps),
        ],
        dim=1,
    )
    return mask.unsqueeze(0) & keys[:, None, :]
