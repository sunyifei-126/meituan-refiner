"""A SASRec-style ranking backbone and parameter-efficient Refiner rollout."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .masking import history_queries, visibility


@dataclass(frozen=True)
class Shape:
    items: int
    categories: int
    tasks: int = 1
    width: int = 32
    heads: int = 2
    layers: int = 2
    length: int = 24

    def __post_init__(self):
        if (
            any(type(v) is not int or v < 1 for v in vars(self).values())
            or self.width % self.heads
        ):
            raise ValueError("sizes must be positive and width divisible by heads")
        if min(self.items, self.categories) < 2:
            raise ValueError("reserve item and category rows 0 and 1 for PAD and UNK")


@dataclass(frozen=True)
class Settings:
    steps: int = 2
    queries: int = 2
    rank: int = 4
    alpha: float = 8.0
    direct: bool = False

    def __post_init__(self):
        if (
            any(type(v) is not int for v in [self.steps, self.queries, self.rank])
            or self.steps < 1
            or self.queries < 0
            or self.rank < 0
            or not 0 < self.alpha < float("inf")
        ):
            raise ValueError("invalid step, query, rank or scaling parameters")


class LowRank(nn.Module):
    def __init__(self, width, rank, alpha):
        super().__init__()
        self.down = nn.Linear(width, rank, bias=False)
        self.up = nn.Linear(rank, width, bias=False)
        nn.init.zeros_(self.up.weight)
        self.scale = alpha / rank

    def forward(self, x):
        return self.up(self.down(x)) * self.scale


class Block(nn.Module):
    def __init__(self, cfg: Shape):
        super().__init__()
        d = cfg.width
        self.heads = cfg.heads
        self.norm = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, d * 3)
        self.out = nn.Linear(d, d)
        self.ff = nn.Sequential(
            nn.LayerNorm(d), nn.Linear(d, d * 4), nn.GELU(), nn.Linear(d * 4, d)
        )

    def forward(self, x, allowed, delta=None, past=None):
        b, n, d = x.shape
        z = self.norm(x)
        q, k, v = self.qkv(z).chunk(3, -1)
        if delta is not None:
            q = q + delta["q"](z)
            v = v + delta["v"](z)

        def heads(a):
            return a.reshape(b, n, self.heads, d // self.heads).transpose(1, 2)

        q, k, v = heads(q), heads(k), heads(v)
        if past is not None:
            k = torch.cat([past[0], k], dim=2)
            v = torch.cat([past[1], v], dim=2)
        h = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed[:, None])
        x = x + self.out(h.transpose(1, 2).reshape(b, n, d))
        return x + self.ff(x), (k, v)


@dataclass
class Initial:
    tokens: Tensor
    states: Tensor
    logits: Tensor
    history: Tensor
    candidates: Tensor


class Ranker(nn.Module):
    """One feature pair [item, category] per history or candidate position."""

    def __init__(self, cfg: Shape):
        super().__init__()
        self.cfg = cfg
        d = cfg.width
        self.items = nn.Embedding(cfg.items, d, padding_idx=0)
        self.categories = nn.Embedding(cfg.categories, d, padding_idx=0)
        self.positions = nn.Embedding(cfg.length, d)
        self.context = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.candidate_type = nn.Parameter(torch.randn(d) * 0.02)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.layers))
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, cfg.tasks)

    def embed(self, x):
        return self.items(x[..., 0]) + self.categories(x[..., 1])

    def transform(self, tokens, allowed, adapters=None, cache=None):
        updated = []
        x = tokens
        for i, layer in enumerate(self.blocks):
            delta = adapters[i] if adapters else None
            past = cache[i] if cache else None
            x, kv = layer(x, allowed, delta, past)
            updated.append(kv)
        return self.norm(x), updated

    def forward(self, history: Tensor, candidates: Tensor) -> Initial:
        for x in (history, candidates):
            if x.ndim != 3 or x.shape[-1] != 2 or x.dtype != torch.long:
                raise ValueError("expected [batch, positions, 2] integer features")
            if (
                (x < 0).any()
                or (x[..., 0] >= self.cfg.items).any()
                or (x[..., 1] >= self.cfg.categories).any()
                or (x[..., 0].eq(0) != x[..., 1].eq(0)).any()
            ):
                raise ValueError("invalid feature ID or incomplete padding pair")
        b, t, _ = history.shape
        if not b or candidates.size(0) != b or t > self.cfg.length:
            raise ValueError("invalid batch size or history length")
        hv, cv = history[..., 0] != 0, candidates[..., 0] != 0
        if not cv.any(1).all() or (~hv[:, :-1] & hv[:, 1:]).any():
            raise ValueError("need right-padded history and at least one real candidate per row")
        prefix = self.embed(history) + self.positions(torch.arange(t, device=history.device))
        choices = self.embed(candidates) + self.candidate_type
        x = torch.cat([self.context.expand(b, -1, -1), prefix, choices], dim=1)
        states, _ = self.transform(x, visibility(hv, cv, hv[:, :0], 0))
        logits = self.head(states[:, 1 + t :])
        return Initial(x, states, logits, hv, cv)


@dataclass
class Trace:
    scores: Tensor  # [steps+1,B,K,tasks], first slice is the frozen sigmoid
    outputs: Tensor  # [steps,B,K,tasks], residuals or direct-mode logits
    valid: Tensor
    direct: bool


class Refiner(nn.Module):
    """Freeze a ranker and roll out candidate-local states with shared Q,V adapters."""

    def __init__(self, base: Ranker, settings: Settings | None = None):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.base.zero_grad(set_to_none=True)
        self.settings = s = settings or Settings()
        d = base.cfg.width
        self.adapters = nn.ModuleList()
        if s.rank:
            for _ in base.blocks:
                self.adapters.append(
                    nn.ModuleDict({key: LowRank(d, s.rank, s.alpha) for key in ("q", "v")})
                )
        self.head = nn.Linear(d, base.cfg.tasks)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, history: Tensor, candidates: Tensor, *, cached: bool = False) -> Trace:
        if cached and torch.is_grad_enabled():
            raise ValueError("use cached inference under torch.no_grad()")
        with torch.no_grad():
            initial = self.base(history, candidates)
            k = candidates.size(1)
            queries, query_mask = history_queries(
                initial.states[:, 1 : 1 + history.size(1)], initial.history, self.settings.queries
            )
            token = initial.states[:, -k:]
            prefix = torch.cat([initial.tokens, queries], 1)
            score = initial.logits.sigmoid()
        scores = [score]
        outputs = []
        cache = None
        for step in range(1, self.settings.steps + 1):
            allowed = visibility(initial.history, initial.candidates, query_mask, step)
            if cached and cache is not None:
                # Old rows cannot read new keys. Only K new queries need attention.
                hidden, cache = self.base.transform(token, allowed[:, -k:], self.adapters, cache)
            else:
                prefix = torch.cat([prefix, token], 1)
                hidden, kv = self.base.transform(prefix, allowed, self.adapters)
                if cached:
                    cache = kv
            token = hidden[:, -k:]
            value = self.head(token)
            score = value.sigmoid() if self.settings.direct else score + value
            scores.append(score)
            outputs.append(value)
        return Trace(
            torch.stack(scores), torch.stack(outputs), initial.candidates, self.settings.direct
        )


def base_loss(out: Initial, labels: Tensor) -> Tensor:
    check_labels(out.logits, labels, out.candidates)
    return F.binary_cross_entropy_with_logits(
        out.logits[out.candidates], labels[out.candidates].float()
    )


def check_labels(scores, labels, valid):
    if scores.shape != labels.shape or not ((labels[valid] == 0) | (labels[valid] == 1)).all():
        raise ValueError("expected binary labels [batch,candidates,tasks] on real candidates")


def refinement_loss(trace: Trace, labels: Tensor) -> Tensor:
    """Sum over steps, averaging each step over valid candidates and tasks."""
    check_labels(trace.scores[0], labels, trace.valid)
    y = labels[trace.valid].float()
    if trace.direct:
        logits = trace.outputs[:, trace.valid]
        losses = F.binary_cross_entropy_with_logits(logits, y.expand_as(logits), reduction="none")
    else:
        losses = (trace.scores[1:, trace.valid] - y).square()
    return losses.mean(dim=(1, 2)).sum()
