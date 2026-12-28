import pytest
import torch
import torch.nn.functional as F

from refiner import Ranker, Refiner, Settings, Shape, base_loss, refinement_loss
from refiner.masking import history_queries, visibility
from refiner.model import Trace

torch.set_num_threads(1)


def example(**kwargs):
    torch.manual_seed(4)
    base = Ranker(Shape(20, 8, tasks=2, width=16, heads=2, layers=2, length=5))
    model = Refiner(base, Settings(**kwargs))
    # Exercise nonzero adapters and corrections, not just the identity initialization.
    with torch.no_grad():
        model.head.weight.normal_(std=0.07)
        for group in model.adapters:
            for module in group.values():
                module.up.weight.normal_(std=0.05)
    h = torch.tensor([[[2, 2], [3, 3], [4, 4]], [[8, 3], [0, 0], [0, 0]]])
    c = torch.tensor([[[5, 2], [6, 3], [7, 2]], [[5, 4], [9, 5], [0, 0]]])
    return model, h, c


def test_figure_one_access_matrix():
    # A context token and three events replace the four history slots.
    history = torch.ones(1, 3, dtype=torch.bool)
    two = torch.ones(1, 2, dtype=torch.bool)
    expected = [
        "100000000000",
        "110000000000",
        "111000000000",
        "111100000000",
        "111110000000",
        "111101000000",
        "111100100000",
        "111100110000",
        "111110111000",
        "111101110100",
        "111110111010",
        "111101110101",
    ]
    observed = visibility(history, two, two, 2)[0]
    assert ["".join(map(str, row)) for row in observed.int().tolist()] == expected


def test_history_queries_are_valid_suffixes():
    x = torch.arange(12).view(3, 4, 1)
    valid = torch.tensor([[True] * 4, [True, False, False, False], [False] * 4])
    q, mask = history_queries(x, valid, 2)
    assert q[:, :, 0].tolist() == [[2, 3], [4, 0], [0, 0]]
    assert mask.tolist() == [[True, True], [True, False], [False, False]]
    assert history_queries(x, valid, 0)[0].shape == (3, 0, 1)


def test_pretraining_bce_and_freeze():
    m, h, c = example()
    base = Ranker(m.base.cfg)
    y = torch.tensor([[[1, 0], [0, 0], [1, 1]], [[1, 0], [0, 0], [-1, -1]]])
    initial = base(h, c)
    loss = base_loss(initial, y)
    valid = initial.candidates
    torch.testing.assert_close(
        loss, F.binary_cross_entropy_with_logits(initial.logits[valid], y[valid].float())
    )
    loss.backward()
    assert base.items.weight.grad[2:].abs().sum() > 0
    model = Refiner(base)
    assert all(not p.requires_grad and p.grad is None for p in model.base.parameters())
    scores = model(h, c).scores
    torch.testing.assert_close(scores, initial.logits.sigmoid().expand_as(scores))


@pytest.mark.parametrize(
    "settings", [{}, {"queries": 0}, {"steps": 3, "rank": 0}, {"steps": 3, "direct": True}]
)
def test_candidate_independence_and_permutation(settings):
    m, h, c = example(**settings)
    m.eval()
    with torch.no_grad():
        scores = m(h, c).scores
        perm = [1, 2, 0]
        torch.testing.assert_close(
            m(h, c[:, perm]).scores, scores[:, :, perm], atol=2e-6, rtol=1e-5
        )
        torch.testing.assert_close(m(h, c[:, :1]).scores, scores[:, :, :1], atol=2e-6, rtol=1e-5)
        c[:, 1] = torch.tensor([17, 3])
        torch.testing.assert_close(m(h, c).scores[:, :, 0], scores[:, :, 0])


@pytest.mark.parametrize("queries", [0, 1, 3, 8])
def test_cached_step_replay_and_padding(queries):
    model, h, c = example(queries=queries, steps=4)
    with torch.inference_mode():
        dense = model(h, c)
        cached = model(h, c, cached=True)
        torch.testing.assert_close(dense.scores, cached.scores, rtol=1e-5, atol=2e-6)
        full = model(F.pad(h, (0, 0, 0, 2)), F.pad(c, (0, 0, 0, 2)), cached=True)
        torch.testing.assert_close(dense.scores, full.scores[:, :, :3], rtol=1e-5, atol=2e-6)
        assert torch.isfinite(full.scores).all()


def test_empty_history_and_causality():
    model, h, c = example()
    empty = h[:, :0]
    cold = model(empty, c).scores
    assert torch.isfinite(cold).all()
    torch.testing.assert_close(cold, model(torch.zeros_like(h), c).scores, atol=2e-6, rtol=1e-5)
    first = model.base(h, c)
    h[0, 2] = torch.tensor([13, 2])
    c[0, 1] = torch.tensor([9, 3])
    second = model.base(h, c)
    torch.testing.assert_close(first.states[0, :3], second.states[0, :3])


def test_cumulative_residual_and_full_gradient_graph():
    model, h, c = example(steps=3)
    out = model(h, c)
    torch.testing.assert_close(out.scores[1:], out.scores[0] + out.outputs.cumsum(0))
    before = {k: v.clone() for k, v in model.base.state_dict().items()}
    opt = torch.optim.AdamW(model.parameters(), lr=0.01)
    loss = refinement_loss(out, torch.ones_like(out.scores[0]))
    loss.backward()
    for p in model.adapters.parameters():
        assert torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
    assert all(p.grad is None for p in model.base.parameters())
    opt.step()
    for name, p in model.base.state_dict().items():
        assert torch.equal(p, before[name])


def test_sum_of_step_means_masks_padding_without_clipping():
    scores = torch.tensor([0.7, 99, 1.3, 88, 0.9, 77]).view(3, 1, 2, 1)
    trace = Trace(scores, scores.diff(dim=0), torch.tensor([[True, False]]), False)
    y = torch.tensor([[[1.0], [-1.0]]])
    assert refinement_loss(trace, y).item() == pytest.approx(0.3**2 + 0.1**2)
    trace.direct = True
    expected = sum(F.softplus(-v) for v in trace.outputs[:, 0, 0, 0])
    torch.testing.assert_close(refinement_loss(trace, y), expected)


def test_invalid_shapes_and_ids():
    model, h, c = example()
    with pytest.raises(ValueError):
        model(h, torch.zeros_like(c))
    with pytest.raises(ValueError):
        model(h, c, cached=True)
    with pytest.raises(ValueError):
        model(h.flip(1), c)
    with pytest.raises(ValueError):
        model(h, c + 50)
    with pytest.raises(ValueError):
        refinement_loss(model(h, c), torch.full((2, 3, 2), 2))
