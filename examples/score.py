"""Verify the dense and cached rollouts on a checkpoint and print one trajectory."""

import argparse
from pathlib import Path

import torch

from refiner.pipeline import load


@torch.inference_mode()
def check(base, adapter):
    model, features, cfg = load(base, adapter)
    names = list(features.items)
    if len(names) < 2:
        raise ValueError("need at least two training items")
    h = torch.tensor([[features.encode(names[0])]])
    c = torch.tensor([[features.encode(x) for x in names[:4]]])
    dense = model(h, c)
    cached = model(h, c, cached=True)
    torch.testing.assert_close(dense.scores, cached.scores, rtol=1e-5, atol=2e-6)
    print(cfg["tasks"][0], names[0], dense.scores[:, 0, 0, 0].tolist())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("adapter", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    check(args.base, args.adapter)
