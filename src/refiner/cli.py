"""Train and inspect candidate-local ranking corrections."""

import argparse
import json
from pathlib import Path

import torch

from .data import demo, movielens
from .pipeline import adapt, evaluate, predict, pretrain


def main():
    parser = argparse.ArgumentParser(description="Refiner ranking on CPU")
    sub = parser.add_subparsers(dest="command", required=True)
    synth = sub.add_parser("demo", help="Create artificial ranking requests")
    synth.add_argument("root", type=Path)
    synth.add_argument("--seed", type=int, default=2026)
    ml = sub.add_parser("movielens", help="Convert a local MovieLens 10M directory")
    ml.add_argument("source", type=Path)
    ml.add_argument("root", type=Path)
    ml.add_argument("--limit", type=int)
    ml.add_argument("--seed", type=int, default=2026)
    fit = sub.add_parser("pretrain", help="Fit the SASRec-style ranker")
    fit.add_argument("data", type=Path)
    fit.add_argument("config", type=Path)
    fit.add_argument("output", type=Path)
    tune = sub.add_parser(
        "adapt", help="Train a small correction head and optional LoRA matrices"
    )
    tune.add_argument("data", type=Path)
    tune.add_argument("base", type=Path)
    tune.add_argument("output", type=Path)
    for flag in ("steps", "queries", "rank"):
        tune.add_argument("--" + flag, type=int)
    tune.add_argument("--alpha", type=float)
    tune.add_argument(
        "--direct", action="store_true", default=None, help="Per-step direct BCE ablation"
    )
    score = sub.add_parser("evaluate", help="Compute metrics at every step")
    score.add_argument("data", type=Path)
    score.add_argument("--split", choices=("test", "valid"), default="test")
    pred = sub.add_parser("predict", help="Rank JSONL requests with score trajectories")
    for cmd in (score, pred):
        cmd.add_argument("base", type=Path)
        cmd.add_argument("adapter", type=Path)
        cmd.add_argument(
            "--cached", action="store_true", help="Reuse enhanced attention keys and values"
        )
    pred.add_argument("requests", type=Path)
    pred.add_argument("--task", help="Sort by this task, defaulting to the first")
    args = vars(parser.parse_args())
    cmd = args.pop("command")
    torch.set_num_threads(1)
    if cmd == "predict":
        for ranking in predict(**args):
            print(json.dumps(ranking, ensure_ascii=False, allow_nan=False))
    else:
        actions = {
            "demo": demo,
            "movielens": movielens,
            "pretrain": pretrain,
            "adapt": adapt,
            "evaluate": evaluate,
        }
        print(json.dumps(actions[cmd](**args), allow_nan=False))


if __name__ == "__main__":
    main()
