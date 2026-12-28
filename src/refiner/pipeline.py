"""Reproducible two-stage fitting, per-step evaluation and inference."""

import hashlib
import json
import math
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from .data import Features, batches, examples, rows
from .metrics import report
from .model import Ranker, Refiner, Settings, Shape, base_loss, refinement_loss


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def validate(cfg):
    tasks = cfg["tasks"]
    if (
        not isinstance(tasks, list)
        or not tasks
        or len(tasks) != len(set(tasks))
        or any(not isinstance(t, str) or not t for t in tasks)
    ):
        raise ValueError("specify unique task names in label order")
    for key in ("batch", "epochs", "adapt_epochs"):
        n = cfg["train"][key]
        if type(n) is not int or n < 1:
            raise ValueError(f"{key} must be positive")
    for key in ("base_lr", "adapter_lr"):
        if not 0 < cfg["train"][key] < math.inf:
            raise ValueError("invalid learning rate")
    Settings(**cfg["refiner"])


def load_base(path):
    state = torch.load(path, weights_only=True, map_location="cpu")
    if state["version"] != 1:
        raise ValueError("unsupported base checkpoint")
    cfg = state["config"]
    f = Features(**state["features"])
    shape = Shape(len(f.items) + 2, len(f.groups) + 2, len(cfg["tasks"]), **cfg["model"])
    base = Ranker(shape)
    base.load_state_dict(state["weights"])
    return base.eval(), f, cfg, state["data"]


def load(base_path, adapter_path, *, expected_data=None):
    adapter = torch.load(adapter_path, weights_only=True, map_location="cpu")
    if adapter["version"] != 1 or adapter["base"] != digest(base_path):
        raise ValueError("adapter and base checkpoint do not match")
    base, features, cfg, fingerprint = load_base(base_path)
    if expected_data is not None and expected_data != fingerprint:
        raise ValueError("evaluation data differs from the checkpoint")
    model = Refiner(base, Settings(**adapter["settings"]))
    model.adapters.load_state_dict(adapter["updates"])
    model.head.load_state_dict(adapter["head"])
    return model.eval(), features, cfg


def stream(root, features, cfg, split, seed=None):
    source = examples(root, features, len(cfg["tasks"]), cfg["model"]["length"], split)
    return batches(source, cfg["train"]["batch"], seed)


def fit_stage(model, make_batches, epochs, lr, seed, save):
    """Select the earliest minimum of the held-out objective for each training stage."""
    adapting = isinstance(model, Refiner)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr)
    best = math.inf
    history = []
    for epoch in range(epochs):
        record = {"epoch": epoch + 1}
        for split in ("train", "valid"):
            training = split == "train"
            model.train(training)
            total, count = 0.0, 0
            for h, c, y, _ in make_batches(split, seed + epoch if training else None):
                with torch.set_grad_enabled(training):
                    result = model(h, c)
                    loss = refinement_loss(result, y) if adapting else base_loss(result, y)
                    if not torch.isfinite(loss):
                        raise FloatingPointError("non-finite loss")
                    if training:
                        opt.zero_grad(set_to_none=True)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
                        opt.step()
                real = int(c[..., 0].count_nonzero())
                total += loss.item() * real
                count += real
            if count == 0:
                raise ValueError("empty split")
            record[split] = total / count
        if record["valid"] < best:
            best = record["valid"]
            save(epoch + 1)
        history.append(record)
    return history


def data_id(root):
    return [digest(root / file) for file in ("items.jsonl", "users.jsonl")]


def pretrain(data: Path, config: Path, output: Path):
    cfg = json.loads(config.read_text(encoding="utf-8"))
    validate(cfg)
    t = cfg["train"]
    torch.manual_seed(cfg["seed"])
    features = Features.fit(data, len(cfg["tasks"]))
    shape = Shape(
        len(features.items) + 2, len(features.groups) + 2, len(cfg["tasks"]), **cfg["model"]
    )
    model = Ranker(shape)
    fingerprint = data_id(data)
    output.mkdir(exist_ok=True, parents=True)

    def save(epoch):
        torch.save(
            {
                "version": 1,
                "features": asdict(features),
                "config": cfg,
                "weights": model.state_dict(),
                "epoch": epoch,
                "data": fingerprint,
            },
            output / "base.pt",
        )

    def source(split, seed):
        return stream(data, features, cfg, split, seed)

    history = fit_stage(model, source, t["epochs"], t["base_lr"], cfg["seed"], save)
    (output / "pretrain.json").write_text(json.dumps(history, indent=2) + "\n")
    return min(history, key=lambda r: r["valid"])


def adapt(data: Path, base: Path, output: Path, **overrides):
    backbone, features, cfg, fingerprint = load_base(base)
    if fingerprint != data_id(data):
        raise ValueError("use the same input files as base training")
    if (output / "adapter.pt").resolve() == base.resolve():
        raise ValueError("choose a separate adapter file")
    t = cfg["train"]
    settings = Settings(
        **{**cfg["refiner"], **{k: v for k, v in overrides.items() if v is not None}}
    )
    torch.manual_seed(cfg["seed"] + 1)
    model = Refiner(backbone, settings)
    identity = digest(base)
    output.mkdir(exist_ok=True, parents=True)

    def save(epoch):
        torch.save(
            {
                "version": 1,
                "base": identity,
                "settings": asdict(settings),
                "epoch": epoch,
                "updates": model.adapters.state_dict(),
                "head": model.head.state_dict(),
            },
            output / "adapter.pt",
        )

    def source(split, seed):
        return stream(data, features, cfg, split, seed)

    history = fit_stage(model, source, t["adapt_epochs"], t["adapter_lr"], cfg["seed"], save)
    result = {
        "best": min(history, key=lambda r: r["valid"]),
        "settings": asdict(settings),
        "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "base_parameters": sum(p.numel() for p in backbone.parameters()),
    }
    (output / "adapt.json").write_text(
        json.dumps({**result, "history": history}, indent=2) + "\n"
    )
    return result


@torch.inference_mode()
def evaluate(data: Path, base: Path, adapter: Path, *, cached=False, split="test"):
    if split not in ("test", "valid"):
        raise ValueError("evaluate on test or valid")
    model, features, cfg = load(base, adapter, expected_data=data_id(data))
    user_index = {}
    groups, targets, scores = [], [], []
    for h, c, y, users in stream(data, features, cfg, split):
        trace = model(h, c, cached=cached)
        ids = np.array([user_index.setdefault(u, len(user_index)) for u in users])
        groups.append(np.repeat(ids, trace.valid.sum(1).numpy()))
        targets.append(y[trace.valid].numpy())
        scores.append(trace.scores[:, trace.valid].numpy())
    ids = np.concatenate(groups)
    labels = np.concatenate(targets)
    values = np.concatenate(scores, axis=1)
    return [
        {
            "step": i,
            "tasks": {
                task: report(ids, labels[:, j], step[:, j]) for j, task in enumerate(cfg["tasks"])
            },
        }
        for i, step in enumerate(values)
    ]


@torch.inference_mode()
def predict(base: Path, adapter: Path, requests: Path, *, cached=False, task=None):
    model, features, cfg = load(base, adapter)
    task = task or cfg["tasks"][0]
    idx = cfg["tasks"].index(task)
    for row in rows(requests):
        history, items = row["history"], row["candidates"]
        if (
            not isinstance(history, list)
            or not isinstance(items, list)
            or not items
            or len(set(items)) != len(items)
        ):
            raise ValueError("expected history and a nonempty list of distinct candidates")
        prefix = [features.encode(s) for s in history]
        h = torch.tensor(prefix[-model.base.cfg.length :], dtype=torch.long).reshape(1, -1, 2)
        c = torch.tensor([[features.encode(s) for s in items]], dtype=torch.long)
        trace = model(h, c, cached=cached)
        order = trace.scores[-1, 0, :, idx].argsort(descending=True, stable=True)
        result = []
        for k in order.tolist():
            paths = {}
            for j, name in enumerate(cfg["tasks"]):
                series = trace.scores[:, 0, k, j]
                paths[name] = {"scores": series.tolist(), "changes": series.diff().tolist()}
            result.append({"item": items[k], "tasks": paths})
        yield {"ranked_by": task, "ranking": result}
