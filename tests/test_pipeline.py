import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from refiner.data import demo
from refiner.pipeline import adapt, evaluate, load, predict, pretrain

ROOT = Path(__file__).resolve().parents[1]
torch.set_num_threads(1)


@pytest.fixture()
def fitted(tmp_path):
    data = tmp_path / "data"
    demo(data)
    path = data / "users.jsonl"
    users = [json.loads(s) for s in path.read_text().splitlines()[:4]]
    for user in users:
        for r in user["requests"]:
            r["labels"] = [[y[0], int(y[0] and r["time"] % 3 == 0)] for y in r["labels"]]
    path.write_text("".join(json.dumps(u) + "\n" for u in users))
    cfg = json.loads((ROOT / "configs/demo.json").read_text())
    cfg["tasks"] = ["click", "click_and_buy"]
    cfg["train"].update(epochs=1, adapt_epochs=1, batch=16)
    file = tmp_path / "small.json"
    file.write_text(json.dumps(cfg))
    pretrain(data, file, tmp_path)
    base = tmp_path / "base.pt"
    before = base.read_bytes()
    adapt(data, base, tmp_path)
    assert before == base.read_bytes()
    return data, base, tmp_path / "adapter.pt"


def test_adapter_restore_and_tasks(fitted):
    data, base, adapter = fitted
    weights = torch.load(adapter, weights_only=True)
    assert "weights" not in weights and "updates" in weights and "head" in weights
    model, _, cfg = load(base, adapter)
    assert not model.training
    metrics = evaluate(data, base, adapter, cached=True)
    assert len(metrics) == 3
    assert list(metrics[-1]["tasks"]) == cfg["tasks"]
    assert metrics[-1]["tasks"]["click"]["count"] == 24
    q = ROOT / "examples/requests.jsonl"
    output = list(predict(base, adapter, q, cached=True, task="click_and_buy"))
    assert len(output) == 2 and output == list(
        predict(base, adapter, q, cached=True, task="click_and_buy")
    )
    scores = [r["tasks"]["click_and_buy"]["scores"][-1] for r in output[0]["ranking"]]
    assert scores == sorted(scores, reverse=True)


def test_reject_mismatched_checkpoints_and_inputs(fitted):
    data, base, adapter = fitted
    other = base.with_name("other.pt")
    other.write_bytes(base.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="do not match"):
        load(other, adapter)
    path = data / "users.jsonl"
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="same input"):
        adapt(data, base, base.parent)


def test_cli_inference_from_another_directory(fitted):
    _, base, adapter = fitted
    out = subprocess.check_output(
        [
            sys.executable,
            "-m",
            "refiner.cli",
            "predict",
            base,
            adapter,
            ROOT / "examples/requests.jsonl",
            "--cached",
        ],
        cwd=base.parent,
        text=True,
    )
    rankings = [json.loads(s) for s in out.splitlines()]
    assert rankings[0]["ranked_by"] == "click"
    assert len(rankings[1]["ranking"]) == 2
