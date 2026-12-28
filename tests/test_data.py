import json
import random

import pytest
import torch

from refiner.data import Features, collate, examples, movielens, pairs, rows, split_at, write
from refiner.metrics import auc, report


def test_ties_and_macro_gauc():
    assert auc([0, 1], [0, 0]) == 0.5
    assert auc([1, 1], [1, 0]) is None
    y = [0, 0, 1, 0, 1, 1, 0]
    s = [0.1, 0.8, 0.9, 0.7, 0.3, 0.2, 0.2]
    metrics = report(["u", "v", "u", "v", "v", "v", "w"], y, s)
    assert metrics["gauc"] == 0.5
    assert metrics["eligible_users"] == 2 and metrics["count"] == 7
    assert report(["x", "y"], [0, 1], [1, 2])["gauc"] is None
    with pytest.raises(ValueError):
        auc([0, 1], [float("nan"), 1])


def test_sampling_never_looks_ahead():
    universe = list("abcdef")
    a = pairs(enumerate("abca"), universe, random.Random(9))
    b = pairs(enumerate("abfa"), universe, random.Random(9))
    assert a[:2] == b[:2]
    for t, r in enumerate(a):
        pos = r["labels"].index([1])
        assert r["candidates"][pos] == "abca"[t]
        assert r["candidates"][1 - pos] not in "abca"[: t + 1]
    with pytest.raises(ValueError):
        pairs([(0, "a")], ["a"], random.Random(9))


def fixture(root):
    with (root / "items.jsonl").open("w") as f:
        for i in range(10):
            write(f, {"item": str(i), "category": str(i // 2)})
    requests = [
        {"time": i, "candidates": [str(i)], "labels": [[int(i % 2 == 0), 0]]} for i in range(10)
    ]
    requests[3].update(candidates=["3", "2"], labels=[[0, 0], [1, 1]])
    (root / "users.jsonl").write_text(json.dumps({"user": "a", "requests": requests}))


def test_splits_histories_and_unknowns(tmp_path):
    fixture(tmp_path)
    assert split_at(10) == (8, 9)
    f = Features.fit(tmp_path, 2)
    assert f.encode("8") == f.encode("9") == (1, 1)
    assert "8" not in f.items
    train = list(examples(tmp_path, f, 2, 2, "train"))
    assert not train[0].history
    assert train[3].history == [f.encode("0"), f.encode("2")]
    assert train[4].history == [f.encode("2"), f.encode("2")]
    valid = next(examples(tmp_path, f, 2, 2, "valid"))
    assert valid.history == [f.encode("4"), f.encode("6")]
    test = next(examples(tmp_path, f, 2, 2, "test"))
    assert test.history == [f.encode("6"), (1, 1)]
    h, c, y, _ = collate([train[0], train[3]])
    assert h[0].count_nonzero() == 0 and c[0, 1].count_nonzero() == 0
    assert torch.equal(y[0, 1], torch.tensor([-1.0, -1.0]))


@pytest.mark.parametrize(
    "field,value", [("time", 1), ("candidates", ["x"]), ("labels", [[0, 2]])]
)
def test_invalid_requests(tmp_path, field, value):
    fixture(tmp_path)
    path = tmp_path / "users.jsonl"
    data = json.loads(path.read_text())
    data["requests"][2][field] = value
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        Features.fit(tmp_path, 2)


def test_movielens_fixture(tmp_path):
    (tmp_path / "movies.dat").write_text(
        "".join(f"{i}::Film {i}::Action|Drama\n" for i in range(15))
    )
    records = ["1::12::2.5::0", "1::11::4.5::1"]
    records.extend(f"1::{i}::4::{i}" for i in reversed(range(1, 11)))
    (tmp_path / "ratings.dat").write_text("\n".join(records))
    data = tmp_path / "data"
    assert movielens(tmp_path, data)["requests"] == 10
    r = next(rows(data / "users.jsonl"))["requests"]
    assert [x["time"] for x in r] == list(range(1, 11))
    assert r[0]["candidates"][r[0]["labels"].index([1])] == "11"
    assert Features.fit(data, 1).groups == {"Action": 2}
