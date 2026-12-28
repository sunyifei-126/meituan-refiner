"""Per-user chronological request streams, feature mapping and variable-size batches."""

import json
import random
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path

import torch


def rows(path):
    with Path(path).open(encoding="utf-8") as source:
        for line in source:
            yield json.loads(line)


def write(file, row):
    print(json.dumps(row, allow_nan=False, ensure_ascii=False), file=file)


def key(s):
    if not isinstance(s, str) or not s.strip():
        raise ValueError("IDs must be nonempty strings")
    return s


def catalog(root):
    result = {}
    for row in rows(root / "items.jsonl"):
        item = key(row["item"])
        if item in result:
            raise ValueError("duplicate catalog ID")
        result[item] = key(row["category"])
    if not result:
        raise ValueError("empty catalog")
    return result


def split_at(n):
    if n < 10:
        raise ValueError("need at least ten requests per user")
    return n * 8 // 10, n * 9 // 10


def streams(root, tasks):
    seen = set()
    for record in rows(root / "users.jsonl"):
        user = key(record["user"])
        if user in seen:
            raise ValueError("duplicate user")
        seen.add(user)
        requests = record["requests"]
        train, valid = split_at(len(requests))
        previous = None
        for r in requests:
            time = r["time"]
            if type(time) is not int or (previous is not None and time <= previous):
                raise ValueError("request times must strictly increase per user")
            previous = time
            c, y = r["candidates"], r["labels"]
            if (
                not isinstance(c, list)
                or not c
                or len(set(map(key, c))) != len(c)
                or not isinstance(y, list)
                or len(y) != len(c)
            ):
                raise ValueError("need distinct candidates and aligned labels")
            for values in y:
                if (
                    not isinstance(values, list)
                    or len(values) != tasks
                    or not all(v in (0, 1) for v in values)
                ):
                    raise ValueError("each candidate needs one binary label per task")
        yield user, requests, train, valid
    if not seen:
        raise ValueError("empty user file")


@dataclass
class Features:
    categories: dict[str, str]
    items: dict[str, int]
    groups: dict[str, int]

    @classmethod
    def fit(cls, root: Path, tasks: int):
        cats = catalog(root)
        train = set()
        for _, seq, end, _ in streams(root, tasks):
            for i, r in enumerate(seq):
                for item in r["candidates"]:
                    if item not in cats:
                        raise ValueError("missing item in catalog")
                    if i < end:
                        train.add(item)
        return cls(
            cats,
            {k: i + 2 for i, k in enumerate(sorted(train))},
            {k: i + 2 for i, k in enumerate(sorted({cats[j] for j in train}))},
        )

    def encode(self, item):
        if key(item) not in self.categories:
            raise ValueError(f"unknown catalog item {item!r}")
        return self.items.get(item, 1), self.groups.get(self.categories[item], 1)


@dataclass
class Request:
    user: str
    history: list
    candidates: list
    labels: list


def examples(root, features, tasks, length, split):
    for user, seq, train, valid in streams(root, tasks):
        start, end = {"train": (0, train), "valid": (train, valid), "test": (valid, len(seq))}[
            split
        ]
        history = []
        for i, r in enumerate(seq[:end]):
            c = [features.encode(item) for item in r["candidates"]]
            if i >= start:
                yield Request(user, history[-length:], c, r["labels"])
            # All items in this request share a prefix. Only earlier clicks enter history.
            history.extend(item for item, label in zip(c, r["labels"], strict=True) if label[0])
            history = history[-length:]


def collate(batch):
    b = len(batch)
    t = max(len(r.history) for r in batch)
    k = max(len(r.candidates) for r in batch)
    h = torch.zeros(b, t, 2, dtype=torch.long)
    c = torch.zeros(b, k, 2, dtype=torch.long)
    y = torch.full((b, k, len(batch[0].labels[0])), -1.0)
    for i, r in enumerate(batch):
        if r.history:
            h[i, : len(r.history)] = torch.tensor(r.history)
        c[i, : len(r.candidates)] = torch.tensor(r.candidates)
        y[i, : len(r.labels)] = torch.tensor(r.labels)
    return h, c, y, [r.user for r in batch]


def batches(source, size, seed=None):
    rng = random.Random(seed)
    buf = []

    def emit(chunk):
        if seed is not None:
            rng.shuffle(chunk)
        for i in range(0, len(chunk), size):
            yield collate(chunk[i : i + size])

    for r in source:
        buf.append(r)
        if len(buf) == size * 32:
            yield from emit(buf)
            buf = []
    if buf:
        yield from emit(buf)


def pairs(events, universe, rng):
    """Uniform one-negative sampling. Never inspect future events or exclude future positives."""
    seen = set()
    requests = []
    for time, positive in events:
        seen.add(positive)
        if len(seen) >= len(universe):
            raise ValueError("catalog exhausted by observed positives")
        if len(seen) * 2 >= len(universe):
            neg = rng.choice([s for s in universe if s not in seen])
        else:
            neg = rng.choice(universe)
            while neg in seen:
                neg = rng.choice(universe)
        items = [positive, neg]
        rng.shuffle(items)
        requests.append(
            {"time": time, "candidates": items, "labels": [[int(j == positive)] for j in items]}
        )
    return requests


def demo(root: Path, seed: int = 2026):
    root.mkdir(exist_ok=True, parents=True)
    rng = random.Random(seed)
    names = [f"p{i:02d}" for i in range(60)]
    with (root / "items.jsonl").open("w", encoding="utf-8") as f:
        for i, item in enumerate(names):
            write(f, {"item": item, "category": f"g{i // 10}"})
    with (root / "users.jsonl").open("w", encoding="utf-8") as f:
        for u in range(120):
            events = []
            for t in range(30):
                group = (
                    (u % 6 if t < 19 else (u + 1) % 6)
                    if rng.random() < 0.85
                    else rng.randrange(6)
                )
                events.append((t, names[group * 10 + rng.randrange(10)]))
            write(f, {"user": f"u{u}", "requests": pairs(events, names, rng)})
    return {"users": 120, "items": 60, "requests": 3600}


def movielens(source: Path, root: Path, limit: int | None = None, seed: int = 2026):
    """Convert local MovieLens 10M .dat files into sampled positive-negative pairs."""
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")
    root.mkdir(exist_ok=True, parents=True)
    movies = {}
    with (source / "movies.dat").open(encoding="latin-1") as file:
        for line in file:
            item = line.split("::", 1)[0]
            movies[item] = line.strip().rsplit("::", 1)[-1].split("|")[0]
    with (root / "items.jsonl").open("w", encoding="utf-8") as f:
        for item, genre in movies.items():
            write(f, {"item": item, "category": genre})
    rng = random.Random(seed)
    universe = list(movies)
    users = total = 0
    with (
        (source / "ratings.dat").open(encoding="ascii") as src,
        (root / "users.jsonl").open("w", encoding="utf-8") as f,
    ):
        records = (line.strip().split("::") for line in src)
        for user, ratings in groupby(records, key=lambda r: r[0]):
            events = {}
            for _, item, rating, time in ratings:
                if float(rating) >= 4 and item in movies:
                    events.setdefault(int(time), item)
            if len(events) < 10:
                continue
            requests = pairs(sorted(events.items()), universe, rng)
            write(f, {"user": user, "requests": requests})
            users += 1
            total += len(events)
            if users == limit:
                break
    if not users:
        raise ValueError("no users with ten distinct positive timestamps")
    return {"users": users, "items": len(movies), "requests": total}
