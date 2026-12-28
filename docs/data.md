# Data, checkpoints and evaluation

## Request data

Each input directory contains two UTF-8 JSON Lines files. `items.jsonl` is a known catalog of string identifiers and one category per item. IDs are nonempty and unique. Only training candidates enter the embedding vocabularies.

```json
{"item":"p02","category":"g0"}
{"item":"p10","category":"g1"}
```

In `users.jsonl` each user has a single row containing a chronological array of requests. The fragment below shows two requests. A run needs at least ten per user to support chronological splitting. Use `refiner demo runs/data` to generate complete inputs.

```json
{"user":"u0","requests":[{"time":0,"candidates":["p02","p10"],"labels":[[1],[0]]},{"time":1,"candidates":["p10"],"labels":[[0]]}]}
```

- Time is an integer, strictly increasing per user. Combine simultaneous candidates into one request. A request must contain at least one candidate, with no duplicates.
- `labels[k][t]` is the binary outcome of task t on candidate k. The task order comes from the configuration. Only a positive first task enters history. Multiple positives in a request enter in listed order after the entire request is scored.
- For two tasks set `"tasks": ["click", "click_and_buy"]` and provide rows such as `[1,0]` and `[1,1]`. The second task describes a joint event per impression. A conversion conditional on clicking has a different denominator and would need explicit label masking.
- All candidates at time t see the same earlier history. The most recent `length` items survive truncation. ID 0 is padding, 1 is unknown and learned IDs start at 2. An item present only in the validation or test catalog maps to the unknown item row. Its category is encoded if training exposed that category. Requests with IDs absent from the catalog are rejected.
- For n requests, the cut points are floor(0.8n) and floor(0.9n). Validation histories can include observed training clicks. Test histories can also include observed validation and earlier test clicks. This protocol is chronological within each user. Different users' calendar periods may overlap.

## MovieLens 10M

Obtain [MovieLens 10M from GroupLens](https://grouplens.org/datasets/movielens/10m/). Review the [dataset README and usage conditions](https://files.grouplens.org/datasets/movielens/ml-10m-README.html), including attribution, redistribution and commercial-use requirements. Keep the files local. Extract `movies.dat` and `ratings.dat` under `data/ml-10M100K/`.

```bash
refiner movielens data/ml-10M100K runs/ml --limit 200
refiner pretrain runs/ml configs/movielens.json runs/ml-base
refiner adapt runs/ml runs/ml-base/base.pt runs/ml-adapter
refiner evaluate runs/ml runs/ml-base/base.pt runs/ml-adapter/adapter.pt
```

The adapter reads the original user-grouped format and sorts positive ratings within each user. It treats a rating of at least four as a positive, keeps the first positive in file order for tied timestamps, takes the first genre as category and drops users with fewer than ten distinct positive timestamps. The limit selects the first 200 eligible users. Remove it to convert all eligible users. The larger configuration requires substantially more compute than the synthetic run.

For each positive we draw one uniform negative excluding that user's positive prefix and the current target. Future positives can be drawn as negatives. The complete movie catalog is assumed available. Generation fixes candidates once for all models. This sampled preference prediction task cannot estimate the absolute click probability of a displayed movie. No MovieLens data or derived weights are included. The converter is exercised on a small CSV-like fixture using the original double-colon separators.

## Checkpoints and prediction

`pretrain` selects the earliest minimum validation BCE. `adapt` independently selects the earliest minimum validation refinement loss. `base.pt` holds base weights, vocabulary, catalog and configuration. `adapter.pt` holds LoRA matrices, the shared head, settings and the associated base file digest. A mismatched pair is rejected. Keep the same source files for adaptation and evaluation. Use `predict` for new requests. Load only trusted checkpoints.

Each [inference row](../examples/requests.jsonl) contains an oldest-first `history` and a list of `candidates`. Empty histories work. Each output row ranks items by the selected task's final score, using input order for ties. The task defaults to the first configured name. Use `--task click_and_buy` for a corresponding two-task checkpoint. Scores list the initial value followed by each updated value. Changes are consecutive differences.

## Metrics

The evaluator reports one set of metrics per task and step. AUC counts the fraction of correctly ordered positive-negative pairs and gives half credit to ties. GAUC averages user-level AUC with equal weight per eligible user. Single-class users are excluded from that average. Undefined AUC or GAUC is serialized as `null`. MSE uses raw, unbounded scores. `count` includes every real candidate, and `eligible_users` counts users with both classes.

For paired comparisons train the base only once and keep the input files and seed unchanged. Use `--split valid` for choosing hyperparameters. The demo table in the README reports a fixed set of variants on the same test rows.
