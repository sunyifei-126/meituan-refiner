# Refiner · Latent residual reasoning for ranking

[简体中文](README.zh-CN.md) · [Model and mask](docs/method.md) · [Data and metrics](docs/data.md)

How much does a second pass change a candidate's score? This PyTorch project implements [Latent Residual Reasoning for Ranking in Generative Recommendation](https://arxiv.org/abs/2610.36890). Refiner keeps a trained SASRec-style ranker frozen, reuses the latest history states and updates each score with candidate-specific residuals. Each candidate has its own reasoning path, so adding another item does not change its score.

## What's included

- **Two-stage training** with a standalone base checkpoint and a small LoRA adapter. The demo trains 1,057 additional parameters on a 28,449-parameter backbone.
- **Traceable predictions** with a score at every step. Batched candidates share user history. Cached inference reuses attention keys and values between refinement steps.
- **An interactive attention matrix** generated from the mask used by the model. Select a token to inspect exactly which keys it can see.
- **Paired experiments** with one or two steps, history queries disabled, LoRA disabled or direct BCE prediction. Includes per-task AUC, user GAUC and MSE.
- **Input adapters** for artificial requests, custom binary labels and a local MovieLens 10M archive.

## Run on CPU

Use Python 3.11+ in a fresh environment. From the repository root run the following commands.

```bash
python -m pip install -e '.[dev]'
refiner demo runs/data
refiner pretrain runs/data configs/demo.json runs/base
refiner adapt runs/data runs/base/base.pt runs/full
refiner evaluate runs/data runs/base/base.pt runs/full/adapter.pt --cached
refiner predict runs/base/base.pt runs/full/adapter.pt examples/requests.jsonl --cached
```

The first [request](examples/requests.jsonl) contains a four-item history and four candidates. The first-ranked item in one CPU run was `p02`. Its initial score of 0.9025 received corrections of −0.0904 and −0.0669, ending at 0.7452. The CLI returns the trajectory under `tasks.click.scores` and consecutive differences under `changes`. The second request exercises an empty history.

**Use the final score for ordering.** The base produces sigmoid outputs. Subsequent corrections are unconstrained, so the result can fall outside [0, 1]. Sampled negatives also change the class prior.

## Inspect the mask and cache

```bash
python examples/inspect_mask.py runs/mask.html
python examples/score.py runs/base/base.pt runs/full/adapter.pt
```

Open `runs/mask.html` locally. Select A2, the second reasoning token for candidate A. It sees A and A1, while B and B1 stay hidden. The [checkpoint example](examples/score.py) checks that cached and dense scores agree. For a small backward pass with a fresh model, use the Python API.

```python
import torch
from refiner import Ranker, Refiner, Settings, Shape, refinement_loss

base = Ranker(Shape(items=60, categories=8))
model = Refiner(base, Settings(steps=2, queries=2))
history = torch.tensor([[[2, 2], [3, 2], [5, 3]]])
candidates = torch.tensor([[[8, 4], [11, 3]]])
trace = model(history, candidates)
loss = refinement_loss(trace, torch.tensor([[[0.0], [1.0]]]))
loss.backward()
print(trace.scores.shape)  # [3, 1, 2, 1]
```

The axes are step including the base, batch, candidate and task. The CLI pretrains the base before adaptation. See the [data contract](docs/data.md) for multiple tasks, variable candidate counts, ID mapping and padding.

## What changed in the demo?

The experiment uses seed 2026, 120 synthetic users and 60 items. Each user's 30 requests are split in chronological order into 24 training, 3 validation and 3 test requests. Each request pairs one positive with one sampled negative. All variants use the same 720 test impressions and base checkpoint.

| Variant | AUC | GAUC | MSE |
| --- | ---: | ---: | ---: |
| Frozen base | 0.8888 | 0.8769 | 0.1205 |
| Refiner, two steps | 0.8944 | 0.8898 | 0.1126 |
| Refiner, trained for one step | 0.8954 | 0.8907 | 0.1112 |
| No history queries | 0.8946 | 0.8898 | 0.1125 |
| No LoRA | 0.8935 | 0.8917 | 0.1132 |
| Direct prediction with BCE | 0.8984 | 0.9093 | 0.1092 |

Direct prediction scored highest on this artificial dataset. The one-step residual model also slightly exceeded the two-step model on AUC. These single-seed CPU results illustrate how to compare the choices. They do not establish a production gain or reproduce the paper's benchmark numbers.

```bash
refiner adapt runs/data runs/base/base.pt runs/no-hq --queries 0
refiner adapt runs/data runs/base/base.pt runs/no-lora --rank 0
refiner adapt runs/data runs/base/base.pt runs/direct --direct
refiner adapt runs/data runs/base/base.pt runs/one --steps 1
refiner evaluate runs/data runs/base/base.pt runs/direct/adapter.pt --cached
```

## Read the implementation

1. [Construct requests](src/refiner/data.py) and build vocabulary from training impressions.
2. [Build the mask](src/refiner/masking.py) for causal history, history queries and isolated candidate paths.
3. [Follow the rollout](src/refiner/model.py) from the frozen prediction through cumulative MSE supervision.
4. [Train and evaluate](src/refiner/pipeline.py) with paired checkpoints and [tie-aware metrics](src/refiner/metrics.py).
5. Run `python -m pytest -q` to check candidate independence, gradient isolation, cache parity and data boundaries.

The [method notes](docs/method.md) explain the engineering choices and the SASRec-ranking scope. The [MovieLens guide](docs/data.md) covers local conversion and dataset terms. The industrial MTGR system and online experiments are outside this project's validation scope.

## Reference

Haihan Shi et al. [Latent Residual Reasoning for Ranking in Generative Recommendation](https://arxiv.org/abs/2610.36890), 2026. [Full text](https://arxiv.org/html/2610.36890v1) · [MIT license](LICENSE)
