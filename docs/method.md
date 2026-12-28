# How a score changes over three passes

The [paper](https://arxiv.org/html/2610.36890v1) describes the base ranking task in Section 2 and the Refiner rollout in Sections 3.1–3.3. Start with [model.py](../src/refiner/model.py) and [masking.py](../src/refiner/masking.py). The example below uses K candidates, two reasoning steps, B requests and T prediction tasks.

## 1. Train and freeze a ranker

Every item combines item and category embeddings. A learned context token U provides a valid key for cold requests. History tokens S also carry learned positions. All candidate tokens I share a type vector and have **no slate-position embeddings**. Reordering candidates must reorder the outputs identically.

```text
X0 = [U, S, I]
H0 = frozen_transformer(X0, M0)
S0 = sigmoid(base_head(H0 at I))                         [B, K, T]
```

The SASRec-style base uses pre-normalized causal attention, a GELU feed-forward layer per block, and BCE on logits. Its embedding tables, Transformer parameters and scoring head are frozen throughout adaptation. The same ranker produces all initial scores. LoRA is disabled on this pass.

## 2. Spend extra computation per candidate

Let HQ be the last N valid history states from H0. Shorter histories have masked query slots. These states are reused as inputs to every enhanced pass. For each candidate the initial reasoning token is its final hidden state from H0.

```text
R1 = H0 at I
X1 = [U, S, I, HQ, R1]
H1 = adapted_transformer(X1, M1)
R2 = H1 at R1
X2 = [U, S, I, HQ, R1, R2]
H2 = adapted_transformer(X2, M2)
```

Each layer adds low-rank updates to query and value projections. Given hidden row x, the update is `(alpha / rank) × up(down(x))`. The up projections and the shared linear correction head start at zero. The base scores therefore survive initialization exactly. Gradient flow between successive reasoning steps stays intact during training.

### Who can read which keys?

| Query | Allowed keys |
| --- | --- |
| U and history | Context and causal prefix through the current position |
| Candidate A | U, all valid history, A |
| HQ at position j | U, all valid history and HQ through j |
| Step r for A | U, history, all valid HQ, A, and the states of A through step r |

In Figure 1 the diagonal includes each reasoning token itself. In the implementation a true mask entry allows attention. No path connects one candidate to another through a history query. Padding keys are invisible. Run `python examples/inspect_mask.py runs/mask.html` for a selectable matrix generated from the actual mask function.

The candidate dimension can be batched. The demo also implements inference with `--cached`. After the first **enhanced** pass the previous keys and values at each layer stay valid because earlier positions cannot read future tokens. Each new pass evaluates only the K new query rows. Layer states from the frozen pass cannot seed this cache because their projections differ. The implementation still constructs the full boolean visibility matrix per step. Memory can grow quadratically with sequence length. No serving latency claim follows from numerical parity.

## 3. Adjust scores with cumulative supervision

The same correction head reads the latest K states after each pass.

```text
delta1 = head(H1 at R1)             S1 = S0 + delta1
delta2 = head(H2 at R2)             S2 = S1 + delta2
loss = mean((S1 - y)^2) + mean((S2 - y)^2)
```

Each mean covers the real candidates and tasks across the minibatch. Padded candidates never enter either loss. A positive example with base score 0.4 and corrections +0.2 and +0.3 contributes 0.16 + 0.01 = 0.17. Corrections can be negative. The cumulative output is an **unbounded ranking score**. Clipping it or applying another sigmoid would change the objective.

`--direct` trains each step with BCE on its own logits and reports its sigmoid output. In this variant `changes` contains successive score differences for inspection. It has no additive correction objective. `--rank 0` disables LoRA while preserving the head. `--queries 0` removes HQ while preserving normal history attention.

## Experimental scope

The project implements the SASRec-ranking path in Section 4.1. It uses two blocks and two heads. The [demo](../configs/demo.json) uses width 32, rank 4 and two steps to expose the recurrence. The [MovieLens configuration](../configs/movielens.json) uses width 128, rank 32, scaling factor 64, four history queries and one step. The main paper experiments use one step and also study longer rollouts.

Choice of context token, Q/V adapter placement, hidden widths for the public backbone, optimizer schedule, validation-loss selection, data filtering and cache strategy are explicit implementation choices. The industrial MTGR backbone, daily checkpoint transfer, end-to-end ablation and online results in Appendix A are outside this project. The offline example uses a single seed. A real comparison should use multiple seeds, latency profiling and a held-out evaluation horizon.
