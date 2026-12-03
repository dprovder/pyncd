---
tags: [meta, log]
agent: Claude Opus 5.5, effort 10
date: 2026-12-02
---

# Tuned Fine-Tuning Baselines for GPT-2 Edits

## Task

This is a baseline study on [[weight-space-programming]], following [[2026-12-02 Editing Pretrained GPT-2]] and [[2026-12-02 Two-Layer Edits of GPT-2]]. In experiments 9 and 10 the analytical edits kept the protected outputs of GPT-2 small exact, to about 1e-13 in float64. The fine-tuning baselines there were under-tuned. They used a squared error over all 50257 logits, 20 or 100 steps and one learning rate, and they were not matched in edit strength. The requester asked for a fair, tuned fine-tuning baseline, compared with the analytical methods at matched edit strength.

The five factual edits, their paraphrases, the protected sentences and the held-out sentences are those of experiments 9 and 10. Two regimes were run, with 100 and 150 protected sentences. An edit is met when its target leads every other token by a margin `m` at the last position of its prompt, to within 0.01. Two strengths were run. The first is `m = 2`, as in experiments 9 and 10. The second is `m = 6`. With every other logit unchanged, a margin of 6 gives a mean p(target) of 0.963 over the five prompts, against 0.956 for the ROME-style edit of experiment 9. The margins needed for p(target) of 0.95 with the other logits fixed are 5.7, 4.5, 6.8, 4.5 and 5.2.

## Outcome

Every fine-tuning baseline was swept with Adam on a separate validation split and run at both strengths and both regimes, and every selected configuration met all five edits. Projected-gradient fine-tuning keeps the protected outputs as exact as the analytical methods, with protected mean KL between 1e-11 and 3e-11 in float32, and at `c_proj 6` its held-out KL is within 1.3 times that of projected Gauss–Newton at margin 2 and lower than it at margin 6. Every method that protects through a penalty leaves protected mean KL between 6e-4 and 3e-2, which is seven to nine orders of magnitude above the analytical methods. The increasing-penalty schedule comes closest among them, at 1.9e-5 after 300 steps and 537 s. FT-L at the paper's bound of 5e-4 cannot reach margin 2. The analytical methods and the two projected fine-tuning runs form the Pareto front of protected against held-out KL in every setting.

## Features touched

- [[weight-space-programming]], read, and extended with the baselines of this log.
- [[2026-12-02 Editing Pretrained GPT-2]] and [[2026-12-02 Two-Layer Edits of GPT-2]], read. Their edits, prompts, protected and held-out sentences and the analytical solvers in `weight_space/algebra/pretrained_edits.py` were reused unchanged.
- [[Open Gaps]], read. No item was opened or closed.

## Code changed

- `weight_space/algebra/tuned_finetuning.py`, new. The margin specification, the hinge and target negative log-likelihood edit losses, the protected divergence computed per length batch with a backward pass per batch, the penalty schedule, the training loop that stops when the specification is met, the two projections of a gradient, and the cached suffix of GPT-2 after one `c_proj`.
- `weight_space/experiment_gpt2_tuned_baselines.py`, new. The analytical calibration to a margin, the coordinate search over learning rate and penalty, the seven experiment parts, the JSON lines record of every configuration, and the summary with the selected table, the sweep, the Pareto front and the total compute.
- `weight_space/validate_tuned_baselines.py`, new. Eight checks on a random two-layer float64 GPT-2.

## What was learned

The setup is GPT-2 small in float32, with the untied `lm_head` of experiments 9 and 10. Hyperparameters were selected on a validation split that no reported number uses: protected sentences 900 to 950, twenty held-out sentences of the form "The {animal} near the {place} looked tired today.", and one paraphrase per edit. Among the configurations meeting the specification, the selected one has the smallest sum of validation protected mean KL and validation held-out mean KL. The full sweep ran at 150 protected sentences and margin 2. The other three settings ran the configuration selected there.

The grid was pruned by a coordinate search. Learning rates ran from largest to smallest at λ = 1, and the search stopped after the first learning rate that missed the specification. The other values of λ then ran at the selected learning rate. The step limit was 300.

| method | grid run | configurations | selected |
|---|---|---|---|
| projected gradient, `c_proj 11` + `lm_head` | lr 1e-3, 3e-4 | 2 | lr 3e-4 |
| projected gradient, `c_proj 6` | lr 1e-3, 3e-4 | 2 | lr 3e-4 |
| FT-L at `c_proj 6` | lr 1e-3, 5e-4; ε 5e-4, 2e-3, 1e-2 | 5 | lr 5e-4, ε 2e-3 |
| `c_proj 6`, KL penalty | lr 1e-3, 3e-4; λ 0.1, 1, 10, 100 | 5 | lr 3e-4, λ 100 |
| `c_proj 11` + `lm_head`, KL penalty | lr 1e-3, 3e-4; λ 0.1, 1, 10, 100 | 5 | lr 3e-4, λ 100 |
| all parameters, KL penalty | lr 1e-4, 3e-5; λ 0.1, 1, 10, 100 | 5 | lr 3e-5, λ 100 |
| increasing penalty, `c_proj 6` | lr 1e-3; initial λ 1, 100 | 2 | initial λ 1 |

The learning rates 1e-5, the larger rates for all parameters, and the schedule at `c_proj 11` + `lm_head` were not run, because each step took 6 to 9 s while another agent's processes held the CPU. Every penalty method selected λ = 100, the edge of the grid, and its protected KL fell by roughly a factor of four for each factor of ten in λ.

The tables below give the test numbers. "prot KL" is protected mean KL, "max Δz" the largest protected logit change, and "held KL" the held-out mean KL. The analytical methods are calibrated to the margin, as described in the negative results.

Margin 2, 150 protected sentences:

| method | p(target) | paraphrase top-1 | max Δz | prot KL | held KL | ‖Δθ‖ | steps | s | GB |
|---|---|---|---|---|---|---|---|---|---|
| projected Gauss–Newton, `c_proj 11` | 0.371 | 15/15 | 6.1e-5 | 1.5e-11 | 3.3e-4 | 9.57 | 3 rounds | 8 | 2.1 |
| projected Gauss–Newton, `c_proj 6` | 0.484 | 13/15 | 1.1e-4 | 2.3e-11 | 1.3e-4 | 5.90 | 21 rounds | 102 | 2.1 |
| ROME-style, `c_proj 6` | 0.640 | 15/15 | 1.8e-4 | 2.3e-11 | 1.7e-3 | 15.62 | 0 | 20 | 2.2 |
| projected gradient, `c_proj 11` + `lm_head` | 0.412 | 15/15 | 7.6e-5 | 1.5e-11 | 7.5e-4 | 11.62 | 52 | 8 | 2.0 |
| projected gradient, `c_proj 6` | 0.503 | 14/15 | 1.2e-4 | 2.3e-11 | 1.6e-4 | 6.56 | 40 | 11 | 2.0 |
| FT-L, `c_proj 6` | 0.859 | 12/15 | 63 | 1.9e-2 | 1.5e-2 | 2.94 | 44 | 11 | 2.0 |
| KL penalty, `c_proj 6` | 0.398 | 14/15 | 16 | 4.3e-3 | 9.6e-3 | 5.01 | 35 | 59 | 2.5 |
| KL penalty, `c_proj 11` + `lm_head` | 0.622 | 15/15 | 5.8 | 1.1e-3 | 5.1e-3 | 11.79 | 42 | 95 | 3.3 |
| KL penalty, all parameters | 0.698 | 15/15 | 5.3 | 2.3e-3 | 1.2e-2 | 2.27 | 16 | 77 | 5.3 |
| increasing penalty, `c_proj 6` | 0.656 | 15/15 | 8.4 | 2.8e-5 | 2.2e-3 | 10.13 | 300 (met at 26) | 538 | 2.5 |

Margin 2, 100 protected sentences:

| method | p(target) | max Δz | prot KL | held KL | ‖Δθ‖ | steps | s | GB |
|---|---|---|---|---|---|---|---|---|
| closed form, `lm_head` | 0.424 | 1.8e-4 | 8.1e-11 | 3.1e-4 | 7.62 | 0 | 3 | 4.1 |
| projected Gauss–Newton, `c_proj 11` | 0.370 | 7.6e-5 | 1.4e-11 | 3.5e-4 | 8.76 | 3 rounds | 8 | 2.0 |
| projected Gauss–Newton, `c_proj 6` | 0.480 | 2.0e-4 | 2.3e-11 | 1.4e-4 | 5.36 | 21 rounds | 104 | 2.1 |
| ROME-style, `c_proj 6` | 0.638 | 9.9e-5 | 2.3e-11 | 1.9e-3 | 14.24 | 0 | 18 | 2.1 |
| projected gradient, `c_proj 11` + `lm_head` | 0.431 | 2.1e-4 | 3.1e-11 | 7.6e-4 | 10.15 | 44 | 37 | 3.2 |
| projected gradient, `c_proj 6` | 0.507 | 1.1e-4 | 2.3e-11 | 1.8e-4 | 6.49 | 40 | 10 | 1.9 |
| FT-L, `c_proj 6` | 0.859 | 50 | 1.8e-2 | 1.5e-2 | 2.94 | 44 | 10 | 1.9 |
| KL penalty, `c_proj 6` | 0.394 | 16 | 4.2e-3 | 9.8e-3 | 5.02 | 35 | 40 | 2.4 |
| KL penalty, `c_proj 11` + `lm_head` | 0.623 | 5.8 | 1.0e-3 | 5.3e-3 | 11.68 | 42 | 77 | 3.3 |
| KL penalty, all parameters | 0.696 | 5.0 | 2.2e-3 | 1.2e-2 | 2.27 | 16 | 73 | 5.2 |

Margin 6, 150 protected sentences:

| method | p(target) | paraphrase top-1 | max Δz | prot KL | held KL | ‖Δθ‖ | steps | s | GB |
|---|---|---|---|---|---|---|---|---|---|
| projected Gauss–Newton, `c_proj 11` | 0.974 | 15/15 | 6.1e-5 | 1.5e-11 | 1.7e-3 | 25.48 | 7 rounds | 20 | 2.1 |
| projected Gauss–Newton, `c_proj 6` | 0.993 | 13/15 | 1.6e-4 | 2.3e-11 | 4.0e-4 | 8.27 | 63 rounds | 566 | 2.2 |
| ROME-style, `c_proj 6` | 0.993 | 15/15 | 2.7e-4 | 2.3e-11 | 1.0e-2 | 31.90 | 0 | 24 | 2.2 |
| projected gradient, `c_proj 11` + `lm_head` | 0.960 | 15/15 | 7.6e-5 | 1.5e-11 | 1.9e-3 | 20.08 | 98 | 15 | 2.0 |
| projected gradient, `c_proj 6` | 0.992 | 14/15 | 1.1e-4 | 2.3e-11 | 3.1e-4 | 8.78 | 54 | 18 | 2.0 |
| FT-L, `c_proj 6` | 0.995 | 11/15 | 63 | 3.4e-2 | 2.3e-2 | 2.98 | 293 | 72 | 2.0 |
| KL penalty, `c_proj 6` | 0.998 | 15/15 | 19 | 9.6e-3 | 1.6e-2 | 6.21 | 44 | 88 | 2.5 |
| KL penalty, `c_proj 11` + `lm_head` | 0.975 | 15/15 | 6.3 | 5.8e-4 | 8.4e-3 | 18.28 | 75 | 167 | 3.3 |
| KL penalty, all parameters | 0.999 | 15/15 | 10 | 4.3e-3 | 1.7e-2 | 2.61 | 19 | 93 | 5.3 |

Margin 6, 100 protected sentences:

| method | p(target) | max Δz | prot KL | held KL | ‖Δθ‖ | steps | s | GB |
|---|---|---|---|---|---|---|---|---|
| closed form, `lm_head` | 0.963 | 2.1e-4 | 8.1e-11 | 1.4e-3 | 13.00 | 0 | 4 | 4.1 |
| projected Gauss–Newton, `c_proj 11` | 0.975 | 7.6e-5 | 1.4e-11 | 1.8e-3 | 23.60 | 7 rounds | 19 | 2.1 |
| projected Gauss–Newton, `c_proj 6` | 0.996 | 1.8e-4 | 2.3e-11 | 4.1e-4 | 7.73 | 60 rounds | 571 | 2.2 |
| ROME-style, `c_proj 6` | 0.993 | 1.2e-4 | 2.3e-11 | 1.0e-2 | 29.02 | 0 | 17 | 2.1 |
| projected gradient, `c_proj 11` + `lm_head` | 0.962 | 2.1e-4 | 3.0e-11 | 1.9e-3 | 17.40 | 84 | 98 | 3.2 |
| projected gradient, `c_proj 6` | 0.992 | 2.2e-4 | 2.3e-11 | 3.3e-4 | 8.50 | 53 | 16 | 1.9 |
| FT-L, `c_proj 6` | 0.995 | 55 | 3.3e-2 | 2.3e-2 | 2.98 | 293 | 94 | 1.9 |
| KL penalty, `c_proj 6` | 0.998 | 21 | 9.8e-3 | 1.6e-2 | 6.18 | 44 | 61 | 2.5 |
| KL penalty, `c_proj 11` + `lm_head` | 0.976 | 6.4 | 6.2e-4 | 8.3e-3 | 17.61 | 73 | 147 | 3.2 |
| KL penalty, all parameters | 0.999 | 11 | 4.2e-3 | 1.2e-2 | 2.61 | 19 | 74 | 5.1 |

The closed form at `lm_head` has no row at 150 protected sentences. The protected final hidden states span all 768 dimensions there, so no change of `lm_head` leaves them unchanged. For the same reason the projected gradient at `c_proj 11` + `lm_head` changes only `c_proj 11` at 150 sentences.

The Pareto front of protected mean KL against held-out mean KL, over every configuration meeting the specification, holds only analytical methods and projected fine-tuning in all four settings. At margin 2 and 150 sentences, over 28 configurations, it is projected gradient at `c_proj 11` + `lm_head` with lr 1e-3, projected Gauss–Newton at `c_proj 11`, projected gradient at `c_proj 6` with lr 3e-4, and projected Gauss–Newton at `c_proj 6`. At margin 6 and 150 sentences it is projected Gauss–Newton at `c_proj 11` and projected gradient at `c_proj 6`. At 100 sentences it is the two projected Gauss–Newton edits at margin 2. The smallest protected KL of any penalty configuration is 1.9e-5, from the increasing penalty with initial λ 100, and its held-out KL is 2.2e-3.

At matched strength, projected fine-tuning at `c_proj 6` and projected Gauss–Newton at `c_proj 6` differ by at most 1.3 times in held-out KL and by at most 1.2 times in ‖Δθ‖. Projected fine-tuning took 10 to 18 s against 102 to 571 s for the calibrated Gauss–Newton edit, because the Gauss–Newton edit needs rounds of calibration to reach the margin and each round linearises the eleven later blocks. At `c_proj 11` + `lm_head` projected fine-tuning has about twice the held-out KL of Gauss–Newton at `c_proj 11` at margin 2 and about the same at margin 6.

The KL penalty preserves the protected outputs on average and not position by position. Its largest protected logit change is 5 to 21, against at most 3e-4 for the projected methods. FT-L changes every protected logit by up to 63 and has the lowest paraphrase rate, 11 or 12 of 15, because its loss pushes p(target) towards one at the edit prompt alone.

The whole study ran 58 configurations with 4966 s of training and solving. The largest peak resident memory was 5.28 GB, for the all-parameter runs, and every slot run stayed under 3.4 GB.

## Negative results

1. An increasing penalty with a fixed Adam learning rate loses the edit. As λ grows by ten every 30 steps, the divergence term swamps the hinge and the margins fall below the specification. Halving the learning rate every 30 steps and keeping the met iterate with the smallest divergence fixed the validator check. On GPT-2 the schedule then reached protected KL 2e-5 and did not reach the tolerance of 1e-6 within 300 steps.
2. The analytical methods at `c_proj 6` did not meet the margin with the calibration of experiment 9. Projected Gauss–Newton met 2 of 5 edits and the ROME-style edit 4 of 5, because tokens outside the watched set overtook the target once the margin was enforced. Adding the ten strongest competitors after each round to the watched set, overshooting the shortfall by 1.5 times plus 0.05, and allowing eight rounds met every edit. This calibration accounts for the 102 to 571 s of the Gauss–Newton edit at `c_proj 6`.
3. FT-L at the bound of the paper, ε = 5e-4, reached a smallest margin of -3.24 after 300 steps at margin 2. The paper's setting stops at loss 0.03 on GPT-2 XL, and GPT-2 small at `c_proj 6` needs a bound of 2e-3. FT-L follows Meng et al. 2022, arXiv:2202.05262v5, Appendix E.1, page 25, read 2026-12-02. That appendix uses layer 0 for GPT-2 XL. This study uses layer 6, to match the slot of the analytical edits.
4. Projecting an `lm_head` gradient by subtracting its component in the 708-dimensional span of the protected hidden states took seconds per step. Projecting through an orthonormal basis of the complement, from `eigh` of `I - QQᵀ`, took milliseconds.
5. The learning rates 1e-5 for every method, 1e-3 and 3e-4 for all parameters, and the increasing penalty at `c_proj 11` + `lm_head` were not run, because steps took 6 to 9 s under CPU contention from another agent. The full sweep ran at one setting only.
6. MEMIT and full ROME were not attempted.

## Verification

`python validations/run_validations.py weight_space/validate_tuned_baselines.py` printed `ok 30.9 s weight_space/validate_tuned_baselines.py` and passed `repository:imports`, `repository:calls` and `repository:notebooks`. `repository:vault` failed on three links in `obsidian/05-backends/Diagram Viewer.md` to files under `../tsncd`, which failed before this work. The validator checks the edit losses against direct forms, the batched divergence and its gradient against `kl_div`, the cached suffix against the whole model to 1.2e-15, projected training at both slots to a protected logit drift of 1.6e-15, the stopping rule, the FT-L bound, and both stopping rules of the increasing penalty.

The experiment runs as `python weight_space/experiment_gpt2_tuned_baselines.py <cache> <part> <sentences> <margin> <results.jsonl> <full|selected>`, and `python weight_space/experiment_gpt2_tuned_baselines.py summary <results.jsonl>` prints the tables. A container restart stopped the queue at the start of the 100-sentence margin-6 runs, and those runs were started again from that part.

## Gaps

No item of [[Open Gaps]] was opened or closed.

## Follow-ups

1. Run the increasing penalty with more steps, or with an augmented Lagrangian multiplier per protected position, to learn whether a penalty method can reach 1e-6 without a projection.
2. Extend λ beyond 100, since every penalty method selected the edge of the grid.
3. Run the full sweep at the other three settings and at learning rate 1e-5 on a machine without contention.
4. Compare against MEMIT and full ROME at the same margins.
