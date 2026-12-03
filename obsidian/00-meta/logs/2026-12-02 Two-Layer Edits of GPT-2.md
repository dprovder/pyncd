---
tags: [meta, log]
agent: Claude Opus 5.5, effort 10
date: 2026-12-02
---

# Two-Layer Edits of GPT-2

## Task

Experiment 10 on [[weight-space-programming]]. The question was what happens when the closed-form edit at the unembedding of GPT-2 small is infeasible, or is feasible but poorly conditioned, under exact protection. Can the planner edit an upstream layer and then the unembedding, reach the edits, and keep the protected outputs exact? How does it compare with single-layer edits and with fine-tuning? The edits, paraphrases, protected and held-out sentences, targets and metric columns are those of Task A of [[2026-12-02 Editing Pretrained GPT-2]].

Three regimes were run. With 150 protected sentences the unembedding keys have rank 768 and the closed form is infeasible. With 100 sentences the closed form is feasible and the edit keys lie close to the protected span. With 108 sentences, the largest feasible count, it is feasible and closer still. Six methods were compared:

- (a) the planner, with the upstream slot set to the `c_proj` of layer 11 and then `lm_head`;
- (b) the planner, with the upstream slot set to the `c_proj` of layer 6;
- (c) the Gauss–Newton step at the `c_proj` of layer 11 alone;
- (d) the closed form at `lm_head` alone;
- (e) fine-tuning of the `c_proj` of layer 11 and `lm_head` together, at λ of 1 and 100;
- (f) the ROME-style closed form at the `c_proj` of layer 6 from experiment 9.

## Outcome

The upstream edit works on GPT-2 small, and it keeps every protected output exact. With 150 protected sentences the closed form at `lm_head` can do nothing. A projected Gauss–Newton step at the `c_proj` of layer 11 or of layer 6 reaches 5 of 5 edits and 15 of 15 paraphrases. The edit was redone with the model in float64, and the largest change of a logit over all 1446 protected positions was 1.7e-13 for layer 11 and 2.7e-13 for layer 6. For layer 6 the change passes through five attention layers. In the feasible but poorly conditioned regimes the upstream step alone does better than the closed form at `lm_head`. At 108 sentences the closed form has ‖ΔW‖ 17.7, 12 of 15 paraphrases and a held-out KL of 7.8e-4, while the step at layer 11 has ‖ΔW‖ 8.9, 15 of 15 paraphrases and a KL of 3.3e-4. The planner as designed in experiment 8 did fail, but at its second step and not its first. A closed-form correction at `lm_head` that fits all 50257 target logits after the upstream step has ‖ΔW‖ between 113 and 965. It raises the held-out KL by up to 500 times. A correction that fits only the watched logits is zero, as it should be. `solver_plan.plan_edit` itself cannot run at this size, so the planner was rewritten in factored form in a new module.

## Features touched

- `weight_space/algebra/solver_plan.py`: read and reused, for `affine_feasibility`, `FeasibilityReport`, `PlanStep`, `EditPlan`, `EditSolver`, `NullSpaceKind` and `NoUpstreamSlot`. It was not edited.
- `weight_space/algebra/solver_execution.py`: reused, for `closed_form_correction` and the Gauss–Newton constants.
- `weight_space/algebra/structured_jacobian.py`: reused, for `orthonormal_row_space`.
- `weight_space/algebra/pretrained_edits.py`: extended with fine-tuning of the last `c_proj` and `lm_head` from cached positions.
- `weight_space/experiment_gpt2_surgery.py`: imported for the edits, corpus, targets, tasks, tables and metric rows, and not edited.
- [[Torch Compile]]: used indirectly, through the single-`Linear` slot model of `lm_head`.

## Code changed

- `weight_space/algebra/factored_upstream_edit.py`, new. It holds the factored projected Gauss–Newton step at a GPT-2 `c_proj` and the linearised candidate used to choose the upstream slot. It holds `plan_two_slot_edit`, with its condition threshold, its fallback and its refusal. It also holds the `lm_head` correction with either target, the full-vocabulary linearised residual, swapping changes into the model, and the float64 drift check.
- `weight_space/algebra/pretrained_edits.py`: adds `LastBlockPositions`, `last_block_positions` and `fine_tuned_last_contraction_and_unembedding`.
- `weight_space/experiment_gpt2_two_layer_edit.py`, new. It runs the experiment, cut into parts by `ExperimentPart` and by the number of protected sentences.
- `weight_space/validate_two_layer_edit.py`, new. It is the offline validator on a random float64 GPT-2 of width 32, with 10 cases, and runs in about 6 s alone.

## What was learned

### `plan_edit` cannot run on GPT-2, and the factored step is exact

`plan_edit` forms the edit Jacobian with `torch.autograd.functional.jacobian` over the whole upstream weight. For the `c_proj` it also builds the free input directions as `kron(N, I_768)`. That holds 2.36 million rows and between 1.6 and 1.8 million columns, so neither fits in memory. It was not attempted.

Every allowed edit can be written in a smaller form. An allowed edit is orthogonal to every protected key. If it changes the edit outputs at all, it is `ΔW = Ũᵀ G`, where `Ũ` holds the keys of every edit-prompt position with their components in the protected span removed. Here `Ũ` has about 50 rows. The minimum-norm Gauss–Newton step is `G = Jᵀ (J (ŨŨᵀ ⊗ I) Jᵀ + μI)⁻¹ r`. In that step `J` is the Jacobian of the watched logits with respect to the `c_proj` output at the edit positions, and the matrix that is inverted has one row per watched logit, 155 in all. The step is the one `solver_execution.gauss_newton_direction` takes in the basis of the free input directions. The docstring of `factored_upstream_edit` gives the derivation. The Jacobian comes from one forward pass and 31 backward passes per edit prompt, through a hook that adds the change to the `c_proj` output. The validator checks that writing `ΔW` into the weight reproduces the hooked outputs to 1e-13.

### Ranks and the share of each edit key outside the protected span

The closed form at `lm_head` stops existing between 108 and 110 sentences. That is narrower than the bracket of 100 to 150 found in experiment 9.

| sentences | positions | protected key rank at lm_head | projected edit rank | relative smallest projected value | feasibility |
|---|---|---|---|---|---|
| 100 | 985 | 708 | 5 | 2.3e-03 | feasible |
| 104 | 1021 | 726 | 5 | 2.0e-03 | feasible |
| 108 | 1058 | 752 | 5 | 8.1e-04 | feasible |
| 110 | 1080 | 768 | 0 | 1.3e-16 | infeasible |
| 150 | 1446 | 768 | 0 | 1.1e-16 | infeasible |

The table below gives the fraction of the norm of each edit key that lies outside the span of the protected keys. The protected key ranks at 100 sentences are 708 at all three slots. At 150 sentences they are 768 at `lm_head` and 1011 at both `c_proj` slots.

| keys | sentences | Rome | London | Paris | Japan | Italy |
|---|---|---|---|---|---|---|
| lm_head | 100 | 0.010 | 0.009 | 0.010 | 0.013 | 0.012 |
| lm_head | 150 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| c_proj 11, last position | 100 | 0.564 | 0.592 | 0.567 | 0.707 | 0.595 |
| c_proj 11, last position | 150 | 0.510 | 0.530 | 0.507 | 0.652 | 0.547 |
| c_proj 6, last position | 100 | 0.781 | 0.778 | 0.772 | 0.780 | 0.761 |
| c_proj 6, last position | 150 | 0.712 | 0.707 | 0.700 | 0.700 | 0.681 |

About 1% of each unembedding edit key lies outside the protected span at 100 sentences. The closed form at `lm_head` must therefore use that sliver. Its ‖ΔW‖ is 7.62 at 100 sentences, with target-column norms of 2.96, 2.98, 2.38, 3.63 and 4.66. At 108 sentences it is 17.7. The 3072-dimensional `c_proj` keys keep 50% to 78% of their norm outside the protected span. The first positions of the prompts, such as " The", are fully inside the span, because the protected sentences begin with the same tokens.

### Watched logits and the bound from LayerNorm

The upstream step fits a watched set of logits at the last position of each prompt. The set is the target token and the 30 tokens the unedited model ranks highest. A fit of all 50257 logits cannot be reached. The best first-order change of the residual stream entering `ln_f` leaves a relative residual of 0.994 to 0.996 of the full target, because the target raises one logit out of 50257 while a change of 768 numbers moves all of them. In the small random model of the validator, the final LayerNorm bounds the logits. There, no residual stream at all reaches a target raised 2 above the largest logit. L-BFGS on a free pre-norm stream left residuals of 0.52 and 1.13. In GPT-2 small the bound did not bind, and the step converged in 3 iterations at layer 11 and 8 at layer 6.

### Regime 1: 150 sentences, closed form at lm_head infeasible

There are 1446 protected positions. The float32 forward drift is the largest change of a protected logit in a float32 pass, and the float64 forward drift is the same over the first 50 sentences in a float64 pass. In every row the edit used keys read in float32.

| method | edit top-1 | p(target) | paraphrase top-1 | paraphrase p(target) | slot-output drift (float64) | logit drift (float32 forward) | logit drift (float64 forward) | held-out mean KL | held-out max KL | ‖Δθ‖ per slot | seconds |
|---|---|---|---|---|---|---|---|---|---|---|---|
| (d) closed form at lm_head, forced | 0/5 | 0.006 | 0/15 | 0.006 | 0 | 0 | 0 | 0 | 0 | lm_head 0 | 3.4 |
| (c) Gauss–Newton at c_proj 11 alone | 5/5 | 0.371 | 15/15 | 0.327 | 1.2e-14 | 6.1e-05 | 6.1e-07 | 3.3e-04 | 5.8e-03 | c_proj 11: 9.574 | 5.9 |
| (a) planner, c_proj 11 then lm_head (either target) | 5/5 | 0.371 | 15/15 | 0.327 | 1.2e-14 / 0 | 6.1e-05 | 6.1e-07 | 3.3e-04 | 5.8e-03 | c_proj 11: 9.574, lm_head 0 | 9.2 |
| (b) planner, c_proj 6 then lm_head (either target) | 5/5 | 0.286 | 15/15 | 0.228 | 3.8e-15 / 0 | 9.2e-05 | 1.6e-06 | 1.8e-04 | 1.7e-03 | c_proj 6: 5.517, lm_head 0 | 38.5 |
| (e) fine-tune c_proj 11 and lm_head, λ=1 | 5/5 | 0.412 | 15/15 | 0.409 | 1.0 / 1.5 | 9.5e-01 | 9.5e-01 | 3.0e-04 | 3.8e-03 | c_proj 11: 2.054, lm_head 20.711 | 140 |
| (e) fine-tune c_proj 11 and lm_head, λ=100 | 0/5 | 0.057 | 2/15 | 0.059 | 1.1 / 0.98 | 2.3e-01 | 2.1e-01 | 1.9e-04 | 2.7e-03 | c_proj 11: 1.948, lm_head 17.952 | 136 |
| (f) ROME-style closed form at c_proj 6 | 5/5 | 0.956 | 15/15 | 0.902 | 1.2e-14 | 1.2e-04 | 5.8e-06 | 4.1e-03 | 2.3e-02 | c_proj 6: 24.222 | 2.5 |

The correction at `lm_head` is zero at 150 sentences with either target, because every new edit key lies in the protected span. The planner's own choice was layer 6, as described under "The choice of upstream slot".

### Float64 check of exact protection

The model was converted to float64 at load, so the keys were read and the solves run in float64. The protected sentences are the 150 of regime 1.

| slot | Gauss–Newton | slot-output drift | largest protected logit change, all 1446 positions | largest held-out logit change | ‖ΔW‖ |
|---|---|---|---|---|---|
| c_proj 11 | 12.95 → 2.3e-10 in 3 iterations, 13 s | 1.5e-14 | 1.7e-13 | 0.90 | 9.574 |
| c_proj 6 | 12.95 → 1.2e-12 in 9 iterations, 66 s | 2.7e-15 | 2.7e-13 | 1.2 | 5.517 |

The exactness argument holds numerically through attention. In the float32 runs, a float64 forward pass shows a drift of 6e-7 to 2e-6. That drift comes from the keys, which a float32 pass rounds to about 1e-7 relative. The edit is orthogonal to the rounded keys, and a float64 pass reads keys that differ from them by that rounding.

### Regime 2: 100 sentences, closed form feasible, relative smallest projected value 2.3e-3

| method | edit top-1 | p(target) | paraphrase top-1 | paraphrase p(target) | slot-output drift (float64) | logit drift (float32 forward) | logit drift (float64 forward) | held-out mean KL | held-out max KL | ‖Δθ‖ per slot | seconds |
|---|---|---|---|---|---|---|---|---|---|---|---|
| (d) closed form at lm_head alone | 5/5 | 0.424 | 14/15 | 0.407 | 3.3e-10 | 6.1e-05 | 4.1e-06 | 3.1e-04 | 6.0e-03 | lm_head 7.622 | 2.3 |
| (c) Gauss–Newton at c_proj 11 alone | 5/5 | 0.370 | 15/15 | 0.329 | 8.1e-15 | 6.1e-05 | 7.5e-07 | 3.5e-04 | 5.9e-03 | c_proj 11: 8.762 | 5.6 |
| (a) planner, c_proj 11, then lm_head fitting the whole target | 5/5 | 0.424 | 14/15 | 0.363 | 8.1e-15 / 2.0e-10 | 9.2e-05 | 4.7e-06 | 1.7e-03 | 6.0e-03 | c_proj 11: 8.762, lm_head 112.781 | 8.3 |
| (a) planner, c_proj 11, then lm_head fitting the watched logits | 5/5 | 0.370 | 15/15 | 0.329 | 8.1e-15 / 1.2e-14 | 6.1e-05 | 7.5e-07 | 3.5e-04 | 5.9e-03 | c_proj 11: 8.762, lm_head 0.003 | 8.3 |
| (b) planner, c_proj 6, then lm_head fitting the whole target | 5/5 | 0.424 | 13/15 | 0.275 | 1.8e-15 / 2.6e-10 | 1.4e-04 | 4.4e-06 | 1.4e-02 | 5.6e-02 | c_proj 6: 5.028, lm_head 258.131 | 36.9 |
| (b) planner, c_proj 6, then lm_head fitting the watched logits | 5/5 | 0.284 | 15/15 | 0.225 | 1.8e-15 / 1.2e-14 | 1.3e-04 | 2.0e-06 | 2.0e-04 | 1.6e-03 | c_proj 6: 5.028, lm_head 0.003 | 37.2 |
| (e) fine-tune c_proj 11 and lm_head, λ=1 | 5/5 | 0.412 | 15/15 | 0.409 | 1.0 / 1.5 | 9.4e-01 | 9.4e-01 | 2.9e-04 | 3.7e-03 | c_proj 11: 2.054, lm_head 20.660 | 98 |
| (e) fine-tune c_proj 11 and lm_head, λ=100 | 0/5 | 0.057 | 2/15 | 0.059 | 1.1 / 0.97 | 2.3e-01 | 2.1e-01 | 2.1e-04 | 3.0e-03 | c_proj 11: 1.948, lm_head 17.774 | 97 |
| (f) ROME-style closed form at c_proj 6 | 5/5 | 0.956 | 15/15 | 0.897 | 1.1e-14 | 9.2e-05 | 5.6e-06 | 4.4e-03 | 2.4e-02 | c_proj 6: 22.098 | 1.6 |

### Regime 3: 108 sentences, closed form feasible, relative smallest projected value 8.1e-4

| method | edit top-1 | p(target) | paraphrase top-1 | paraphrase p(target) | slot-output drift (float64) | logit drift (float32 forward) | logit drift (float64 forward) | held-out mean KL | held-out max KL | ‖Δθ‖ per slot | seconds |
|---|---|---|---|---|---|---|---|---|---|---|---|
| (d) closed form at lm_head alone | 5/5 | 0.424 | 12/15 | 0.403 | 4.0e-10 | 6.1e-05 | 9.3e-06 | 7.8e-04 | 1.1e-02 | lm_head 17.723 | 2.5 |
| (c) Gauss–Newton at c_proj 11 alone | 5/5 | 0.370 | 15/15 | 0.327 | 6.7e-15 | 6.1e-05 | 7.2e-07 | 3.3e-04 | 5.5e-03 | c_proj 11: 8.857 | 6.1 |
| (a) planner, c_proj 11, then lm_head fitting the whole target | 5/5 | 0.424 | 13/15 | 0.358 | 6.7e-15 / 1.2e-09 | 1.1e-04 | 9.1e-06 | 5.8e-03 | 1.9e-02 | c_proj 11: 8.857, lm_head 303.486 | 8.8 |
| (a) planner, c_proj 11, then lm_head fitting the watched logits | 5/5 | 0.370 | 15/15 | 0.327 | 6.7e-15 / 2.3e-14 | 7.6e-05 | 7.2e-07 | 3.3e-04 | 5.5e-03 | c_proj 11: 8.857, lm_head 0.007 | 9.1 |
| (b) planner, c_proj 6, then lm_head fitting the whole target | 5/5 | 0.424 | 13/15 | 0.332 | 2.5e-15 / 2.9e-09 | 1.5e-04 | 1.6e-05 | 9.8e-02 | 8.9e-01 | c_proj 6: 5.075, lm_head 964.896 | 37.4 |
| (b) planner, c_proj 6, then lm_head fitting the watched logits | 5/5 | 0.284 | 15/15 | 0.225 | 2.5e-15 / 3.3e-14 | 1.4e-04 | 1.8e-06 | 2.0e-04 | 1.4e-03 | c_proj 6: 5.075, lm_head 0.009 | 37.0 |

Fine-tuning and ROME were not run at 108 sentences.

### The choice of upstream slot

`plan_two_slot_edit` keeps the closed form alone only when it is feasible and its relative smallest projected value is at least 1e-2. All three regimes fall below that value. Both candidates' linearised steps remove the watched residual, to 1e-13 and 1e-12. The planner then takes the smaller predicted ‖ΔW‖, which is layer 6 in every regime: 5.96 against 9.50 at 150 sentences and 5.41 against 8.69 at 100. The prediction was right. Layer 6 reached the watched targets with ‖ΔW‖ 5.0 to 5.5, against 8.8 to 9.6 at layer 11, and it gave the lowest held-out KL of any method that made the edits, 1.8e-4 to 2.0e-4. It also gave a lower p(target), 0.28 against 0.37. Both reach the same watched targets, so the difference lies in the logits outside the watched set. The step at layer 6 takes six times as long, 35 s against 6 s, because each Jacobian passes back through six blocks.

### Comparison with the alternatives

- Fine-tuning the same two slots at λ=1 makes the edits, with p(target) 0.41, but it moves the protected logits by 0.95. At λ=100 it misses every edit within 100 steps and still moves the protected logits by 0.23. No fine-tuning run approached the 1e-13 protection of the projected step.
- The ROME-style edit at layer 6 is the strongest edit, with p(target) 0.96 and paraphrase p 0.90, and it is exactly protected. Its held-out KL is 4e-3, twelve times that of the upstream step, and its ‖ΔW‖ is 22 to 24, against 5 to 10. Its target is a residual-stream vector optimised until p(target) exceeds 0.95, while the upstream step fits a margin of 2 logits. The two rows therefore measure edits of different strength, not two ways of reaching the same edit.
- The closed form at `lm_head` is the cheapest method where it is well conditioned. Close to the threshold its norm grows from 7.6 at 100 sentences to 17.7 at 108, and its paraphrase count falls from 14 to 12 of 15, while the upstream step stays at about 8.8 and 15 of 15.

## Negative results

1. A correction at `lm_head` that fits the whole target logits after an upstream step is harmful whenever it is feasible. The upstream step fits only the 31 watched logits and moves the other 50226 freely. The correction then has to return every one of them to its target value through edit keys that are 1% outside the protected span. Its ‖ΔW‖ was 113 and 258 at 100 sentences, and 303 and 965 at 108 sentences. The held-out mean KL rose to between 1.7e-3 and 9.8e-2. This is the design of experiment 8 applied unchanged, and it is the most likely thing for someone to try again. The correction must fit the residual that the upstream step was asked to fit, which is the watched logits. It is then zero up to float32 rounding.
2. `solver_plan.plan_edit` cannot be applied to a GPT-2 `c_proj`. The explicit edit Jacobian and the Kronecker basis of the free input directions do not fit in memory. It was not run. The factored module replaces it for this case, and the general `plan_edit` is unchanged.
3. Gauss–Newton on all 50257 logits was not run, because the first-order bound shows that it cannot work. The best change of the stream entering `ln_f` removes less than 1% of the residual of the full target. This is the reason the full-parameter fine-tuning of experiment 9, with a mean-squared loss over the whole vocabulary, made no edit.
4. In the random validator model, a target raised 2 above the largest logit cannot be reached by any residual stream, because the final LayerNorm bounds the logits. Gauss–Newton then stalls at a residual of 1.8 to 2.1 out of 3.8. It still keeps every protected logit to 5e-11. The validator now builds reachable targets from a random change of the first block's `c_proj` output, and keeps the raised targets as a case that expects a miss.
5. Exact protection measured with a float64 forward pass is about 1e-6, not 1e-13, when the protected keys were read from a float32 pass. A claim of exactness has to be checked with keys from a float64 pass, which the `float64-exactness` part does.
6. Fine-tuning at λ=100 with 100 Adam steps at learning rate 1e-3 made no edit. This baseline was not tuned further.

## Verification

- `python weight_space/validate_two_layer_edit.py` prints 10 cases and `all ok` in about 6 s when run alone. The cases cover the closed form alone when it is feasible and well conditioned, and the two-step plan when it is infeasible. The upstream step at either `c_proj` reaches the watched logits written into the weight to 5e-13, with protected logit drift up to 7e-13 and slot drift up to 4e-12. A poorly conditioned plan reaches the whole target to 2e-14. A watched-target correction after a converged step has ‖ΔW‖ 2e-13. The raised targets are missed while protection holds. The planner refuses when no upstream slot can change the edit outputs and `lm_head` is infeasible, and it falls back to the closed form when `lm_head` is feasible.
- `python validations/run_validations.py weight_space/` passed 13 targets. `repository:vault` fails on the three `../tsncd` links in `Diagram Viewer.md`, and that failure was there before this change. `validate_two_layer_edit.py` took 163 s inside that run, because the 4 cores were shared with 13 other targets.
- The experiment ran as 12 processes of `python weight_space/experiment_gpt2_two_layer_edit.py <cache> <part> <sentences>`, under `timeout 3000`, with all output in the scratchpad file `run10.txt`. The parts were the ranks at 100 and 150, the float64 exactness check at 150, the planner at 150, 100 and 108, ROME at 150 and 100, and the two penalties of fine-tuning at 150 and 100. The total compute was 2322 s, about 39 minutes. The peak resident memory of a part was between 2.7 and 5.4 GB, and 5.4 GB was reached by the planner at 150 sentences.

## Gaps

No item of [[Open Gaps]] was opened or closed. `solver_plan.plan_edit` scales only to slots whose explicit Jacobian fits in memory. A factored path for a `Linear` slot belongs there if the general planner is to handle GPT-2 without a model-specific module.

## Follow-ups

1. Move the factored step into `solver_plan` for any bias-free `Linear` slot whose downstream map is given as a function, so that `plan_edit` chooses it when the explicit Jacobian is too large.
2. Make the correction at the output slot fit the watched residual by default. Then decide whether it is needed at all after a converged upstream step.
3. Fit a margin or cross-entropy objective rather than 31 watched logits, so that tokens outside the watched set cannot overtake the target. The upstream edits here reached p(target) 0.37 and not the 0.42 that the full target implies.
4. Run the upstream step with ROME's target strength, p(target) above 0.95, to compare it with (f) at equal edit strength.
5. Tune the two-slot fine-tuning baseline, with more steps and a cross-entropy edit loss.
