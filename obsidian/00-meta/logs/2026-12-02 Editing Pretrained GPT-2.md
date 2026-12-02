---
tags: [meta, log]
agent: Claude Opus 5.5, effort 10
date: 2026-12-02
---

# Editing Pretrained GPT-2

## Task

Experiment 9 on [[weight-space-programming]]. The requester asked whether the advantages found on small models persist on a real pretrained network. The advantages were automatic slot classification, the feasibility check, exact protection by closed-form null-space edits, the planner, structured solvers and derived symmetries. The steps were to write one GPT-2 block and the unembedding as a pyncd expression and check it against `transformers`, to run the analyses on it, and to run three tasks on GPT-2 small. Task A edits `lm_head` at the output. Task B writes a ROME target into the feed-forward `c_proj` of layer 6. Task C times the structured solver against LSQR at real size.

The model is `openai-community/gpt2` at commit `607a30d783dfa663caf39e06633721c8d4cfcd7e`, https://huggingface.co/openai-community/gpt2/tree/607a30d783dfa663caf39e06633721c8d4cfcd7e, read on 2026-12-02. Greedy decoding of "The Eiffel Tower is located in the city of" gives " Paris, France".

## Outcome

Four of the small-model results persisted on GPT-2 small, and one became weaker.

- The expression of one block reproduces `transformers` to 3.1e-5 in float32. Twelve chained blocks and the unembedding reproduce the logits to 7.6e-5, where the largest logit is 170.
- The derived symmetry group of a block is the expected one. Every derived generator keeps the logits of real text to 7e-7 relative in float32.
- The feasibility check reports where the closed form stops existing. For `lm_head` that point lies between 100 and 150 protected sentences, because the final keys fill all 768 dimensions by about 1446 positions. For the layer-6 `c_proj`, the 3072-dimensional keys stay feasible up to 600 sentences, or 5806 positions.
- Where the closed form is feasible it is exact on the real network. The `lm_head` edit hits 5 of 5 targets, with a slot-output drift of 3.3e-10 at 985 protected positions. The ROME-style `c_proj` edit hits 5 of 5 targets and 15 of 15 paraphrases, with a slot-output drift of 1.4e-14 at 1944 protected positions. The protected logits from a float32 forward pass change by 1.8e-4, which is float32 rounding.
- The structured solver is between 100 and 300 times faster than LSQR, and LSQR did not converge on either slot.

The affine slots are the weaker result. On the small models `W_V` and `W_O` were affine at the output. In GPT-2 the layer normalisation of the next sublayer reads them, so they are affine only at the attention sublayer. At the block output only the feed-forward `c_proj` is affine, and at the logits only `lm_head` and the gain and shift of `ln_f`. The planner was not exercised here, because each edited model has one slot. It now refuses that case with a typed exception.

## Features touched

- [[Show Grabbed Parameters]]: read. The slot names it writes decided how the expression names its learned arrays.
- [[Torch Compile]]: used through `structured_jacobian.compile_subgraph`. It compiled the whole block, including `LayerNorm`, the GELU formula with a sigmoid, the exponential and the reciprocal.
- [[Operators]]: read, for `ops.LayerNorm`, `ops.Linear`, `ops.Arithmetic` and `ops.AdditionOp`.
- [[Invariants]]: followed. The attention contractions are written in index variables because the key and the query share the axis `x`.
- `weight_space/algebra/solver_plan.py`: extended, at the coordinator's request, with `NoUpstreamSlot`.
- Every other module of `weight_space/` was imported and not edited.

## Code changed

- `weight_space/algebra/pretrained_gpt2_expression.py`: one GPT-2 block, the attention sublayer, the unembedding, and the single-`Linear` forms.
- `weight_space/algebra/pretrained_gpt2_weights.py`: reads a `GPT2LMHeadModel` into slot values and writes them back, compiles the expression, and builds the causal mask.
- `weight_space/algebra/pretrained_symmetries.py`: the derived group of a block, the expected group, the test on a `transformers` model, and four refusals.
- `weight_space/algebra/pretrained_edits.py`: keys, ROME targets, metrics measured against cached reference logits, edited weights swapped in place, and full-parameter fine-tuning.
- `weight_space/algebra/solver_plan.py`: `plan_edit` raises `NoUpstreamSlot` with the feasibility ranks, where it used to raise an `IndexError`, when the model has one slot and the closed form is infeasible.
- `weight_space/experiment_gpt2_surgery.py`: the experiment, cut into parts by `TaskSelection`. The validators do not run it.
- `weight_space/validate_pretrained_surgery.py`: the offline validator, 18 cases in about 6 s.

## What was learned

### The expression

The masked softmax is written as `exp(s) c / Σ exp(s) c`, with a 0/1 causal mask `c[x, x]` as a second model input. GELU is written through the identity `(1 + tanh u)/2 = σ(2u)`, because `Numeric` has a sigmoid and no hyperbolic tangent. The gain and shift of each layer normalisation are learned arrays named `\gamma^{ln_1}` and so on. `grab_parameters` would otherwise name the gain of every `ops.LayerNorm` `\gamma`, and three normalisations would share one slot.

Expression against `transformers`, float32, on three real sentences:

| tokens | block 0 max difference | block 0 max value | 12 blocks + unembedding max logit difference | max logit |
|---|---|---|---|---|
| 11 | 7.6e-06 | 96 | 6.1e-05 | 137 |
| 10 | 1.5e-05 | 94 | 7.6e-05 | 163 |
| 8 | 3.1e-05 | 90 | 7.6e-05 | 170 |

### Slot classification and joint degree

| slot | attention sublayer | block output | logits |
|---|---|---|---|
| c_attn Q, K and their biases | nonaffine | nonaffine | nonaffine |
| c_attn V and its bias | affine | nonaffine | nonaffine |
| attention c_proj and its bias | affine | nonaffine | nonaffine |
| c_fc and its bias | - | nonaffine | nonaffine |
| mlp c_proj and its bias | - | affine | nonaffine |
| ln_1 and ln_2 gain and shift | nonaffine | nonaffine | nonaffine |
| ln_f gain and shift | - | - | affine |
| lm_head | - | - | affine |

The joint degree of `{W_V, W_O}` is multilinear of total degree 2, with one cross term, at the attention sublayer. It is nonlinear at the block output and at the logits.

### Derived symmetries

The group derived for a block is the one expected:

- a permutation of the heads, carried onto the Q, K and V biases;
- a GL(k) per head between Q and K, with `g` on the Q bias and `g^{-T}` on the K bias;
- a GL(k) per head between V and the attention `c_proj`, with the V bias transformed;
- a permutation of the feed-forward hidden units alone, because GELU is not a constant multiple.

Each generator was applied to real weights in float64 and the model was run in float32:

| generator | relative logit change, layer 0 | relative logit change, layer 6 |
|---|---|---|
| head permutation | 4.5e-07 | 4.5e-07 |
| GL(k) between Q and K, with biases | 5.4e-07 | 5.6e-07 |
| GL(k) between V and O, with the V bias | 5.6e-07 | 4.5e-07 |
| permutation of the hidden units | 7.2e-07 | 5.6e-07 |

The rules refuse four maps:

| map | reason given by the rules |
|---|---|
| rotation of the residual stream | Einops: the orthogonal group on an index kept by 2 factors (the product with the ln_1 gain) |
| permutation of the residual stream | the transformation reaches an input of the model |
| rotation of the gain of ln_1 | Einops: the orthogonal group on an index kept by 2 factors |
| positive scaling of the GELU units | Arithmetic: the positive scaling group does not commute with a formula that is not a constant multiple |

### Task A: lm_head untied from the token embedding

There are five edits, each with three paraphrases:

| prompt | new target |
|---|---|
| Eiffel Tower ... city of | " Rome" |
| Statue of Liberty ... city of | " London" |
| Colosseum ... city of | " Paris" |
| Taj Mahal ... country of | " Japan" |
| Mount Fuji ... country of | " Italy" |

The unedited model predicts " Paris", " New", " P", " Taj" and " Fuj". Each target is the current logit vector at the last position, with the target's logit set 2 above the largest logit. The protected sentences are the first `n` of 984 sentences built from two templates. The 50 held-out sentences come from two other templates, and all templates are listed in the script.

| sentences | positions | protected key rank | projected edit rank | relative smallest projected value | feasibility |
|---|---|---|---|---|---|
| 10 | 91 | 83 | 5 | 9.2e-03 | feasible |
| 50 | 491 | 395 | 5 | 6.2e-03 | feasible |
| 100 | 985 | 708 | 5 | 2.3e-03 | feasible |
| 150 | 1446 | 768 | 0 | 1.1e-16 | infeasible |
| 200 | 1944 | 768 | 0 | 9.8e-17 | infeasible |
| 984 | 9614 | 768 | 0 | 1.2e-16 | infeasible |

The methods below protect 100 sentences, or 985 positions. The slot-output drift is computed in float64 from the protected keys. For `lm_head` the slot output is the logits, so that column is exact. The logit drift column comes from a float32 forward pass. Fine-tuning of `lm_head` uses `solver_finetuning.penalised_finetuning`, with 100 Adam steps at learning rate 1e-3 in float32. Fine-tuning every parameter uses the same loss for 20 Adam steps at learning rate 1e-5, in float32, with each set read as one padded batch.

| method | edit top-1 | p(target) | paraphrase top-1 | paraphrase p(target) | max protected slot-output drift (float64) | max protected logit drift (float32 forward) | held-out mean KL | held-out max KL | ‖Δθ‖ | seconds |
|---|---|---|---|---|---|---|---|---|---|---|
| closed form, null space | 5/5 | 0.424 | 14/15 | 0.407 | 3.3e-10 | 6.1e-05 | 3.1e-04 | 6.0e-03 | 7.622 | 1.84 |
| closed form forced at 150 sentences (infeasible) | 0/5 | 0.006 | 0/15 | 0.006 | 0.0e+00 | 0.0e+00 | 0.0e+00 | 0.0e+00 | 0.000 | 2.35 |
| fine-tune lm_head, λ=1 | 5/5 | 0.419 | 15/15 | 0.416 | 8.7e-01 | 8.7e-01 | 2.4e-04 | 4.4e-03 | 3.729 | 95.70 |
| fine-tune lm_head, λ=100 | 3/5 | 0.139 | 6/15 | 0.141 | 2.8e-01 | 2.8e-01 | 2.2e-04 | 4.1e-03 | 3.451 | 97.23 |
| fine-tune every parameter, λ=1 | 0/5 | 0.006 | 0/15 | 0.007 | - | 2.5e+00 | 9.0e-04 | 3.4e-03 | 0.365 | 69.07 |
| fine-tune every parameter, λ=100 | 0/5 | 0.007 | 0/15 | 0.007 | - | 2.2e+01 | 3.8e-03 | 1.4e-02 | 0.377 | 65.96 |

A margin of 2 makes each target the top token with a probability near 0.42, which is why the closed form reaches 5/5 at p(target) 0.42. The closed form changes only the five target columns of `lm_head`. Its norm is twice that of fine-tuning at λ=1, and the two methods change the held-out sentences by similar amounts. Under the forced closed form, every edit key lies in the protected span. The solver then drops the whole edit, protects exactly, and changes nothing.

### Task B: ROME-style edit of the c_proj of layer 6

The key is the GELU activation at the last token of the subject. The target is found by Adam on a perturbation of the feed-forward output at that position, at learning rate 0.5, for at most 40 steps. Optimisation stops once p(target) exceeds 0.95, and the norm is clamped to four times the norm of the output. The perturbation norms were 46.3, 36.2, 54.7, 52.6 and 70.5. The five targets took 3 s.

| sentences | positions | protected key rank | projected edit rank | relative smallest projected value | feasibility |
|---|---|---|---|---|---|
| 100 | 985 | 708 | 5 | 2.5e-01 | feasible |
| 200 | 1944 | 1287 | 5 | 2.1e-01 | feasible |
| 400 | 3894 | 2045 | 5 | 1.5e-01 | feasible |
| 600 | 5806 | 2675 | 5 | 9.3e-02 | feasible |
| 984 | 9614 | 3072 | 0 | 1.4e-15 | infeasible |

The methods below protect 200 sentences, or 1944 positions. Fine-tuning `c_proj` uses 300 Adam steps at learning rate 1e-3 in float32, with a mean-squared loss on the slot output.

| method | edit top-1 | p(target) | paraphrase top-1 | paraphrase p(target) | max protected slot-output drift (float64) | max protected logit drift (float32 forward) | held-out mean KL | held-out max KL | ‖Δθ‖ | seconds |
|---|---|---|---|---|---|---|---|---|---|---|
| closed form, null space | 5/5 | 0.957 | 15/15 | 0.899 | 1.4e-14 | 1.8e-04 | 3.8e-03 | 2.1e-02 | 26.414 | 3.44 |
| closed form, no protection | 5/5 | 0.803 | 13/15 | 0.811 | 3.4e+00 | 4.2e+01 | 1.8e-01 | 9.9e-01 | 14.379 | 0.03 |
| fine-tune c_proj, λ=1 | 5/5 | 0.955 | 15/15 | 0.910 | 3.9e-01 | 2.8e+00 | 7.6e-03 | 2.5e-02 | 23.600 | 18.72 |
| fine-tune c_proj, λ=100 | 5/5 | 0.951 | 15/15 | 0.896 | 1.1e-01 | 6.3e-01 | 4.6e-03 | 2.1e-02 | 22.721 | 16.99 |

The edit generalises to the paraphrases, as ROME reports. Every paraphrase holds the subject, so its key at the subject's last token is close to the edited key. Protection changes the result in three ways:

- The protected slot output stays the same to 1e-14.
- The held-out KL falls by a factor of 50 compared with the unprotected edit.
- The protected logits stay within float32 rounding, where the unprotected edit moves them by up to 42.

The protected edit has twice the norm of the unprotected one, because it may use only the directions orthogonal to 1287 protected key directions.

### Task C: structured solver against LSQR

These are the constraint sets of Tasks A and B, solved with `constrained_edit` in float64. The explicit Jacobian is not formed. For `lm_head` it would hold (990 × 50257) by (768 × 50257) entries, and for `c_proj` (1949 × 768) by (3072 × 768).

| slot | solver | seconds | edit residual | protected drift | LSQR iterations |
|---|---|---|---|---|---|
| c_proj 3072→768 | structured | 1.13 | 1.6e-14 | 3.2e-14 | - |
| c_proj 3072→768 | matrix-free LSQR | 319.24 | - | - | not converged: relative residual 3.4e-4 after 2000 |
| lm_head 768→2047 | structured | 0.12 | 4.1e-13 | 5.4e-13 | - |
| lm_head 768→2047 | matrix-free LSQR | 128.91 | - | - | not converged: relative residual 1.3e-2 after 2000 |
| lm_head 768→50257 | structured | 2.62 | 8.5e-14 | 6.0e-13 | - |
| lm_head 768→50257 | matrix-free LSQR | - | - | - | out of memory |

The keys of a real network are ill-conditioned. The smallest projected values relative to the edit keys are 2.3e-3 at `lm_head` and 0.21 at `c_proj`, and the protected keys have a long tail of small singular values. LSQR converges in at most as many iterations as the stacked keys have distinct singular values. Here that is about a thousand values spread over several orders of magnitude, so 2000 iterations were not enough. For the whole of `lm_head`, the reverse derivative of each of the six constrained inputs pulls a 768 by 50257 gradient. Stacking them asked for 1.85 GB in one allocation. The process was killed at 15 GB, and with an 11 GB limit it raised an allocation error. The structured solver needs one least-squares factorisation of keys of size 990 by 768 and takes 2.6 s.

### Which advantages persisted

- **Automatic slot classification persisted, with fewer affine slots.** Pre-norm residual blocks make every slot nonaffine at the block output except the last `Linear` that writes into the stream, and nonaffine at the logits except `lm_head` and `ln_f`. The joint degree still finds the bilinear `{W_V, W_O}` at the attention sublayer.
- **Derived symmetries persisted exactly.** The derivation carried the transformation onto the biases. It refused the rotations that LayerNorm forbids, the residual-stream permutation that reaches the embedding, and the scaling that GELU forbids.
- **The feasibility check persisted and is the deciding test at `lm_head`.** With 768-dimensional keys, exact protection of every logit stops existing between 985 and 1446 protected positions. At the 3072-dimensional feed-forward `c_proj`, it holds to 5806 positions.
- **Exact protection by the closed form persisted where the check passes.** No fine-tuning run matched it. The best fine-tuning run left a protected drift of 0.28 to 0.87 at `lm_head` and 0.11 to 0.39 at `c_proj`.
- **The structured solver's advantage grew with size.** It is 280 times faster than LSQR at `c_proj`, and LSQR fails to converge or runs out of memory.
- **The planner was not tested.** Each edited model has one slot. On a pretrained network the closed form at a mid-layer slot is the natural edit, which is the ROME design. The planner's upstream step would need a model that spans several slots.

## Negative results

1. Fine-tuning every parameter failed to make any edit within 20 Adam steps, at either learning rate.
   - At learning rate 1e-4 the protected logits moved by 23 at λ=1 and 36 at λ=100, the held-out mean KL rose to 0.31 and 0.34, and ‖Δθ‖ was 5.1.
   - At learning rate 1e-5 the protected drift was 2.5 at λ=1 and 22 at λ=100.
   - The loss is the mean squared error over all 50257 logits, so the five raised entries contribute almost nothing to the gradient. This baseline is under-tuned. A cross-entropy edit loss and more steps would be the next try, at a cost of about 3.5 s per step.
2. The first run held several float64 copies of GPT-2 and every protected logit. It was killed by the kernel at 14 GB. The cause was the forced closed form at 984 sentences, whose protected outputs of 9614 by 50257 numbers were held three times. The run now holds one float32 model, swaps each edited weight in and back out, caches reference logits only for the protected and held-out sets in use, and forces the infeasible closed form at 150 sentences. Peak memory is 7.3 GB, reached during full fine-tuning.
3. An additive causal mask shared across heads, `AdditionOp('h q s, q s -> h q s')`, makes `symmetry_rules.addition_rule` refuse every map of the head axis. The rule requires every summand to carry the transformed index. The relative-read mask of `shared_mechanisms.read_back_from_every_position` is a `View`, which has no symmetry rule and does not compile at stride −1. Both were rejected for the exponential form. That form subtracts no maximum, so a score above 88 would overflow in float32.
4. `structured_jacobian.find_slot_site` and the solvers built on it accept only a bias-free `Linear` reading `(W, x)`. Every GPT-2 projection except `lm_head` has a bias. The edits therefore go through a bias-free single-`Linear` expression whose inputs are the keys, with the bias subtracted from the target.
5. `plan_edit` raised `IndexError` on a model of one slot whose closed form is infeasible. It now raises `NoUpstreamSlot` carrying the ranks.

## Verification

- `python weight_space/validate_pretrained_surgery.py` runs on a random two-layer GPT-2 of width 32, with every parameter drawn at random. It prints 18 cases and `all ok` in about 6 s:
  - the blocks and the logits match `transformers` to 1e-15–3e-15;
  - the three classifications and the joint degree are as above;
  - the derived group is the expected one, and each generator changes the logits by 0 to 2e-15;
  - the four refusals hold;
  - the `lm_head` closed form is feasible with 18 protected keys and meets its targets to 7.6e-14 with protected drift 1.4e-13;
  - the `lm_head` closed form is infeasible with 48 protected keys, and the planner raises `NoUpstreamSlot`;
  - the `c_proj` closed form meets its target to 1.8e-11 with protected logit drift 7.3e-12.
- `python validations/run_validations.py weight_space/` passes 12 targets. The `vault` check fails on three links into `../tsncd`, which is not checked out in this container, and the failure is independent of this change.
- The experiment ran as nine parts of `python weight_space/experiment_gpt2_surgery.py <cache> <part>`. Their total compute was about 30 minutes, and each part peaked between 1.9 and 7.3 GB.

## Gaps

No item of [[Open Gaps]] was opened or closed. Two limits found here belong there. The structured solvers do not accept a `Linear` with a bias, and the symmetry rules have no rule for a `View` or for an addition that broadcasts one summand.

## Follow-ups

1. Let `find_slot_site` accept a `Linear` with a bias. The bias is one more affine slot whose key is the constant 1.
2. Give `symmetry_rules` a rule for an addition whose summand is broadcast along the transformed index when that summand is a model input that the index does not reach. That would admit the additive causal mask.
3. Edit `lm_head` when the closed form is infeasible by protecting only the logits of the target tokens. Every other column is then untouched, and the constraint on the target columns becomes a weighted least-squares problem.
4. Run the planner on a model that spans two blocks, with an upstream step at one block's `c_proj` and a correction at a later one.
5. Repeat the full fine-tuning baseline with a cross-entropy edit loss.
