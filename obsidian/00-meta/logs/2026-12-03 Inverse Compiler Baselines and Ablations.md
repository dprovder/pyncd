---
tags: [meta, log, research]
agent: Claude Opus 5.5, effort 10
date: 2026-12-03
---

# Inverse Compiler Baselines and Ablations

Claude Opus 5.5, effort 10.

## Task

Phase 4 of the inverse compiler. Projected-gradient fine-tuning, which projects each step off the protected keys, had matched the exact protection of the analytical methods. The question was what each part of the compiler contributes, measured against credible baselines at a matched specification. The baselines were to be completed: the KL penalty at λ of 1e3, 1e4 and 1e5, an augmented Lagrangian with multipliers on the protected constraints, ROME and MEMIT with their formulations checked against the papers and a key covariance from WikiText, and the analytical edits run again with the margin specification of phase 3. The compiler was to be ablated on GPT-2 small and on the small-model suite: hand-supplied protected keys, no symmetry pass, no structured differentiation, no specification derivation, no feasibility pass, and projected gradient with the derived constraint against hand keys. The note's verdict and novelty sections were to be revised to state what the evidence supports.

## Outcome

Every requested baseline and ablation ran on GPT-2 small at 150 protected sentences and margin 2, and the selected configurations ran again at margin 6, except where the pruning below says otherwise. No baseline met every edit with a protected divergence below 1e-6. The KL penalty at λ 1e5 came closest, at 1.7e-6, and ROME, MEMIT and the augmented Lagrangian stayed between 9e-5 and 5e-4. The ablations show that the derived protected keys and the feasibility certificate carry the result, and that the solution programs of the compiler matter for scale alone. Projected gradient with the derived keys gives the same protection as the dual step, and with hand keys it lets the protected outputs drift. The verdict in section 10.5 of [[Compositional Inverse Compiler]] states the weaker claim that the evidence supports and names the smallest missing abstraction for the strong one. The session also found and fixed an unsound symmetry: the derivation gave a weight applied twice a positive-scaling generator that changes the function.

## Features touched

- [[Compositional Inverse Compiler]]: a new section 10 holds the baselines and the ablation table, and sections 6 and 10.5 state the revised verdict and novelty. Read and extended.
- [[weight-space-programming]]: read.
- [[2026-12-02 Tuned Fine-Tuning Baselines for GPT-2 Edits]]: its records at 150 sentences and margin 2 are the prior configurations of the selection.
- [[2026-12-02 Deriving Parameter Symmetries]]: the derivation it describes was unsound for a weight applied twice, and is fixed.

## Code changed

- `weight_space/algebra/symmetry_derivation.py`: a grabbed wire reached by a transformation now passes the transformation to every other grab of the same slot, through `reach_every_read_of_slot`. Broken and fixed.
- `weight_space/algebra/tuned_finetuning.py`: `ProtectedConstraint`, `protected_constraint_values`, `AugmentedLagrangianSettings`, `AugmentedLagrangianRun` and `trained_by_augmented_lagrangian`.
- `weight_space/algebra/rank_one_memory_edits.py`: new. ROME and MEMIT on GPT-2 small, with the citations of the equations and hyperparameters, and the second moment of the `c_proj` keys over WikiText.
- `weight_space/inverse_compiler/algebra/compiler_ablations.py`: new. Random settings of the architecture suite, teacher problems, hand key choices, the dual step with substituted keys, projected gradient, the explicit Jacobian, LSQR with and without the `K ⊗ I` preconditioner, the orbit spread, the blind solves, and the biased read-out.
- `weight_space/experiment_inverse_compiler_baselines.py`: new. The GPT-2 parts and the small-model part, each run separately and appended to JSONL. `margin_upstream_edit` generalises the margin programs of phase 3 to any layer and margin, and `MarginStepObjective` chooses whether each program minimises the step or the total change.
- `weight_space/validate_inverse_compiler_ablations.py`: new. Thirteen structural claims on small models, in six seconds.
- `weight_space/inverse_compiler_baselines_2026_12_03.json`: new. The raw records and observations of the runs.

## What was learned

The tables are in section 10 of [[Compositional Inverse Compiler]]. The facts below are the ones a later session would reuse.

- The KL penalty trades the protected divergence against the steps to meet the edits. Between λ 1e3 and 1e5 the divergence at `c_proj 6` fell from 4.9e-4 to 6.2e-6, the steps rose from 37 to 300, and at λ 1e5 one edit was left at a margin of 1.75. Every penalty left a protected logit change above 1.
- The augmented Lagrangian with multipliers updated every 25 steps and ρ multiplied by 10 on a slow decrease drove ρ to 1e11 or 1e12 within 300 steps, and the constraint norm stopped falling between 1e-2 and 1e-5. The best divergence was 9.4e-5.
- ROME at the paper's defaults could not meet the fifth edit at margin 2 at either layer, with the value search at its limit of 100 steps and its clamp at four times the norm of the value. MEMIT at the GPT-J value λ 15000 met three of five, and at λ 1500 met five at margin 2 and four at margin 6.
- The margin specification removed the calibration rounds at `c_proj`. The sequential quadratic programs of phase 3 minimise the norm of each step, and the norm of the total change is then not minimised. At margin 6 at `c_proj 6` they gave a change of norm 25.6, against 8.3 for the raised targets with 63 rounds. A sequential quadratic program that minimises the norm of the total change, by raising the bounds of each program by the margins of the change so far, gave 2.16 at margin 2 and 2.68 at margin 6 at `c_proj 6`, the smallest change and the smallest held-out divergence of every method with exact protection. It needed 20 and 62 iterations, 110 and 473 seconds.
- At 150 protected sentences the protected keys of `lm_head` have full rank 768, so `lm_head` cannot change without changing a protected logit. The compiler proves the refusal for both the margin and the whole target, and the closed form with no test gives a change of norm 1.4e14.
- LSQR over every protected logit of GPT-2 at `c_proj 11` reduced the watched residual by 2 per cent in 100 iterations and 318 seconds. The `K ⊗ I` preconditioner raised the reduction to 36 per cent in the same iterations. One dual step with the derived factor reduced it by 73 per cent in 9 seconds.
- On small models the explicit Jacobian of every protected output, solved as equations, meets the problem with a change no larger than the key-orthogonal one on 12 of 13 slots. Key orthogonality is sufficient for preservation and not necessary.
- A slot grabbed more than once is one parameter. A symmetry derivation that transforms one grabbed wire must transform every other grab of the slot at the same position, or it reports a transformation that changes the function. Section 10.3 of the note records the fix.
- Hand keys are harmless exactly where they span the derived keys: a slot read once at the model input, and a weight read twice at one key. On every other slot of the suite a person who misses one fact lets the outputs drift by 5e-4 to 9e-2.

## Negative results

Ranked by how likely the next person is to try them again.

1. Projected gradient was expected to be weaker than the compiler's dual step at matched keys. It is not. With the derived keys it gives the same protection on GPT-2 in 11 seconds and on every small slot. The compiler's step is faster per solve, and the difference matters only where the step is repeated or the problem is large.
2. Raising λ of the KL penalty to 1e5 did not reach a divergence of 1e-6 while meeting every edit at `c_proj 6`. At `c_proj 11` and `lm_head` it reached 1.7e-6.
3. The augmented Lagrangian did not reach 1e-6. The penalty growth of 10 per stalled update drove ρ to 1e12 within 300 steps, and the constraint norm then stopped falling. A slower growth or more steps was not tried.
4. ROME at the paper's defaults missed one of five edits at both layers at margin 2, and two of five at margin 6 after 8 calibration rounds and 1218 seconds. MEMIT at the paper's λ of 15000 missed two of five. λ 1.5e5 was pruned after λ 15000 missed.
5. The margin programs of phase 3 minimise the norm of each step. At margin 6 at `c_proj 6` they gave a change three times the norm of the raised-target solve. A program minimising the total change was written in this session, and at its first limit of 30 iterations it stopped at margin 5.88 at margin 6. The limit is now 80, and the run at 30 is kept in the scratch records as `p4_records_dropped_iteration_limit_30.jsonl`.
6. The least-norm margin change met 6 and 8 of the 15 paraphrases, where projected gradient met 14. A margin at the bare prompt places no requirement on the paraphrases, so the smallest change meeting it is a worse edit by that measure.
7. LSQR on Jacobian-vector products over every protected logit of GPT-2 does not converge in 100 iterations, and the explicit Jacobian, at 686 TB, cannot be formed.
8. The dual step with the derived keys on an infeasible problem raises a singular-matrix error rather than returning a compromise, which is correct behaviour for a blind run and was recorded as such.
9. The symmetry derivation fails on the Elman network, with `LoopBlockInModel`, and on the convolution, at the strided reindexing of the window `View`, so the symmetry ablation covers four slots.

## Verification

`python validations/run_validations.py weight_space/` with the two notes ran nineteen targets. Eighteen passed, among them every validator under `weight_space/`, the new ablations validator, the symmetry derivation, and the `imports`, `notebooks` and `calls` checks. `repository:vault` failed on the three `../tsncd` links of [[Diagram Viewer]], which failed before this session. `weight_space/validate_inverse_compiler_ablations.py` printed thirteen lines and `all ok` in six seconds on one thread. Among them, the hand keys of the Elman `Wrec` drift by 7.1e-3 against 0 for the derived keys, the balanced gauge reduces the spread of the edited output from 0.239 to 8.9e-16, the weight applied twice has no scaling generator and `D⁻¹ T D` moves its output by 24, and the blind closed form on spanning keys gives a change of norm 6.6e12 where the compiler refuses with a proof.

The GPT-2 parts ran on four cores between 04:16 and 07:56, 3 hours 40 minutes of wall time, one part at a time, each under `timeout 3000`. The largest resident memory was 5.6 GB, in the LSQR comparison. The raw records, 34 of them, and the 38 observations are in `weight_space/inverse_compiler_baselines_2026_12_03.json`, 96 KB. The records hold the test and validation metrics of every configuration, and the observations hold the small-model ablations, the compiler's refusals at `lm_head` and the row solvers.

The following were pruned. The KL penalty ran at one learning rate, 3e-4, per λ, where the sweep of 2026-12-02 ran two, and the all-parameters penalty was not extended. MEMIT at λ 1.5e5 was stopped after λ 15000 missed two edits. ROME at margin 6 ran at `c_proj 6` alone. The compiler at `lm_head` was not run at margin 6 or at 100 sentences. The augmented Lagrangian and the penalty at margin 6 ran at the configuration selected at margin 2. The symmetry ablation was not run on GPT-2.

## Gaps

[[Open Gaps]] is unchanged, because the inverse compiler keeps its open questions in [[Compositional Inverse Compiler]]. Opened there:

- A sequential convex program class in the compiler, for a margin on outputs nonlinear in the slot. The experiment script holds the program now.
- A symmetry derivation through a loop block and through a strided window `View`.
- A balanced gauge for the general linear groups of attention.
- A proof for the refusal of a slot whose keys it reaches, such as the Elman `Wrec`, which is refused with the implication sufficient alone.
- A GPT-2 slot whose derived keys differ from the input of one layer at fixed positions, so that the derivation is tested beyond the keys AlphaEdit would use.

## Follow-ups

1. Move the least-norm margin program into `compiler_passes` as the solver of `NONCONVEX` margins, with the derived key rows as its equality constraints.
2. Run the augmented Lagrangian with a penalty growth of 2 and 1000 steps, to see whether it reaches 1e-6.
3. Ablate the derived keys on a GPT-2 slot read inside attention, `W^{Q}` or `W^{V}`, where the keys are not the inputs of one layer.
4. Derive symmetries through loop blocks and windows, and measure the gauge on the recurrent and convolutional models.
