---
tags: [meta, log]
agent: Claude Opus 5.5, effort 10
date: 2026-12-02
---

# Composing Edit Solvers

## Task

Experiment 8 on [[weight-space-programming]]. Given edit inputs with targets and protected inputs, the requester asked whether a planner can read the expression, choose which slots to edit and with which solver, and beat penalised fine-tuning on edit accuracy, protected drift and edit size. The request named four parts: a feasibility test for the affine closed form, a planner returning ordered steps, tasks on the feed-forward network and the encoder self-attention, and a comparison with Adam fine-tuning of every slot at penalties 1 and 100.

## Outcome

The feasibility test reports the ranks that decide the closed form, and it flags every infeasible task built for the purpose. The planner reaches the edit targets to 1e-11 or better and keeps the protected outputs to 9e-16 or better on four of the five tasks. Fine-tuning with 500 Adam steps leaves a protected drift between 1.8e-4 and 1.2e-2 on every task except the feasible feed-forward one, where the penalty of 1 fits edit and protected outputs together to 5e-12. On the fifth task the planner keeps the protected outputs exactly and misses the edit by 4.6e-2, because the target needs ReLU units at the edit inputs to switch on and a linearisation cannot see an inactive unit. The planner does not reduce the change at held-out inputs, and on the attention tasks it changes the weights by more than fine-tuning does.

## Features touched

- [[Show Grabbed Parameters]]: read, through `grab_parameters`
- [[Torch Compile]]: used through `structured_jacobian.compile_slot_factors`
- [[Invariants]]: followed, since the slot site and its activation are found by operand position
- `weight_space/algebra/affine_slots.py` and `weight_space/algebra/structured_jacobian.py`: imported and not edited

## Code changed

- `weight_space/algebra/solver_plan.py`: the feasibility test `affine_feasibility`, the planner `plan_edit`, the null-space bases of an upstream slot, the edit Jacobian, and the dataclasses and Enums of a plan
- `weight_space/algebra/solver_execution.py`: the closed-form correction, projected Gauss–Newton and projected gradient descent, and `execute_plan`
- `weight_space/algebra/solver_finetuning.py`: the penalised Adam baseline
- `weight_space/algebra/solver_tasks.py`: the five tasks
- `weight_space/validate_solver_plan.py`: the validator, 31 cases in about 11 s

## What was learned

The closed form at a slot writing the output is feasible exactly when the edit keys keep full row rank after the span of the protected keys is removed. The test reports four numbers: the rank of the protected keys, the rank of the edit and protected keys together, the rank of the projected edit keys, and the smallest singular value of the projection divided by the largest of the edit keys. The tolerance is 1e-6. The infeasible tasks show projected rank 0 with a relative value between 5e-17 and 9e-16, and the feasible ones show full rank with a relative value of 0.13 and 0.40.

An infeasible task at `W2` is built by putting forty protected inputs in a twelve-dimensional subspace of the sixteen input dimensions. Their thirty-two ReLU codes span every hidden direction, so every key at `W2` is in the protected span, while `W1` keeps four free input directions, 128 free entries. An infeasible task at `W^{O}` uses `h = 2` and `k = 2`, so two protected sequences of three tokens give six keys of size four and span every key.

The planner prefers the closed form at the affine slot whose `Linear` writes the output. When that is infeasible it scores each other slot by the edit residual left by the best linearised step inside its null space, and changes the slot with the smallest score. It uses the free input directions of a slot, the edits orthogonal to every protected activation, when there are any. Those edits keep the protected outputs to every order, not only to first order, because the activation of a slot does not depend on the slot itself. The first-order null space of `structured_jacobian`, recomputed at every iteration, is the fallback when no free input direction exists, and no task here reached it. A closed-form correction at the output slot then removes any protected drift through the least-norm solution on the protected keys, and removes the part of the edit residual outside the protected span.

The comparison, with seed 0, 500 Adam steps at learning rate 1e-2:

| task | method | edit residual | protected drift | held-out drift | ‖Δθ‖ | seconds | example passes |
|---|---|---|---|---|---|---|---|
| ffn feasible | planner: closed form on W2 | 2.7e-15 | 1.5e-15 | 3.0 | 2.21 | 0.002 | 30 |
| | fine-tuning λ=1 | 4.7e-12 | 5.1e-12 | 2.7 | 2.72 | 1.36 | 10016 |
| | fine-tuning λ=100 | 7.0e-3 | 1.2e-2 | 2.6 | 1.68 | 0.43 | 10016 |
| ffn infeasible, teacher 0.3 | planner: Gauss–Newton on W1, closed form on W2 | 1.0e-15 | 6.7e-16 | 0.12 | 0.18 | 0.007 | 284 |
| | planner with projected gradient | 5.1e-4 | 5.6e-16 | 0.079 | 0.15 | 0.34 | 15368 |
| | fine-tuning λ=1 | 2.4e-4 | 3.4e-3 | 0.11 | 0.33 | 0.54 | 42080 |
| | fine-tuning λ=100 | 8.4e-4 | 1.2e-3 | 0.11 | 0.23 | 0.40 | 42080 |
| ffn infeasible, teacher 2 | planner: Gauss–Newton on W1, closed form on W2 | 4.6e-2 | 8.9e-16 | 0.55 | 0.69 | 0.028 | 668 |
| | fine-tuning λ=1 | 3.9e-4 | 1.7e-3 | 0.57 | 0.78 | 0.36 | 42080 |
| | fine-tuning λ=100 | 1.7e-3 | 2.1e-3 | 0.41 | 0.55 | 0.37 | 42080 |
| attention feasible | planner: closed form on W^{O} | 2.2e-15 | 1.8e-15 | 3.4 | 3.03 | 0.002 | 18 |
| | fine-tuning λ=1 | 1.8e-3 | 1.1e-2 | 3.4 | 1.45 | 0.89 | 6006 |
| | fine-tuning λ=100 | 9.8e-3 | 4.0e-4 | 1.7 | 1.11 | 0.95 | 6006 |
| attention infeasible | planner: Gauss–Newton on W^{V}, closed form on W^{O} | 1.4e-11 | 3.3e-16 | 2.4 | 1.50 | 0.009 | 129 |
| | fine-tuning λ=1 | 4.0e-3 | 1.2e-3 | 1.3 | 1.00 | 1.41 | 9012 |
| | fine-tuning λ=100 | 1.2e-2 | 1.8e-4 | 0.94 | 0.72 | 1.20 | 9012 |

An example pass is one example through the model forward or backward. A feed-forward batch counts its rows, and a Jacobian of the edit outputs counts one backward pass per output entry and edit input.

The advantage of the planner rests on two facts. The closed form is exact at an affine slot writing the output, and the free input directions of an upstream slot keep the protected outputs exactly. Where both hold the planner is exact on both edit and protected outputs at a few hundred passes, where fine-tuning trades one against the other through the penalty. The planner minimises neither the change at held-out inputs nor the total weight change. Each step takes the least-norm change of one slot, so on attention it puts the whole edit into `W^{O}` or `W^{V}` and changes the weights by 1.5 to 3.0, against 0.7 to 1.5 for fine-tuning, with a held-out change up to twice as large.

## Negative results

1. Projected Gauss–Newton on `W1` stalls when the target needs a ReLU unit that is inactive at an edit input to switch on. With a teacher change of norm 2, nine units switch at the edit inputs, the linearised step leaves a relative residual of 0.12 from the first iteration onward, and the plan ends at 4.6e-2. The Jacobian of an inactive unit is zero, so re-linearising does not help. Fine-tuning reaches 3.9e-4 on that task, at a protected drift of 1.7e-3. A surrogate slope for inactive units in the step direction, with the line search on the true residual, was considered and not tried.
2. The first `closed_form_correction` used `pinv(Q Qᵀ)` with a tolerance relative to the largest eigenvalue of `Q Qᵀ`. When every edit key lies in the protected span, `Q` is rounding noise of order 1e-16, its own largest eigenvalue sets the scale, and the correction became 1e13. The correction now drops the singular values of `Q` below the feasibility tolerance times the largest singular value of the edit keys.
3. Projected gradient descent with an exact line search along the projected gradient reached 5.1e-4 in 400 iterations on a task that Gauss–Newton solves in three. The edit Jacobian here has at most 32 rows, so Gauss–Newton is cheap, and the planner chooses gradient descent only when the null dimension times the edit entries exceeds a million.
4. On the feasible feed-forward task, fine-tuning at λ = 1 fits both sets to 5e-12, because the model has 1024 weights for 160 output entries and an exact joint solution exists. The planner's advantage on that task is time and passes, not accuracy.
5. A `ParametrisedModel` passes an input tuple per example to `model_of`. The first infeasible task was built with a bare tensor in place of a tuple, and the error surfaced in `activation_rows` as a permute of a one-dimensional tensor.

## Verification

`python validations/run_validations.py weight_space/validate_solver_plan.py weight_space/algebra/solver_plan.py weight_space/algebra/solver_execution.py weight_space/algebra/solver_finetuning.py weight_space/algebra/solver_tasks.py` ran five targets. The validator, `repository:imports`, `repository:calls` and `repository:notebooks` passed. `repository:vault` failed on the three `../tsncd` links in [[Diagram Viewer]], which failed before this work. The validator printed 31 case lines ending in `all ok`, in 10.8 s.

## Gaps

No item of [[Open Gaps]] was opened or closed. The infeasibility found in [[2026-12-02 Affine Slots and Null-Space Edits]] is now detected before the edit is attempted.

## Follow-ups

1. Escape an inactive ReLU unit in the iterative step, by a surrogate slope in the direction or by a second step that targets the units whose activation the edit needs.
2. Add held-out drift or total weight change to the planner's objective, for example by distributing the closed-form edit over several affine slots in proportion to their key norms.
3. Plan several upstream slots in one step, which the free input directions allow since their protected activations do not depend on one another when neither feeds the other.
4. Exercise the first-order fallback on a slot with no free input directions, such as `W1` when the protected inputs span the input space.
