---
tags: [meta, log, research]
agent: Claude Opus 5.5, effort 10, 2026-12-02
---

# Inverse Compiler Specifications and Synthesis

Written by Claude Opus 5.5, effort 10.

## Task

Phase 3 of the inverse compiler of [[Compositional Inverse Compiler]]. The first part was the specification algebra. For each requirement kind the work had to give the feasible set, the linearisation, the conjunction and the solver class. The kinds are exact, partial, margin, probability, KL divergence, equivariance, preservation on samples and preservation on a domain. The work then had to show that a margin or probability specification removes the failure of experiment 10 with no watched set chosen by hand. The second part was multi-slot synthesis. It covered a joint edit where single slots fail, interference between sequential edits detected by experiment 2, symmetries handled by a gauge, a change of variables to the product `M = W1 W2`, and refusals with correct implications. Each was to be compared with single-slot, sequential and hand-written solutions. The parallel composition was to be implemented by summing dual normal matrices, and the work had to state which guarantees compose.

## Outcome

Every requirement kind now becomes rows on the stacked outputs. An affine kind gives equivalent rows and a convex kind gives tangent cuts, which are necessary. The rows of every decision slot are solved together as one least-norm program, whose dual matrix is the sum of the slots' dual normal matrices. Lawson and Hanson's active-set method solves the dual with row generation, and Kelley's cutting planes handle the convex kinds. The compiler derives the solver class from the forms and from the joint dependence of the outputs on the slots. It solves the jointly affine classes and refuses the nonlinear ones with no claim. A refusal from an infeasible working set is a proof when the rows are equivalent or necessary.

On the small counterpart of experiment 10 the margin specification gave ‖ΔW2‖ 10.17 and the probability bound gave 8.75. The whole target gave 12.24. The held-out KL fell from 0.13 to 0.068 and 0.051, and no watched set was chosen. The five multi-slot problems are solved or refused as the section *Specifications and multi-slot synthesis in phase 3* of [[Compositional Inverse Compiler]] tabulates. On GPT-2 small the margin specification removed the failure of experiment 10. After the upstream step the whole-target correction at `lm_head` had ‖ΔW‖ 112.8, and the margin correction over all 50257 tokens needed 4 rows and a change below 5e-4. An upstream step derived from the margin, with no watched set, met every margin with ‖ΔW‖ 7.446 against 8.762.

## Features touched

- [[Compositional Inverse Compiler]]: extended with a new section. The earlier sections are unchanged.
- [[weight-space-programming]]: read, for experiments 2, 9 and 10.
- [[2026-12-02 Predicting Edit Interference]]: its predictor `edit_interference.predict_target_interference` is reused for sequential composition.
- [[2026-12-02 Deriving Parameter Symmetries]]: its generators fix the balanced gauge, which is follow-up 3 of that log.
- [[2026-12-02 Joint Degree of Several Slots]]: `product_slot_of_linear_chain` supplies the product slot.
- [[2026-12-02 Two-Layer Edits of GPT-2]]: its setting and metric columns are reused by the GPT-2 experiment.
- [[Validation]]: a new validator, discovered by name.

## Code changed

- `weight_space/inverse_compiler/data_structure/output_constraint_rows.py`: created. It holds the rows, their sense, their implication, and the implication of a conjunction.
- `weight_space/inverse_compiler/registries/requirement_forms.py`: rewritten. It holds `SolverClass`, the `RequirementRule` registry with a rule per kind, and `solver_class_of`.
- `weight_space/inverse_compiler/algebra/least_norm_programs.py`: created. It holds the slot maps, the summed dual normal matrices, the active-set and cutting-plane programs.
- `weight_space/inverse_compiler/algebra/specification_programs.py`: created. It holds the evaluation layout, the protection strategies, the slot maps of the decision slots, and `solve_specification`.
- `weight_space/inverse_compiler/algebra/multi_slot_synthesis.py`: created. It holds the balanced gauge, the factoring of a product change, and the sequential interference.
- `weight_space/inverse_compiler/processing/program_composition.py`: created. It holds `compose_in_sequence`, which compiles the conjunction when interference is predicted.
- `weight_space/inverse_compiler/processing/compiler_passes.py`: the reformulation pass records the solver class. `select_solution` tries the product slot first, then the output-rows program, then the earlier rules. The balanced gauge wraps a program when the objective asks for it, and verification measures the violation of each kind.
- `weight_space/inverse_compiler/data_structure/solution_program.py`: additive. It adds five `SolverKind`s and three `RefusalGround`s.
- `weight_space/inverse_compiler/data_structure/inverse_problem.py`: additive. It adds the objective `LEAST_CHANGE_NORM_IN_BALANCED_GAUGE`, and `DistributionalSimilarity` joins the `Preservation` union.
- `weight_space/validate_inverse_compiler.py`: one phase 1 check changed. The probability bound at `W2` with spanned keys was refused for want of a solver. It is now refused with a proof, `OUTPUT_ROWS_INFEASIBLE` with implication necessary.
- `weight_space/validate_inverse_compiler_synthesis.py`: created, with 34 cases.
- `weight_space/experiment_inverse_compiler_specifications.py`: created. It runs the GPT-2 small experiment.

## What was learned

- A convex requirement written as tangent cuts gives a necessary relaxation. An infeasible cutting-plane solve is therefore a proof, and a feasible one is checked by running the model.
- With one slot that writes the output, key orthogonality is equivalent to preservation on samples and needs far fewer rows. With several slots it is only sufficient, because two slot changes can cancel on a protected output. The validator has a case where per-slot key orthogonality is refused and the joint rows succeed.
- The plain least-norm edit depends on the point of a positive-scaling orbit. Two points of one orbit gave edited functions that differ by 2.88 at held-out inputs. Balancing each generator so that the squared norms on its two sides are equal removes the dependence, to 6.7e-15.
- Two least-norm edits of one slot run in sequence are predicted exactly by experiment 2's cross term, to 5.1e-15. The conjunction compiled as one problem has the same ‖Δθ‖, 3.029, as the second edit written by hand to protect the first.
- Torch's multithreaded `eigh` and `lstsq` were about 300 times slower than one thread on this loaded machine: 17 s against 0.06 s for a 672 by 672 `eigh`. The validator and the experiment call `torch.set_num_threads(1)`.

## Negative results

1. In a pure linear chain `x W1 W2` the product slot adds no feasibility over a single slot. When the hidden size is at least the input size, `W2` alone reaches every change of `M`. When the rank binds, the least-norm `M` usually exceeds it and the compiler refuses with no proof. The change of variables is still correct, and its refusals carry the right implications. It was not shown to solve a problem that both single slots fail.
2. On the small model the margin specification gave only a modest reduction, ‖ΔW2‖ 10.17 against 12.24, because 19 margin rows were active. The probability bound gave the larger reduction.
3. Kelley's cutting planes with every cut kept stalled. Cuts that were close to parallel made the active set report infeasibility falsely. Keeping only the tight cuts did not help. Aggregating the cuts by their multipliers did.
4. Lawson and Hanson's method stalled on a multiplier of 5.5e-222 that never left the passive set. The fix sets the blocking index to zero exactly and treats multipliers below 1e-14 of the largest as zero.
5. Projecting keys off a basis that spans the key space left rounding of 1e-15. The active set then acted through that rounding and reported a solution with protected drift 4.4. `projected_off` now returns exact zeros when the basis spans.
6. A probability bound set at the smallest probability the whole target gives reached the target on only 2 of 5 GPT-2 edits, because a probability bound does not imply the top-1 rank. The margin is the specification that states the top-1 requirement.
7. The correction run peaked at 4.1 GB, a little above the 4 GB limit. Its measurement of each row holds the model, the reference logits and two weight changes together.
8. Local sequential quadratic programming for outputs nonlinear in the slots is not implemented in the compiler, so those classes are refused with no claim. The GPT-2 experiment writes one such program for the `c_proj` of layer 11 by hand.
9. Disjunction of specifications is not implemented.

## Verification

`python validations/run_validations.py weight_space/validate_inverse_compiler.py weight_space/validate_inverse_compiler_synthesis.py weight_space/inverse_compiler/` selected 7 targets. Six passed. `repository:vault` failed on the three known links into `../tsncd`. `validate_inverse_compiler.py` passed its 17 checks and `validate_inverse_compiler_synthesis.py` passed its 34.

The GPT-2 experiment ran in three parts at 100 protected sentences, with these results.

- At `lm_head` alone, the whole target reproduced experiment 9, with ‖ΔW‖ 7.622 and 5 of 5 edits. The margin gave ‖ΔW‖ 5.379, 5 of 5 edits, and held-out mean KL 2.2e-4 against 3.1e-4. The probability bound gave ‖ΔW‖ 3.970 and only 2 of 5 edits.
- After the `c_proj` 11 step of experiment 10, the whole-target correction reproduced the failure, with ‖ΔW‖ 112.781. The margin correction needed 4 rows of 251280 and a change below 5e-4. The probability correction needed a change of 0.015.
- The upstream step derived from the margin met every margin over the vocabulary to 7.6e-6 in two iterations, with ‖ΔW‖ 7.446 against 8.762 for the hand-picked watched set.

Protected drift was at most 4.5e-10 at every edited slot. Peak memory was 3.8 GB, 4.1 GB and 3.0 GB. The planned refusal at 150 protected sentences was not run.

## Gaps

- Phase 3 questions 1 to 4 of section 7 of [[Compositional Inverse Compiler]] are answered for jointly affine slots: the convex solver, the parallel composition, conjunction with the margin specification, and the canonical representative of a scaling orbit.
- Still open: a solver for the nonlinear classes, a solver for the multilinear class beyond the product slot of a chain, disjunction, and question 5, an image rule per operator.

## Follow-ups

1. Put local sequential quadratic programming into the compiler for the nonlinear class. Its step is the program here applied to the linearised rows, with a trust region or a halving line search. The GPT-2 experiment's upstream margin step is the hand-written form of that step.
2. Write the product slot for `{W^{V}, W^{O}}` of attention, where the multilinear class arises with a nonlinear prefix.
3. Implement a disjunction by a branch per disjunct, each with its own proof or program.
