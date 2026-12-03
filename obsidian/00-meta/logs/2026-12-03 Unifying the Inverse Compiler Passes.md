---
tags: [meta, log, research]
agent: Claude Opus 5.5, effort 10
date: 2026-12-03
---

# Unifying the Inverse Compiler Passes

Claude Opus 5.5, effort 10.

## Task

Fix three problems left by phase 2 of the inverse compiler. The first is that phases 1 and 3 ran in `processing/compiler_passes.py` while phase 2 ran in `processing/architecture_independent_passes.py`. The second is that the key Gram condition was taken over every singular value and reported 1e33 on GPT-2. The third is that a slot whose key it reaches, such as the recurrent weight of an Elman loop, was refused with no implication although a change orthogonal to its unedited keys keeps the protected outputs.

## Outcome

`compiler_passes.compile_inverse_problem` is the one entry point, and `architecture_independent_passes.py` was deleted. Every slot with a pullback rule at every read goes through `slot_reading`, `general_slot_problem`, `general_gauss_newton_edit` and `select_slot_solver`. The programs of phase 3 run on the evaluator. The key Gram condition is taken over the used span. A slot whose key it reaches is accepted with the implication sufficient and is solved. All three validators pass.

## Features touched

- [[Compositional Inverse Compiler]], sections 8.1, 8.4, 8.5 and a new section 9
- [[weight-space-programming]]

## Code changed

- `weight_space/inverse_compiler/processing/compiler_passes.py` was rewritten as the single pipeline. It holds the passes, the programs of rows, the product slot, the balanced gauge, the staged step and the verification, on `expression_evaluation.EvaluatedModel`.
- `weight_space/inverse_compiler/processing/architecture_independent_passes.py` was deleted.
- `weight_space/inverse_compiler/processing/program_composition.py` reads its keys through `compiler_passes.slot_keys`.
- `weight_space/inverse_compiler/registries/preservation_pullback.py` states the induction, and `KeyOrthogonality.key_reaches_slot` records a key reached by the slot. The `Linear`, `Einops` and `AdditionOp` rules no longer raise for such a key.
- `weight_space/inverse_compiler/algebra/slot_reading.py` refuses a read whose other operand is the slot itself, through `reader_refused_at_own_operand`.
- `weight_space/inverse_compiler/algebra/factored_slot_step.py` lost the phase 1 step, `factored_slot_problem` and `gauss_newton_slot_edit`. `general_gauss_newton_edit` reads the edit keys again at every iterate through `problem_read_again`, and accumulates the change of the slot.
- `weight_space/inverse_compiler/algebra/solver_selection.py` computes `key_gram_condition_on_used_span` from `used_singular_values`, with the tolerance `USED_SINGULAR_VALUE_RELATIVE_TOLERANCE`, equal to `solver_plan.FEASIBILITY_RELATIVE_TOLERANCE`.
- `weight_space/inverse_compiler/algebra/specification_programs.py` and `least_norm_programs.py` build a slot map from the stacked key rows when the reader writes the output through a `Linear`, and a dense map in matrix coordinates otherwise.
- `weight_space/inverse_compiler/algebra/problem_classification.py` lost the phase 1 slot analysis.
- `weight_space/inverse_compiler/algebra/architecture_expressions.py` gained `contracted_parameter_network`, a slot read by an `Einops`.
- `weight_space/validate_inverse_compiler.py`, `validate_inverse_compiler_synthesis.py` and `validate_inverse_compiler_architectures.py` call the single pipeline. The architectures validator gained the cases listed under Verification.
- `weight_space/experiment_inverse_compiler_architectures.py` calls `compile_inverse_problem` and prints the condition over the used span.

## What was learned

The induction for a slot whose key it reaches needs three things. The keys are computed with the unedited weights at every protected input and at every occurrence of the read. Each key is computed before the read that uses it. A change orthogonal to every such key then leaves the first read unchanged, so every later key is unchanged, and so on along the order of the reads. The induction gives sufficiency alone. It gives no first-order equivalence and no claim about which edits are reachable inside the restricted subspace. A read of `W W` has no key computed before it and stays refused with no implication.

The protected keys are unchanged under an admissible change, so the admissible subspace is fixed for the whole solve, and only the edit keys need reading again at each iterate. The derivative `J` is taken in offsets on the reader results, so it holds the paths through every later key, and the sum over reads of `J_i (K_i ⊗ I)` is the total derivative along the chain.

The condition over every singular value counts directions that the solve never inverts. Keys with exact zero rows and rows inside the protected span gave 3.1e62 over every value and 4.5 over the used span. The cut at 1e-6 of the largest unprojected singular value is the cut that `projected_least_norm_solution` applies, so the condition describes the solve.

Unifying the pipelines changed four existing results. Softmax attention `W^{V}` and linear attention `WK` are linear in the output and now go to the program of output rows rather than the dual step, with residuals 9.4e-15 and 4.8e-14. The final gain of the transformer block is affine in the output and is now refused by the program of rows with the implication equivalent, which is a proof. The least-squares solution of those rows misses by a relative 0.90. The probability bound on linear attention `WO` is now refused by the cutting planes with the implication necessary, which is a proof, and the protected keys of `WO` span its key space.

## Negative results

GPT-2 was not run after the change of the condition, so the condition it reports over the used span is not measured. The 1e33 figure remains the only GPT-2 measurement.

Reading the edit keys again at every iterate costs one forward pass per edit input per iteration. The cost is spent on every slot, including those whose key does not reach them, where the keys are constant. Skipping the re-read when `key_reaches_slot()` is false was not tried.

The first version of the probability case reported "protected keys span False", because it read a feasibility entry that the program of rows never fills. The case now computes the rank of the protected keys directly, which is 6 of 6.

A boolean parameter on the statement helper of `preservation_pullback` was written and then replaced by `induction_clause`, under the rule against boolean parameters.

## Verification

`python validations/run_validations.py` over the three validators, `weight_space/inverse_compiler/` and the experiment ran seven targets. Six passed. `repository:vault` failed on the three `../tsncd` links of `Diagram Viewer.md`, which were failing before this session.

New cases in `weight_space/validate_inverse_compiler_architectures.py`, every one through `compile_inverse_problem`:

| case | result |
|---|---|
| residual `W5`, weight of a biased read-out | closed form, residual 4.4e-16, drift 4.4e-16 |
| residual `{W5, b5}` | output rows, residual 4.4e-16, drift 8.9e-16 |
| `P`, read by an `Einops` | dual, residual 4.4e-12, drift 8.9e-16 |
| Elman `Wrec`, inside a loop block, key reached through the state | dual, residual 6.7e-16, drift 0.0 |
| weight applied twice | dual, residual 4.4e-16, drift 3.5e-17 |
| orthogonal change of `Wrec` and of the weight applied twice | drift 2.2e-16 and 3.3e-16 |
| recurrent `Wout`, protected keys spanning | refused, equivalent, a proof |
| recurrent `Wrec`, protected keys spanning | refused, sufficient, no proof |
| condition with zero and in-span rows | 4.5 over the used span, 3.1e62 over every value |
| condition with a ratio of 10^5.5 | 1.0e11, flagged |
| `Wrec` with one exact zero key row | condition 8.2 |
| gated convolution into linear attention | `Wconv` residual 6.4e-11, `{Wgate, WV}` residual 8.9e-12 |

`weight_space/validate_inverse_compiler.py` and `validate_inverse_compiler_synthesis.py` printed the same values as before the change. The dual step equals the primal step of `solver_plan` on the feed-forward `W1`.

## Gaps

- The condition over the used span on GPT-2 is not measured.
- A read of the slot at its own operand, `W W`, is refused with no implication, and no rule handles a quadratic read.
- The edit keys are read again at every iterate even when they are constant.

## Follow-ups

1. Run `weight_space/experiment_inverse_compiler_architectures.py gpt2` with one decision set to measure the condition over the used span.
2. Read the edit keys once when no reader of the slot has `key_reaches_slot`.
