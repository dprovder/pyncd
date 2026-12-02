---
tags: [meta, log, research]
agent: Claude Opus 5.5, effort 10
date: 2026-12-02
---

# Inverse Compiler Rules and Architectures

Claude Opus 5.5, effort 10.

## Task

Phase 2 of the inverse compiler of [[Compositional Inverse Compiler]]. The request had two parts. Section 4 of the plan asked for the factored solver to be generalised by pullback and derivative-structure rules, each tagged with an `Implication`, for a biased `Linear`, a general `Einops` with the Kronecker factor read off the signature by position, a convolution window, tied weights and loop blocks, with a refusal where no rule can be stated, no full Jacobian and no Kronecker basis. It also asked whether the bottleneck of experiment 7 can be removed, for solver selection by cost and conditioning that phase 3 can call, and for a `LayerNorm` derivative rule only where one is needed. Section 7 asked for the same passes, with no solver written for one architecture, on a feed-forward network, a residual network, softmax attention, linear attention, a convolutional network and GPT-2. The decisive test was an unseen composition, a gated convolution feeding linear attention with a residual.

## Outcome

PLACEHOLDER_OUTCOME

## Features touched

- [[Compositional Inverse Compiler]]: extended, with section 8 appended.
- [[Backpropagation]]: read. No derivative rule was added.
- [[Torch Compile]]: read. It maps a `View` to an identity or a broadcast and binds no loop counter, so the new evaluator handles both.
- [[Linear Attention as a Fold over the Tokens]]: read, for `express_recurrent_form`, whose loop block the evaluator and the degree walk now enter.
- [[Advanced Axis Dynamics]]: read, for `move_reads_backwards.as_stride_morphism`, which gives the degree positions a reindexing reads.
- [[Invariants]]: every rule reads a `Broadcasted` by position, through its weaves and reindexings.

## Code changed

- `weight_space/inverse_compiler/registries/preservation_pullback.py`: rewritten. `KeyOrthogonality` states the key operands and the slot positions contracted against the key and passed to the result. Rules for a `Linear` weight and bias, an `Einops` operand at any position, and an `AdditionOp` summand. `ParameterArrayReader` for a `Linear` with no data operand.
- `weight_space/inverse_compiler/registries/slot_derivative_structure.py`: new. The Kronecker factor `K ⊗ I` of each reader, read from its operands at one input.
- `weight_space/inverse_compiler/algebra/expression_evaluation.py`: new. An evaluator of a grabbed pyncd expression that reads every operand through its reindexing, enters loop blocks, evaluates a grabbed `Linear`, and records or offsets the result of chosen operations.
- `weight_space/inverse_compiler/algebra/slot_reading.py`: new. The degree of every wire through loops, the readers of a slot through parameter arrays and loops, and the `SlotAnalysis` of phase 1 from them.
- `weight_space/inverse_compiler/algebra/factored_slot_step.py`: extended. The general slot problem, the dual Gauss–Newton step on the evaluator, its Jacobian by batched reverse passes, and conjugate gradients on matrix-free products.
- `weight_space/inverse_compiler/algebra/solver_selection.py`: new. Three solvers, their cost and memory estimates in a registry, and the choice within a memory budget.
- `weight_space/inverse_compiler/algebra/architecture_expressions.py`: new. Ten small expressions.
- `weight_space/inverse_compiler/processing/architecture_independent_passes.py`: new. The seven passes over the evaluator and the new rules.
- `weight_space/validate_inverse_compiler_architectures.py`: new. Twenty-four cases, one printed line each.
- `weight_space/experiment_inverse_compiler_architectures.py`: new. The bottleneck benchmark and the GPT-2 run.

No `data_structure/` type was changed.

## What was learned

PLACEHOLDER_LEARNED

## Negative results

PLACEHOLDER_NEGATIVE

## Verification

PLACEHOLDER_VERIFICATION

## Gaps

PLACEHOLDER_GAPS

## Follow-ups

PLACEHOLDER_FOLLOWUPS
