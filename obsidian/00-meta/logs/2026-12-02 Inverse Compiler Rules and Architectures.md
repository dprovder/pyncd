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

The general step and the seven passes now run on nine small architectures and on GPT-2 small, with no solver code written for any one of them. Each rule is stated by operand position, and each carries the implication `SUFFICIENT`. Every solvable case in the validator met its edit to 6e-10 or better and kept its protected outputs to 1.3e-14 or better. Every refusal was checked against the claim it makes. The gated convolution feeding linear attention with a residual was solved at its convolution weight and at its gate with no rule written for it. The dense matrix `M` of experiment 7 is gone. The dual step takes 1.9 s against 18.3 s for the structured solver at `W^{V}`, m=48, and 56 s against 266 s at m=512, on a shared machine where every time was 5 to 30 times larger than in experiment 7. It takes 1.6 s against 31.8 s for LSQR at `W1`. It failed on the Gaussian `W^{V}` at m=512, where it stopped at a residual of 5.6e-3. On GPT-2 the passes chose a dual step at the attention `c_proj` followed by a closed form at `lm_head`, met five factual edits to 7.1e-14 and kept twenty protected sentences to 3.6e-13 in float64. No derivative rule for `LayerNorm` was needed.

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

- A convolution needs no rule of its own. The weight of a convolution is read by an `Einops` or a `Linear` whose other operand is the result of a window `View`, so the key is the window, and the contraction rule finds the positions of the slot contracted against it from the degree positions read by the reindexing of each operand.
- The gain of a normalisation is a diagonal: `x[i_m] γ[i_m]` reads the degree position of `m` in both operands. The contraction rule therefore puts the position of `γ` on the key side and leaves no free position. The key of `γ` is `x` at its own position, so the slot matrix has one row per entry of `m` and one column.
- The restriction to changes orthogonal to the keys of the present weights stays sufficient when the slot reaches its own key, by induction over the order of the reads. The validator measured a drift of 0 for the recurrent weight of an Elman loop and 1.4e-17 for a weight applied twice in sequence. The present refusal of those slots is conservative.
- The dual change equalled the least-norm change of experiment 7 in norm at every `W^{V}` size where the dual converged. On `W1` it was 40 to 46 percent larger, because the key-orthogonal restriction removes every direction of the protected keys, where the least-norm solver keeps the protected outputs only to first order.
- A model that reads a slot once per token gives one protected key per token. A protected set of three sequences of four tokens spans a key space of twelve, and the problem is then refused with a proof. The validator uses one protected sequence for those models.
- `torch_compile` cannot evaluate a strided window or a loop block, so a numerical step over the pyncd expression needs the evaluator of `notebooks/caching/mamba/evaluate_numerically.py`. Adding offsets to the result of chosen operations gives the Jacobian in that result without cutting the expression.
- Two `Linear`s of one name have two uids. A slot is a name, and its wires are every uid carrying that name.

## Negative results

1. The dual on the Gaussian `W^{V}` at m=512 reached the limit of fifteen iterations with a residual of 5.6e-3, and its change had norm 1215 against 1521 for the least-norm change. The damping of `solver_execution.GAUSS_NEWTON_DAMPING` is too large for a normal matrix with that spread, and no other damping was tried. A damping scaled to the largest eigenvalue, or the conjugate gradient solver on the undamped system, is the next attempt.
2. The key Gram condition printed for GPT-2 was 1e33 for both `c_proj` weights. The projected edit keys at positions before the last lie almost entirely in the protected span, and the condition was taken over every singular value. It flagged a well-posed problem as ill-conditioned, and the program carries a wrong limit for it.
3. The first teacher problems used three protected inputs for every model. On attention, linear attention, the Elman loop, the GPT-2 block and the unseen composition, the protected keys spanned the key space, every teacher change was zero, and every problem was refused. The cases now use one protected sequence.
4. The first refusal check changed the slot orthogonally to the keys of the first reader only, and showed a drift. Orthogonal to the keys of every reader, the drift was zero, which is the induction of *What was learned*.
5. The first bottleneck run included LSQR on the Gaussian weights. On the shared machine one LSQR solve of 3000 iterations took over ten minutes, and the run was restarted without it, citing experiment 7.
6. The GPT-2 runs with `c_proj^{attn}`, `c_fc`, `lm_head` and the bias alone did not finish within the 3000 s limit of the script. The full-vocabulary output at every protected sentence is computed for the keys of every candidate and again for the verification.

## Verification

- `python weight_space/validate_inverse_compiler_architectures.py` printed 24 lines and `all ok`.
- `python weight_space/validate_inverse_compiler.py` printed `all ok` after the rewrite of the pullback registry.
- `python validations/run_validations.py` on the new modules, the experiment script and the two notes passed `validate_inverse_compiler.py`, `validate_inverse_compiler_synthesis.py`, `validate_inverse_compiler_architectures.py` and the `imports`, `calls` and `notebooks` checks. `repository:vault` failed only on the links into `../tsncd`, which is not checked out. An earlier run had failed `validate_inverse_compiler_synthesis.py` while phase 3 was editing its convex program, and it passed once that work had moved on.
- `python weight_space/experiment_inverse_compiler_architectures.py bottleneck` gave the tables of section 8.3 of [[Compositional Inverse Compiler]], with a peak resident memory of 2.48 GB.
- `python weight_space/experiment_inverse_compiler_architectures.py gpt2 <cache> 20` gave two rows before its time limit, with a peak resident memory of 2.15 GB.

## Gaps

Items 1, 2, 3 and 5 of the phase 2 list in section 7 of [[Compositional Inverse Compiler]] are answered, item 2 with a conservative refusal. Item 4, the `LayerNorm` derivative rule, was found unnecessary. Item 6, a degree pass in the model inputs, is open. [[Open Gaps]] was not edited.

## Follow-ups

1. Route every slot other than an unbiased `Linear` weight in `compiler_passes.FeasibilityPass` and `select_solution` through `architecture_independent_passes`, so that phase 3 programs can use the new rules. The phase 1 `FeasibilityPass` reads `find_slot_site`, which handles only the unbiased `Linear`.
2. A rule for a slot that reaches its own key, keeping the keys of the present weights and re-linearising them at each step.
3. The key Gram condition over the singular values of the watched rows alone.
4. A damping scaled to the normal matrix, for the Gaussian `W^{V}` at m=512.
5. Caching the protected outputs and keys across the candidates of one GPT-2 run.
