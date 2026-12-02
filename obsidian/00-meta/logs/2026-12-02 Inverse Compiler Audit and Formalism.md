---
tags: [meta, log, research]
agent: Claude Opus 5.5, effort 10
date: 2026-12-02
---

# Inverse Compiler Audit and Formalism

Claude Opus 5.5, effort 10.

## Task

Phase 1 of a consolidation of the ten weight-space experiments of 2026-12-02. The hypothesis under test was that the compositional structure of a neural circuit contains enough information to derive specialised solution programs for constrained weight-space problems automatically. The requester asked for an audit of every result by its source, a categorical formulation of the inverse problem compared with the existing frameworks, a compiler of seven passes with a verdict on each, the theoretical limits, a minimal implementation in `weight_space/inverse_compiler/` with a fast validator, a research note and this log. The requester asked in particular whether the step of `factored_upstream_edit.py` can be derived from the expression without knowledge of GPT-2.

## Outcome

The hypothesis holds for one class of problems and fails as a general claim. The class is exact output equalities with preservation at sampled inputs or on a linear domain, where some decision slot is read by one `Linear` at a key that the slot does not reach. For that class the expression determines the program. A new pullback rule turns preservation into orthogonality to the protected keys, exactly and to every order, and the closed form or the dual Gauss–Newton step of experiment 10 follows by linear algebra. `weight_space/inverse_compiler/` derives both on a small feed-forward network through seven passes, refuses with a proof where the rank test says no solution exists, and leaves the classification unchanged under `h2m.recycle`. The general claim fails for three reasons stated in [[Compositional Inverse Compiler]]. Deciding feasibility in general is ∃ℝ-complete, so a complete compiler is impossible at any reasonable cost. The least-norm objective is not invariant under the derived symmetries that do not preserve the norm, so the problem depends on the representative of an orbit. Reachability through a normalisation needs the image of a map, and no rule computes one.

## Features touched

- [[weight-space-programming]]: extended with section 10 and a link.
- [[Compositional Inverse Compiler]]: new note.
- [[Backpropagation]]: read, for `grab_parameters` and the derivative registry, which lacks `LayerNorm` and `Normalize`.
- [[Invariants]]: followed. The classification compares no wire and no axis, and every rule reads operands by position.
- [[Hypergraph to Morphism]]: used, through `h2m.recycle` in the equivalence check.
- [[Torch Compile]]: used, through `structured_jacobian.compile_slot_factors`.
- The modules of `weight_space/algebra/` and `weight_space/registries/` were read and imported, and none was edited.

## Code changed

- `weight_space/inverse_compiler/data_structure/inverse_problem.py`: the eight requirement kinds, `Specification` and `InverseProblem`.
- `weight_space/inverse_compiler/data_structure/solution_program.py`: `Implication`, `AssumptionSource`, `GuaranteeScope`, `SolverKind`, `RefusalGround`, `SolutionProgram` and `Refusal`.
- `weight_space/inverse_compiler/registries/requirement_forms.py`: the form of each requirement kind as a constraint on outputs.
- `weight_space/inverse_compiler/registries/preservation_pullback.py`: the pullback of preservation onto a slot, with the rule for `Linear`.
- `weight_space/inverse_compiler/algebra/problem_classification.py`: the structural analyses, `ProblemClass` and `ProblemClassification`.
- `weight_space/inverse_compiler/algebra/factored_slot_step.py`: the dual Gauss–Newton step of experiment 10 for any isolated slot.
- `weight_space/inverse_compiler/processing/compiler_passes.py`: the pass interface, the state, the seven passes and the pipeline.
- `weight_space/validate_inverse_compiler.py`: 18 cases, about 3 s alone.
- `obsidian/06-practice/research/Compositional Inverse Compiler.md` and this log.

## What was learned

- A preservation constraint pulls back onto a slot exactly when the slot is read by one `Linear` whose key the slot does not reach. The model output at a protected input is then a function of the inputs, the other slots and the `Linear` result there, so keeping the result keeps the output to every order. The restriction is equivalent to preservation when the `Linear` writes the output, and sufficient otherwise.
- Sequential steps that each keep their protected keys compose into a program that keeps every protected output. Reaching the target and least norm do not compose sequentially.
- The step of `factored_upstream_edit.py` is derived by four rules and two results of linear algebra, listed in section 4 of the note. On the feed-forward network the first derived step equals the primal step of `solver_execution.gauss_newton_direction` to 3.4e-7, the difference left by damping two different normal matrices.
- The degree rules are exact where they say constant or affine and an upper bound otherwise, because each rule returns a superset of the true monomials.
- A probability bound and a divergence bound are convex in the outputs, so with outputs affine in the slots they give convex programs.
- Refusals split into proofs and non-proofs by the implication of the reformulation that failed. The refusal at `W2` alone, with protected keys spanning the key space, is a proof, because the `Linear` of `W2` writes the output.
- A domain guarantee needs an upper bound on the span of the keys over the domain. Witness points give only a lower bound, which proves infeasibility when it already spans the key space. A key equal to the model input gives the exact span.
- Permuting the hidden units moves the closed-form edit with the weights, and the edited function agrees to 3.6e-15. Rescaling them by positive factors gives an edit that meets the same constraints and differs by 2.26 at held-out inputs.

## Negative results

1. The first validator setting used a teacher change of norm 0.3 for the staged program and stalled at an edit residual of 3.3e-3. The linearised step left 3.6% of the residual, and one hidden unit at an edit input changed sign. A linearisation cannot switch an inactive ReLU unit on, as experiment 8 found. The solved cases use a teacher change of 0.05, and a case with a change of 2.0 checks that verification reports the miss while protection holds to 9.4e-16.
2. The validator first expected attention `W^{V}` to be classed `STAGED_KEY_ORTHOGONAL`. The output is affine in `W^{V}`, as experiment 1 found, so the class is `LINEAR_LEAST_NORM`. The closed form is not available there, because the `Linear` of `W^{V}` does not write the output, and the solver selection falls through to the dual step, which converges in one iteration on an affine problem.
3. The pullback rule first required the key to be constant in every decision slot. That refuses `W2` in `{W1, W2}`, because `W1` reaches the key of `W2`. The rule now reads the degree in the slot alone, and the analysis records which other decision slots reach the key, so a staged program changes those first.
4. `export.arxiv.org` is refused by the network proxy. The abstract pages and HTML versions at `arxiv.org` were read in its place.
5. The statement that ℝ with exponentiation is decidable under Schanuel's conjecture, by Macintyre and Wilkie, was written from memory and not re-read. The note marks it.

## Verification

`python weight_space/validate_inverse_compiler.py` prints 18 cases and `all ok`:

```
  ok    ffn W2 closed form solved end to end                       LINEAR_LEAST_NORM; 1. CLOSED_FORM_KEY_NULL_SPACE at W2; edit residual 1.3e-15, protected drift 1.8e-15
  ok    ffn {W1, W2} staged program solved end to end              STAGED_KEY_ORTHOGONAL; 1. FACTORED_PROJECTED_GAUSS_NEWTON at W1; 2. CLOSED_FORM_CORRECTION at W2; edit residual 4.4e-16, protected drift 4.4e-16
  ok    target needing a unit switched on: miss reported, drift kept target guarantee LOCAL_CONVERGENCE; edit residual 1.6e-02, protected drift 9.4e-16
  ok    factored dual step equals the experiment-8 primal step     relative difference 3.4e-07
  ok    ffn W2 alone refused, with a proof                         EDIT_KEYS_IN_PROTECTED_SPAN, EQUIVALENT, evidence {'protected key rank': 32.0, 'key size': 32.0, 'projected rank': 0.0, 'relative unreached change': 1.0}
  ok    ffn W2 under preservation on a subspace refused            DOMAIN_KEYS_SPAN_KEY_SPACE, domain key rank 32.0
  ok    ffn W1 under preservation on a subspace solved             1. FACTORED_PROJECTED_GAUSS_NEWTON at W1; guarantee WHOLE_DOMAIN_EXACT; drift at fresh domain points 6.7e-16, edit residual 5.6e-16
  ok    probability bound classified convex and not solved         CONVEX_IN_SLOTS, NO_SOLVER_FOR_PROBLEM_CLASS, proof False
  ok    ffn ['W1'] classification unchanged by recycle             STAGED_KEY_ORTHOGONAL
  ok    ffn ['W2'] classification unchanged by recycle             LINEAR_LEAST_NORM
  ok    ffn ['W1', 'W2'] classification unchanged by recycle       STAGED_KEY_ORTHOGONAL
  ok    attention W^{O} classified, and unchanged by recycle       LINEAR_LEAST_NORM, symmetry actions 2, key is model input False
  ok    attention W^{V} classified, and unchanged by recycle       LINEAR_LEAST_NORM, symmetry actions 2, key is model input True
  ok    attention W^{Q} classified, and unchanged by recycle       STAGED_KEY_ORTHOGONAL, symmetry actions 2, key is model input True
  ok    permuted hidden units give the same edited function        largest held-out difference 3.6e-15
  ok    scaled hidden units give another least-norm edit           largest held-out difference 2.26e+00, same projected rank 2
  ok    seven passes declare their semantics                       WITHIN_ALGEBRA, WITHIN_ALGEBRA, EXTENDS_ALGEBRA, SEPARATE_REPRESENTATION, SEPARATE_REPRESENTATION, SEPARATE_REPRESENTATION, SEPARATE_REPRESENTATION
all ok
```

`python validations/run_validations.py weight_space/` ran under a timeout of 590 s, which cut it after the targets below had finished. The machine was shared with other sessions, and `validate_two_layer_edit.py` took 577 s. The validators of affine slots, the commutative square, edit interference, symmetry derivation, joint degree, constrained edits, the inverse compiler, pretrained surgery and the two-layer edit passed, with `repository:imports`, `repository:calls` and `repository:notebooks`. `validate_solver_plan.py` and `validate_structured_jacobians.py` were then run alone and passed, in 376 s and 588 s. `repository:vault` failed on the three `../tsncd` links in [[Diagram Viewer]], which failed before this work. `validate_tuned_baselines.py` belongs to another session and was not run. No GPT-2 run was made.

## Gaps

No item of [[Open Gaps]] was opened or closed. The missing derivative rules for `LayerNorm` and `Normalize`, and the missing solve operator in **Br**, are recorded in the note.

## Follow-ups

1. Extend the pullback rule to a `Linear` with a bias and to `Einops`, and run the passes on the GPT-2 expression of experiment 9 with every `c_proj` as a candidate.
2. Register a solver for `CONVEX_IN_SLOTS`, starting with a margin on an affine output slot.
3. Replace the six least-norm implementations of section 1.2 of the note by `compiler_passes.closed_form_solve` and the dual step, and `operand_linearity` by `operand_degree`.
4. Add the parallel composition of jointly affine slots, by summing their dual normal matrices.
5. Fix a representative of each symmetry orbit before the least-norm solve.
