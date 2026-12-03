---
tags: [meta, log]
agent: Claude Opus 5.5, effort 10
date: 2026-12-02
---

# Affine Slots and Null-Space Edits

## Task

One of four parallel experiments on [[weight-space-programming]]. The requester asked whether the package can decide from the expression alone, for each grabbed parameter slot, whether a chosen wire is affine in that slot with the inputs and every other slot held fixed. Where it is, the requester asked for the closed-form null-space edit of AlphaEdit (arXiv 2410.02355) written as a morphism, checked with torch, and for a check that the same edit fails on a slot classified as nonaffine.

## Outcome

The classification works on every model tried. The feed-forward network gives `W1` nonaffine and `W2` affine. The encoder self-attention of `notebooks/classic/attention_is_all_you_need.py` gives `W^{Q}` and `W^{K}` nonaffine and `W^{V}` and `W^{O}` affine. A product of one projection with itself is nonaffine in its slot, and a product of two separately grabbed projections is affine in each. The single-key null-space edit is a morphism of **Br** built from contractions, a negation, a reciprocal and additions, given an orthonormal basis of the protected keys. The edit of several keys is a morphism of **Br** except for one matrix inverse, which torch computes. Every edit of an affine slot reaches its targets with an error below `2e-13` and changes protected outputs by less than `4e-13`, in double precision. The linearised edit misses its target by between 6 and 29 on every nonaffine slot.

## Features touched

- [[Show Grabbed Parameters]] — read, for the slots and their grabs
- [[Hypergraphs]] — read, for the leaves, wires and `Multigraph.template`
- [[Hypergraph to Morphism]] — used to cut a model down to the operations a wire depends on
- [[Numerics]] — used, for deciding that an `Arithmetic` formula is affine through its derivative
- [[Torch Compile]] — used to compile the models and the edit morphisms
- [[Invariants]] — followed, since every rule reads an operand by its position in the domain of the root

## Code changed

- `weight_space/registries/operand_linearity.py` — new. `WireDependence`, the rule table and decorator, and one rule per operator
- `weight_space/algebra/affine_slots.py` — new. `classify_slots`, `linear_fed_by_slot` and `morphism_producing_wire`
- `weight_space/algebra/null_space_edit.py` — new. `projected_keys`, `rank_one_edit`, `projected_gram` and `edit_from_inverse_gram`, each a morphism
- `weight_space/validate_affine_slots.py` — new validator, fifteen cases
- `obsidian/00-meta/logs/2026-12-02 Affine Slots and Null-Space Edits.md` — this log. The requester adds it to the index

## What was learned

The classification needs three outcomes per wire: constant, affine and nonaffine. A rule combines the outcomes of the operands in one of three ways. An addition or a view is jointly linear, so its result is affine when every dependent operand is affine. A contraction or a `Linear` is linear in each operand separately, so its result is affine only when exactly one operand depends on the slot. Every other operator gives a nonaffine result as soon as an operand depends on the slot. The rule reads the operands as the tuple of wires in the domain of the root, so a self-product written from one copied wire is seen as two dependent operands, which is the case named by the invariant on reading a `Broadcasted` by position.

An `Arithmetic` is affine when `differentiate(formula)` no longer contains the free input. The scaling `x / \sqrt{|k|}` of the attention scores is classified affine this way, and the softmax after it is what makes `W^{Q}` and `W^{K}` nonaffine.

`morphism_producing_wire` keeps the leaves that a wire depends on and converts them back with `hypergraph_to_morphism`. The result can be detaped and compiled, which gives the input of the edited `Linear` from the expression. The keys of `W^{O}` are computed this way through the whole attention core.

The null-space edit is the linearised edit for a `Linear`, whose Jacobian with respect to its weight is the key times the identity. The validator therefore tests the classification by the linearised edit, computed with `torch.autograd.functional.jacobian` and the null space of the Jacobian of the protected outputs. On `W2`, `W^{V}` and `W^{O}` the edit is exact, and on `W1`, `W^{Q}` and `W^{K}` it misses.

`torch_compile` cannot evaluate a size symbol such as `|k|`. The validator binds the sizes of the attention block with `term_utilities.generate_config.NumericConfig` before grabbing, as `notebooks/website/tutorial/check_gradients_in_torch.py` does.

A validator in a feature folder that holds an `algebra` package has to remove the folder from `sys.path`, as `caching/validate_caching.py` does. Otherwise `weight_space/algebra` stands in front of the top-level `algebra` and `para.processing.backprop` fails to import.

## Negative results

1. **Br** has no operator that inverts a matrix, solves a linear system or takes a pseudo-inverse. The edit of several keys needs `G⁻¹` for the Gram matrix `G = Q Uᵀ` of the projected keys, so `edit_from_inverse_gram` takes `G⁻¹` as an input and torch computes it. A second missing operator is an orthogonalisation such as QR or Gram–Schmidt, which the projection onto the complement of the protected keys needs. Both edit morphisms take an orthonormal basis `B` of the protected keys as an input. The single-key edit needs only the reciprocal of the scalar `qᵀ u`, which `Arithmetic<x^{-1}>` supplies.
2. With the network sizes `m = 4` and `f = 10`, the eight keys `ReLU(x W1)` had rank seven, so the two-key edit was infeasible and both the closed form and the linearised edit failed. A key is the image of a four-dimensional input, and the activation pattern of the ReLU did not raise the rank to eight. The sizes were raised to `m = 12` and `f = 16`. A feasibility test on the rank of the projected keys would report the case, and none was written.
3. A `j` axis of size one in `rank_one_edit` is summed by the final contraction. Passing several keys to it gives the sum of separate single-key edits, which is not the edit of several keys, so the morphism is only correct for one key.
4. Copying an array in `projected_gram` puts one axis `j` at both positions of `G`. The listing prints `R[j, j]`, and `torch_compile` compiles it correctly because it reads positions.

## Verification

`python validations/run_validations.py weight_space/validate_affine_slots.py weight_space/algebra/affine_slots.py weight_space/algebra/null_space_edit.py weight_space/registries/operand_linearity.py` ran five targets. The validator, `imports`, `calls` and `notebooks` passed. The `vault` check failed on the three `../tsncd` links in `obsidian/05-backends/Diagram Viewer.md`, which failed before this work. The validator printed:

```
  ok    ffn W2 rank-one morphism edit              target error 3.77e-15, protected change 1.41e-14
  ok    ffn W2 two-key morphism edit               target error 1.04e-14, protected change 3.02e-14
  ok    attention W^{O} two-key morphism edit      target error 1.52e-13, protected change 3.62e-13
  ok    ffn W2 linearised edit                     target error 2.37e-14, protected change 1.07e-14
  ok    ffn W1 linearised edit misses              target error 6.46e+00, protected change 6.51e+00
  ok    attention W^{O} linearised edit hits       target error 5.31e-14, protected change 5.02e-14
  ok    attention W^{V} linearised edit hits       target error 5.33e-14, protected change 1.71e-13
  ok    attention W^{Q} linearised edit misses     target error 2.86e+01, protected change 3.25e+01
  ok    attention W^{K} linearised edit misses     target error 2.65e+01, protected change 2.41e+01
all ok
```

## Gaps

No item of [[Open Gaps]] was opened or closed. The missing matrix inverse and orthogonalisation in **Br** are recorded here as negative results.

## Follow-ups

1. Add an operator that solves a small linear system, with its torch module and its reverse derivative, so the edit of several keys is one morphism.
2. Classify a target wire inside a loop block, which `classify_slots` now refuses with `LoopBlockInModel`.
3. Report a slot as affine on a subset of its entries, such as the rows of a weight that a selection reads, which the per-wire classification cannot state.
4. Extend the null-space edit to an affine slot that is not directly the weight of the target `Linear`, such as `W^{V}`, by writing the Jacobian from the derivative registry in place of torch.
