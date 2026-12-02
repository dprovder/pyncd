---
tags: [meta, log]
agent: Claude Opus 5.5, effort 10
date: 2026-12-02
---

# Deriving Parameter Symmetries

## Task

Experiment 6 of the parallel experiments on [[weight-space-programming]]. The request was to find out whether the exact symmetries of a parametrised model can be derived from per-operator invariance rules, in the way derivatives are derived from per-operator derivative rules. The request asked for a registry of rules, a pass that returns the group of a grabbed model as a list of generators, numerical verification of every generator with negative controls, a decision on whether the experiment-4 invariance of `W^{Q}` is parametric or holds only on particular inputs, and a paragraph on compositionality.

## Outcome

The derivation returns the expected group for all six models and every derived generator keeps the output to within 7.4e-15 of its largest value in float64. The feed-forward network with ReLU has the hidden permutation and the positive scaling of the hidden position. With a sigmoid it has the permutation alone. The deep linear network has the general linear group of the hidden position. The RMSNorm without a gain between two `Linear`s has the orthogonal group, and with a gain it has the permutation applied to `W1`, `W2` and the gain. The encoder self-attention has three generators: the permutation of the heads on all four projections, an invertible map of `k` per head between `W^{Q}` and `W^{K}`, and a separate invertible map of `k` per head between `W^{V}` and `W^{O}`. The two maps of `k` are separate because the orbit is a set of wire positions and every operation is read through its own index variables. The four projections share one `k` axis object and the derivation never compares axes. The translation of the attention scores along the key position cannot be produced from the parameters, so the experiment-4 invariance of `W^{Q}` holds only on particular inputs.

## Features touched

- [[Invariants]]: read, for manipulating a `Broadcasted` by position. Every rule reads `einops_simplification.index_shapes`, so a `Linear` falls back to identifying positions by axis within its own operation only.
- [[Backpropagation]]: read, for `grab_parameters`.
- [[Torch Compile]]: used through `detape` with the slots as inputs, as in [[2026-12-02 Affine Slots and Null-Space Edits]].
- [[weight-space-programming]]: read, sections 4 to 6. The note was not edited, as requested.

## Code changed

- `weight_space/registries/symmetry_rules.py`: the registry of symmetry rules, one per operator, with `GroupKind`, `SlotAction` and the rule outcome.
- `weight_space/algebra/symmetry_derivation.py`: the closure of an orbit from a wire position, the index positions a generator varies along, the maximal generators of a model, the translation findings at softmax operands, and `refusal_at_slot`.
- `weight_space/algebra/symmetry_group_elements.py`: random group elements and their application to the weights in torch.
- `weight_space/validate_symmetry_derivation.py`: twenty-two cases, one line each.

## What was learned

A generator is the closure of a transformation inserted on one position of one internal wire. Each operation reached by the transformation either passes it to its result, cancels it against the inverse transpose on another operand of a contraction, or refuses it. The closure fails when it reaches an input or an output of the model. The kind of an orbit is the intersection of the kinds admitted by every operation in it, which is why the RMSNorm without a gain turns the general linear group of the deep linear network into the orthogonal group.

The head permutation of attention is found only because the score contraction keeps `h` in both factors. The rule for a kept index read by two factors admits a permutation alone and pulls the second branch into the orbit, so one generator acts on all four projections.

A generator that varies along another position, such as the per-head invertible maps, is found as a fixpoint. Every other position of the starting wire is a candidate index. A candidate is removed when some operation of the orbit reads it with the transformed variable, mixes values along it, or when some wire of the orbit does not carry it. The query position `x` is removed at `Linear<W^{Q}>`, because `W^{Q}` has no `x`.

The translation along the softmax position is parametric when the producer of the scores has an operand constant along that position. A classifier `Linear` with a bias has one, and the derived generator adds a constant to the bias. The score contraction of attention has none. With a key bias, an edit of `W^{Q}` whose query part is orthogonal to the column space of `W^{K}` in one head adds a constant to the scores, and that space is empty when `|m| >= |k|` and `W^{K}` has full rank. On given inputs the edits of `W^{Q}` per head that add one constant to the scores of each query form a space of dimension 4 on one sequence of 5 positions and dimension 0 on 8 sequences, at sizes x=5, m=6, h=3, k=4. The experiment-4 finding is therefore an invariance that holds on the protected inputs only.

The propagation is compositional in one sense and not in another. The kind of an orbit is the intersection of the kinds admitted by its operations, and the orbit is the closure of local rules over the wiring, so the group follows from the parts and the wiring. It does not follow from the groups of the parts taken one at a time. The head permutation is a joint transformation of three parallel branches and the output projection, and no branch alone has a symmetry on `h`. The per-head index of the invertible maps depends on every operation of the orbit, and is found by a global fixpoint. A translation passes a contraction only where a bias exists upstream, which is a fact about the producer and not about the softmax. A transformation of a wire that two consumers read must be accepted by both, so a copy joins the constraints of separate parts of the model.

## Negative results

1. The rules represent a symmetry as one map on one position of a wire. The sign flip that commutes with an odd activation such as tanh is not one of the five kinds, so the elementwise rule for a nonlinearity other than ReLU admits a permutation only, and a tanh network is reported with a smaller group than it has. The sign flip through a gained RMSNorm is missing for the same reason.
2. A translation of a hidden position followed by a `Linear` with a bias can be absorbed by subtracting the image of the constant from the next bias. The addition and contraction rules refuse a translation arriving at an operand, so that generator is not derived.
3. A generator inserted on a `Grab` wire duplicates one inserted on an internal wire, so only internal wires are tried, and orbits are compared afterwards to remove duplicates. The kinds of one orbit are compared by containment, and a permutation is dropped when an orthogonal or a general linear group was found on the same orbit.
4. A `View` has no rule, because a permutation through a strided view is not a permutation of the view's result, and `index_shapes` refuses a strided reindexing.

## Verification

`python weight_space/validate_symmetry_derivation.py` prints twenty-two lines and `all ok`. The relative changes under random elements are between 1.1e-16 and 7.4e-15, with general linear elements of condition number 100 and largest singular value 10, scalings between 0.1 and 10, and translations of magnitude 10. The rotation through the gained RMSNorm changes the output by 1.5 relative to its largest value, and the rules refuse it with "Normalize: the orthogonal group does not commute with this normalisation". A scaling with alternating negative entries through ReLU changes the output by 1.0.

`python validations/run_validations.py` on the four new files passes the validator and the `imports`, `notebooks` and `calls` checks. The `vault` check fails on three links into `../tsncd`, which fail without this change.

## Gaps

No item of [[Open Gaps]] was opened or closed.

## Follow-ups

1. Add a signed permutation kind, so that odd activations and a gained RMSNorm report their sign flips.
2. Let a translation pass a contraction into the bias of the next layer.
3. Use the derived generators as the canonical form that WeightCode's copied edits lacked, by fixing each generator with a chosen normalisation of the slots it acts on.
