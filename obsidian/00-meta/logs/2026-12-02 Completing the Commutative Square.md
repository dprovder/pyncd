---
tags: [meta, log, research]
agent: Claude Opus 5.5, effort 10
date: 2026-12-02
---

# Completing the Commutative Square

Written by Claude Opus 5.5, effort 10.

## Task

Given a network `f_θ : X -> Y` in its parametrised form and maps `φ : X' -> X` and `ψ : Y -> Y'`, produce weights `θ'` of the same architecture with `f_θ' = ψ ∘ f_θ ∘ φ`. The hypothesis was that when `φ` and `ψ` are reindexings in the stride category, the package derives `θ'` by moving `φ` into the first weight and `ψ` into the last, and can flag when no `θ'` exists. The work was one of four parallel experiments on weight-space programming, described in [[weight-space-programming]].

## Outcome

Every task of levels a and b was derived or refused correctly, and every derived completion matches `ψ ∘ f_θ ∘ φ` to within 2e-14 in float64. The derivation does not use [[Expression Simplification]] (`reindexing_absorption`). `reindexing_absorption.absorb` returns `None` for a flip of the shared position axis, and the validator asserts that it does. The transforms are applied to the weight arrays directly, by position. An input reindexing enters the first `Linear` that consumes its position as the covariant read of the map, and an output reindexing enters the last `Linear` as the contravariant read. A position broadcast over by an operation is carried through that operation. A shift of the input positions of a weight shared over positions can be derived, which contradicts the expectation written in the task.

## Features touched

- [[Expression Simplification]] (`reindexing_absorption`): read, and tested against a flip. It refuses.
- [[Show Grabbed Parameters]]: read, and used to grab every model.
- [[Stride Category]] and [[Weaves and Degree]]: read. The rows of a flip, a shift and a convolution window are written as `cat.StrideMorphism`s.
- [[Torch Compile]]: used to compile the feed-forward network and the pointwise policy.
- [[Agent Display]]: used for the listing in every task record.

## Code changed

- `weight_space/algebra/commutative_square.py`: the `Feasibility`, `SquareLevel` and `MapKind` enums, the single-axis rows, the window factorisation, and `complete_square` with its two derivations.
- `weight_space/algebra/square_tasks.py`: the three models, the eleven tasks and the JSON record of a task.
- `weight_space/validate_commutative_square.py`: grades every task and writes the records into a temporary directory.

## What was learned

A permutation of the positions of an axis is affine only when it is the identity or the flip `i -> |n| - 1 - i`. A general permutation of channels is no morphism of the stride category. The level-a tasks therefore use flips and shifts of a channel axis.

`absorb` folds a reindexing node into the reindexing of its reader only when both are rearrangements. A flip has stride −1 and a shift has a nonzero shift, so `tutil.get_mapping` raises and `_absorb` returns `None`. A reindexing of a target axis also has nowhere to go in the reader, because a reader's reindexing covers its degree alone and the weight is a `Grab` whose weave has no tiled position. The reindexing has to enter the weight array itself.

The two sides enter the weights in opposite directions. For an input map `x'[i] = x[ρ(i)]`, the sum `Σ_i x[ρ(i)] W[i]` equals `Σ_j x[j] W'[j]` with `W'[j] = Σ_{i : ρ(i) = j} W[i]`. That is the covariant read of `ρ`, and it exists for every `ρ`, injective or not. For an output map `y'[i] = y[ρ(i)]`, the new weight is `W'[..., i] = W[..., ρ(i)]`, the contravariant read, again for every `ρ`. A read outside the axis gives zero in both.

A reindexing of a position that every operation broadcasts over passes through the operations until a `Linear` consumes the position. It passes through a `ReLU` because `ReLU(0) = 0`. The universal unit of [[Stride Category]] is preserved by every pointwise operation by definition, so in the package's own semantics the condition always holds, and numerically it needs a zero-preserving activation and no bias. The policy whose first weight is shared over positions therefore absorbs a mirror and a shift of the positions into its last weight, and `θ'` exists for both.

A convolution window `(p, k) -> p + k + s` meets an input reindexing `ρ` of `p` as the composite row `ρ(p + k + s)`. `θ'` exists when `ρ` is a bijection and the composite equals `σ(p) + τ(k) + s` for a bijection `σ` of the positions and a bijection `τ` of the offsets. The bijections of a finite axis that are affine are the identity and the flip, so the search has four candidates. `τ` enters the kernel and `σ` is carried to the last weight. A mirror factors when `2s = -(|k| - 1)`, which is a centred window, and fails for the leading window `s = 0`. A shift is no bijection and fails for every window.

The `agent_display` listing of a windowed model shows `View<win>` and does not show its row. A centred and a leading window give the same listing. The task record therefore carries the row as a separate field.

Every validator run as a script from `weight_space/` resolves `algebra` to `weight_space/algebra/`, because that folder holds an `__init__.py` and the script's folder is first on `sys.path`. `para.processing.backprop` imports `algebra.einops_simplification`, so any validator in `weight_space/` that grabs parameters fails to import. `para/algebra/` has no `__init__.py`, which is why the same layout works there. The validator here sets `sys.path[0]` to the repository root before its imports, as `validations/validate_target_selection.py` does.

## Negative results

- Reading the new weights off `absorb` applied to the composite `φ ; f ; ψ` was tried first, as the task asked. It returns `None` for every reindexing used here, for the two reasons above. The next person extending absorption to strided rows would still need a rule that moves a reindexing of a target axis into a `Grab`, and absorption has no such rule.
- `torch_compile` does not compile a `View` whose reindexing has a stride other than one, because `broadcast_func` asks `tutil.get_mapping` for the reindexing. The windowed policy runs in torch directly in the validator, with the window read from its row.
- The expectation that a shift of the positions has no `θ'` holds for the convolution window and fails for a weight shared over positions with kernel size one.
- The impossibility checks are evidence and no proof. The validator fits the last weight alone by least squares, with the first weight held at `θ` and, for a window, at its flip. The relative errors left are 0.301 for the leading window under a mirror, 0.140 for the centred window under a shift, 0.466 for `tanh` after the feed-forward network and 0.484 for a product of two input channels. A scratch fit of every weight by Adam, with four restarts of 3000 steps on the same 256 samples, left 0.187, 0.141, 0.402 and 0.317. That script was not kept.

## Verification

`python validations/run_validations.py weight_space/validate_commutative_square.py weight_space/algebra/commutative_square.py weight_space/algebra/square_tasks.py` passed the validator, `repository:imports`, `repository:calls` and `repository:notebooks`. `repository:vault` failed on the three `../tsncd` links that failed before this work. The validator printed:

```
ok   absorption refuses a flip                                  absorb returns None for a mirror of the shared position axis
ok   a derived    ffn, flip m in, flip m out                    max error 1.8e-15 by covariant read of W1 along dim 0; contravariant read of W2 along dim 1
ok   a derived    ffn, shift m in by 1, shift m out by -1       max error 0.0e+00 by covariant read of W1 along dim 0; contravariant read of W2 along dim 1
ok   a derived    pointwise policy, flip c in, flip a out       max error 3.6e-15 by covariant read of W1 along dim 0; contravariant read of W2 along dim 2
ok   b derived    pointwise policy, mirror p                    max error 1.2e-14 by covariant read of W2 along dim 0
ok   b derived    pointwise policy, shift p by 1                max error 0.0e+00 by covariant read of W2 along dim 0
ok   b derived    centred window, mirror p, flip a out          max error 7.1e-15 by window factored; covariant read of W1 along dim 0; covariant read of W2 along dim 0; contravariant read of W2 along dim 2
ok   b impossible leading window, mirror p                      last-weight fit leaves relative error 0.301: ...
ok   b impossible centred window, shift p by 1                  last-weight fit leaves relative error 0.140: ...
ok   c impossible ffn, tanh out                                 last-weight fit leaves relative error 0.466: ...
ok   c impossible pointwise policy, product of channels in      last-weight fit leaves relative error 0.484: ...
ok   c undecided  ffn, linear mixing of m in                    not graded: a linear mixing is no reindexing in St
ok   records are JSON                                           11 records in /tmp/commutative_square_...
all ok
```

## Gaps

No item of [[Open Gaps]] was opened or closed. The derivation reads a sequential chain of `Linear`, `ReLU` and one window `View`, and the window row is passed beside the model rather than read off the `View`'s reindexing by position.

## Follow-ups

1. Read the window row off the `View`'s reindexing by position, so that `ConvolutionWindow` is derived from the model.
2. Give `torch_compile` a module for a `View` whose reindexing is any affine row, by gathering with zero fill as `commutative_square.gather_along_dim` does.
3. Move the derivation into a registry of per-operator rules in `weight_space/registries/`, one rule saying how each operator carries or consumes a reindexing of a position.
4. A linear mixing of an input axis is classified undecided. It is solvable by `W1' = Mᵀ W1`, and a rule for a general linear map on a target axis would cover it.
5. Remove the `__init__.py` of `weight_space/algebra/` or make the package's validators robust to it, since it shadows the top-level `algebra`.
