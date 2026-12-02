---
tags: [meta, log]
agent: Claude Opus 5.5, effort 10
date: 2026-12-02
---

# Structured Jacobians of Protected Behaviour

## Task

One of four parallel experiments on [[weight-space-programming]]. The request was to derive from the parametrised expression the Jacobian of a model's output with respect to one weight slot in factored form, to compute from the factors the null space of the outputs at a set of protected inputs, to compare it with the Jacobian from `torch.autograd.functional.jacobian`, to do so for W1 and W2 of a feed-forward network and for W^{V} and W^{O} of `encoder_self_attention()`, and to make an edit inside the null space.

## Outcome

The factored null space agrees with the explicit one for every slot tried, with the largest entry of the difference of the two projectors at 3.1e-10 and at or below 5.4e-13 for every affine slot. A random edit projected into the null space of an affine slot changes the protected outputs by at most 2.6e-14 at an edit as large as the weight itself, while it changes outputs at other inputs by 10 or more. For W2 at m=48, f=192 and 24 protected inputs, the factored projector takes 0.003 s and 36,864 stored entries, and the explicit Jacobian takes about 5 s and 10.6 million entries. The encoder self-attention compiles once the size symbol in its score scale is replaced by an integer.

## Features touched

- [[Backpropagation]]: read, for `grab_parameters` and `forward_backward`. The downstream map was obtained by compiling the remainder of the model and taking a forward-mode derivative in torch, and `forward_backward` was not used.
- [[Derivatives]]: read.
- [[Torch Compile]]: used to compile the model, the prefix that computes the activation, the consuming `Linear` alone, and the remainder after it.
- [[Invariants]]: the consuming `Linear` and its activation are found by operand position, and the input positions of the weight are counted from the target of the activation's weave.

## Code changed

- `weight_space/algebra/structured_jacobian.py`: the flattened parametrised model, the site of a slot, the compiled factors, the factored Jacobian, the null space of the protected outputs, and the explicit Jacobian for comparison.
- `weight_space/validate_structured_jacobians.py`: thirteen cases, one line each.

## What was learned

A slot written by `grab_parameters` is the operand at position 0 of exactly one `Linear`, and the activation is the operand at position 1. The first `len(target of the activation weave)` positions of the weight are its input positions and the rest are its output positions. The Jacobian of the slot output with respect to the weight is the activation tensored with the identity on the output positions. The Jacobian of the model output is that factor followed by the derivative of the remainder of the model at the slot output.

Let `A` stack the activation at every protected input and broadcast position, and let `V` be an orthonormal basis of its row space. The null space splits in two. An edit whose input side is orthogonal to `V` leaves every slot output unchanged, and has dimension `(|in| - rank A) |out|`. The rest are the edits `V C` with `C` in the null space of `M`, the downstream derivative applied to `A V C`. `M` has `rank(A) |out|` columns, and is not formed when the slot output is a model output, because the downstream map is then the identity and `M` is injective. The identity case is read off the graph, as the slot output wire lying in the codomain.

| slot | weight positions | downstream map | null dimension | projector difference |
|---|---|---|---|---|
| ffn W2, m=6 f=10 n=4 | [f] -> [m] | identity | 36 | 9.2e-16 |
| ffn W1 | [m] -> [f] | ReLU mask then W2 | 44 | 8.7e-16 |
| attention W^{V}, x=3 m=12 h=2 k=4 n=2 | [m] -> [h, k] | softmax-weighted sum then W^{O} | 52 | 5.4e-13 |
| attention W^{O} | [h, k] -> [m] | identity | 24 | 1.0e-12 |
| attention W^{Q} | [m] -> [h, k] | softmax derivative, weighted sum, W^{O} | 82 | 3.1e-10 |

For W^{V} the downstream map is not injective, and four of the 52 null directions lie in the row space of `A`. An edit restricted to those four directions also keeps the protected outputs to 2.6e-14.

For W1 an edit in the row-space part of the null space keeps the protected outputs to 3.6e-15 at scales 1e-4 and 1e-2 of the weight's norm and changes them by 6.6 at scale 1. The ReLU is piecewise linear, so the first-order null space is exact until a hidden unit at a protected input changes sign. For W^{Q} the change is 2.9e-11 at scale 1e-2 and 8.8e-6 at scale 1. The scores are linear in W^{Q}, and a softmax is unchanged by adding a constant to every score of one query, so most of the first-order null space of W^{Q} is an exact invariance. The remaining error grows faster than linearly, which the validator checks.

`fd.deep_reconstruct` applies its function to a tuple field as a whole, so a recursive rewrite of a numeric has to recurse into tuples as well as into terms. A first version that recursed only into `nm.Numeric` parts left the `content` of a `Multiplication` unchanged.

## Negative results

- Running `python weight_space/validate_structured_jacobians.py` directly puts `weight_space/` at the front of the import path, and `weight_space/algebra/` then hides the package's top-level `algebra`, so `notebooks/classic/attention_is_all_you_need.py` fails to import `algebra.einops_simplification`. The validator removes its own folder from the path, as `weight_space/validate_edit_interference.py` written beside it does. Renaming `weight_space/algebra/` would remove the need.
- `torch_compile.numeric_torch` raises on the `FreeNumeric` `|k|` in the score scale `x / \sqrt{|k|}` of attention. The module replaces every size symbol inside an `ops.Arithmetic` formula by an integer before compiling, matching the symbol by its name. A rewrite keyed by the size symbol's uid would be safer.
- With x=3, h=2 and k=3 and two protected sequences, the activation of W^{O} has six rows and six columns and full rank, so the null space was empty and normalising a zero edit gave NaN. The validator uses k=4.
- The validator first required a finite edit of W^{Q} to change the protected outputs by more than 1e-5 at scale 1, and it changed them by 8.8e-6, for the reason given above. The check was replaced by the test that the change grows faster than linearly.
- `M` is built by one forward-mode derivative per column, `rank(A) |out|` calls in a Python loop. `torch.func.vmap` over the columns was not tried.

## Verification

`python validations/run_validations.py weight_space/validate_structured_jacobians.py weight_space/algebra/structured_jacobian.py` runs five targets. The validator, `repository:imports`, `repository:calls` and `repository:notebooks` pass. `repository:vault` fails on the three `../tsncd` links in [[Diagram Viewer]], which were failing before this work. The validator prints all thirteen cases as ok, including:

```
ffn W2 cost at m=6 f=10 n=4      factored 0.000 s, 100 entries; explicit 0.004 s, 1440 entries
ffn W2 cost at m=24 f=96 n=12    factored 0.001 s, 9216 entries; explicit 0.169 s, 663552 entries
ffn W2 cost at m=48 f=192 n=24   factored 0.003 s, 36864 entries; explicit 6.062 s, 10616832 entries
```

The factored entries count the two orthonormal bases on the input positions. The explicit entries count the Jacobian.

## Gaps

No item of [[Open Gaps]] was opened or closed. `operations_reaching` assumes the leaves of a graph come in an order where every producer precedes its consumers, which `leaf_splicing.all_leaves` gave for both models. A model with a loop block would need the loop body treated as one operation.

## Follow-ups

1. Derive `M` from the backward pass of the remainder through `forward_backward`, so that the downstream map is an expression rather than a compiled function.
2. Combine the null spaces of several slots, for an edit that changes W^{V} and W^{O} together.
3. Treat the exact invariances of the softmax as a symmetry in the sense of section 5 of [[weight-space-programming]], and separate them from the first-order null space.
