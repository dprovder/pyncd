---
tags: [meta, log]
agent: Claude Opus 5.5, effort 10
date: 2026-12-02
---

# Joint Degree of Several Slots

## Task

Experiment 5 of the weight-space work on [[weight-space-programming]]. The requester asked whether the package can decide from the expression alone whether a target wire depends on a set of grabbed slots jointly affinely, multilinearly with a degree and a list of cross terms, or nonlinearly. The classification was to be checked numerically and independently of the classifier. For a chain of `Linear`s, the requester asked for the product of the weights as a morphism, under which the target is affine, with the rank constraint that the product satisfies.

## Outcome

The classification is correct on all nine cases, and the numerical check agrees on every one. A wire carries the set of its monomials in the slots, and each monomial records the degree of each slot in it. The chain `x ↦ W2 W1 x` and the residual block `x + W2 W1 x` are multilinear of total degree 2 with the cross term `{W1, W2}`. The feed-forward network is nonlinear in `{W1, W2}` and jointly affine in `{W2}`. Attention is multilinear in `{W^V, W^O}`, nonlinear in `{W^Q, W^K}`, and multilinear in `{W^Q, W^K}` at the scores read by the softmax. Attention with a bias on its output projection is jointly affine in the weight and the bias of that projection. A product of one projection with itself has degree 2 in its single slot.

`product_slot_of_linear_chain` returns `M = W1 W2`, in the package's `[inputs, outputs]` order, as an `Einops` contracting the shared axis by position. A single `Linear` of `M` reproduces the chain to `3.6e-15`. The chain is affine in `M`, but `M` ranges over the matrices of rank at most `|f|`, so the target is affine on a set that is not a vector space.

## Features touched

- [[Show Grabbed Parameters]] — read, for the slot names, including the bias slot `bW^{O}`
- [[Hypergraphs]] — read, for the leaves and wires
- [[Numerics]] — used, for the degree of an `Arithmetic` formula by repeated differentiation
- [[Torch Compile]] — used to compile the models, the cut-down models and the product morphism
- [[Invariants]] — followed, since every rule reads an operand by its position, and met, in negative result 1

## Code changed

- `weight_space/registries/operand_degree.py` — new. `PolynomialDegree`, `NonlinearDependence`, the rule table and decorator, and one rule per operator
- `weight_space/algebra/joint_slot_degree.py` — new. `JointDependence`, `JointClassification`, `classify_joint_dependence`, `operand_of_operator`, `linear_chain_from_input` and `product_slot_of_linear_chain`
- `weight_space/validate_joint_slot_degree.py` — new validator, thirty cases
- `obsidian/00-meta/logs/2026-12-02 Joint Degree of Several Slots.md` — this log. The requester adds it to the index

## What was learned

The per-slot labels of [[2026-12-02 Affine Slots and Null-Space Edits]] extend to a set of slots once a wire carries a set of monomials. A jointly linear operator takes the union of its operands' monomials. A contraction or a `Linear` takes every product of one monomial from each operand, which adds the degrees. Every other operator is nonlinear as soon as one operand depends on the set. The degree of a slot is its highest exponent over the monomials, the total degree is the highest sum, and a cross term is the set of slots of any monomial holding two or more. The result is classified jointly affine at total degree 1, multilinear when no slot exceeds degree 1, and polynomial otherwise. The one-projection-squared case is the only polynomial one, and the name multilinear would be wrong for it.

An `Arithmetic` is a polynomial of degree `d` in its input when the `(d+1)`-th derivative from `differentiate_numeric` no longer mentions the free input. The rule tests up to degree four, and the scaling of the attention scores is found to be of degree one.

The numerical check fits the target along a random line `t ↦ f(θ + tΔ)` in the slot set at nine points in `[-1, 1]`. Every polynomial case fits at its predicted degree with a relative residual of `1.9e-16` to `2.7e-16`, and one degree lower leaves `0.15` to `0.64`. The nonlinear cases leave `1.3e-2` (feed-forward) and `7.7e-2` to `1.1e-1` (attention, `{W^Q, W^K}`) at degree four. The mixed second difference is `0.86` to `2.2` relative to the output for every predicted cross term, and `1.2e-16` for the weight and bias of the biased projection, which share no monomial. For the chain, the mixed difference equals `x ΔW1 ΔW2` to `8.9e-15`.

The change of variables applies to a chain of bias-free `Linear`s that starts at an input of the model and has nothing between its links. `linear_chain_from_input` walks from the target to the input and raises `NotALinearChain` at any other operation, so the residual block and the feed-forward network are refused. The product has rank 4 at `|m| = 12` and `|f| = 4`. Solving jointly in `M` is therefore a linear problem followed by a projection onto rank `|f|`, and the factorisation `M = W1 W2` is determined only up to an invertible map on `f`.

## Negative results

1. The first single `Linear` of the product was written `Linear : R[m] -> R[m]`. Its weight `R[m, m]` holds the axis `m` at both positions, and `torch_compile` evaluated it as a diagonal, so the output missed the chain by 17. The validator writes the `Linear` to a second axis `n` of the same size. The case is the one named by the invariant on manipulating a `Broadcasted` by position, met at a `Linear` built by hand.
2. The bias slot of `W^{O}` is called `bW^{O}`, because `parameter_name` prefixes the weight's name. A case written with `b^{O}` failed with `UnknownSlot`.
3. The monomial set over-approximates the polynomial, because two monomials can cancel in the arithmetic. No case here cancels, and the degree found is an upper bound.
4. The rule for an affine `Arithmetic` adds the constant monomial whether or not the formula has a constant term. The constant monomial changes no degree and no cross term.
5. The residual block is affine in the product `M` as `x + x M`, but `product_slot_of_linear_chain` refuses it, because the chain does not end at the target. The function covers bare chains alone.

## Verification

`python validations/run_validations.py weight_space/validate_joint_slot_degree.py weight_space/algebra/joint_slot_degree.py weight_space/registries/operand_degree.py` ran five targets. The validator, `imports`, `calls` and `notebooks` passed. The `vault` check failed on the three `../tsncd` links in `obsidian/05-backends/Diagram Viewer.md`, which failed before this work. The validator ends:

```
  ok    chain mixed difference is x ΔW1 ΔW2          error 8.9e-15
  ok    product slot gives the chain output          error 3.6e-15
  ok    product slot rank at most |f|                rank 4, |f| 4, |m| 12
  ok    single Linear affine in the product          jointly affine, total degree 1, degrees {WM:1}, cross terms []
  ok    line fit in the product                      fit residual 2.3e-16, one degree lower 3.6e-01
  ok    residual block is no Linear chain            NotALinearChain raised
  ok    ffn is no Linear chain                       NotALinearChain raised
all ok
```

## Gaps

No item of [[Open Gaps]] was opened or closed.

## Follow-ups

1. Find the product slot of a chain that sits inside a larger model, such as the branch of a residual block, by cutting the chain out of the graph rather than walking from the input.
2. Write the rank-`|f|` projection and the factorisation of an edited `M` back into `W1` and `W2`, so a joint edit in `M` can be applied to the model.
3. Detect a cancellation of monomials, for instance by evaluating the predicted degree numerically on one random line, before reporting a degree as exact.
