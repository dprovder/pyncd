---
tags: [meta, log]
agent: Claude Opus 5.5, effort 10
date: 2026-12-02
---

# Constrained Edits without the Jacobian

## Task

Experiment 7 on [[weight-space-programming]], following [[2026-12-02 Structured Jacobians of Protected Behaviour]] and [[2026-12-02 Affine Slots and Null-Space Edits]]. The request was to minimise the squared norm of a change of one or more weight slots so that the model reaches targets at edited inputs and keeps its outputs at protected inputs, with three solvers. The structured solver uses the factors derived from the expression. The matrix-free solver uses only forward-mode and reverse-mode derivatives of the compiled model. The explicit solver forms the Jacobian. The three were to be compared at four sizes of W2 of a feed-forward network and of W^{O} and W^{V} of the encoder self-attention, and W1 was to be edited by Gauss-Newton iterations. Experiment 4 had compared the factored form against a materialised Jacobian, and the request named that comparison weak.

## Outcome

All three solvers agree on the edit to between 1e-15 and 1.2e-10 relative to its norm wherever all three converge, and every converged edit meets every constraint to 5e-11 or better. The structured solver is 10 to 240 times faster than the matrix-free solver on W2 and W^{O}, where the downstream map is the identity. On W^{V} it is slower than the matrix-free solver from m=128 upwards when the weights are orthogonal, by 3.5 times at m=256 and 18 times at m=512, because it forms and factorises a dense `M` of side `18 m`. With Gaussian weights, the Jacobian of W^{V} has a condition number of about 4e4 at m=48, and LSQR stops at a relative residual of 0.08 to 0.14 after 3000 iterations at every size, while the structured and explicit solvers reach 1e-12. Gauss-Newton on W1 reaches 1e-15 in four iterations for a target shift of 0.1. The matrix-free solver is 8 to 46 times faster there. For a target shift of 1.0 neither solver reaches the targets.

## Features touched

- [[weight-space-programming]]: read, section 6.
- [[Torch Compile]]: used through `structured_jacobian.compile_slot_factors`. `torch.func.linearize`, `torch.func.vjp` and `torch.func.vmap` all work on the compiled modules.
- [[Invariants]]: the output positions of the slot's `Linear` are read from the target of its output weave, by position.
- [[Backpropagation]]: read, for `grab_parameters`.

## Code changed

- `weight_space/algebra/constrained_edit.py`: the problem, the three solvers, LSQR, Gauss-Newton, and the constraint residuals.
- `weight_space/algebra/constrained_edit_problems.py`: the random feed-forward and attention problems, with Gaussian or orthogonal weights.
- `weight_space/validate_constrained_edit.py`: six cases at small sizes.
- `weight_space/benchmark_constrained_edit.py`: the tables below. The validator does not run it.

## What was learned

When the slot output is a model output, the Jacobian is the stacked activation `A` tensored with the identity on the output entries. The least-norm problem then splits into one problem per output entry, and every one shares `A`. One least-squares factorisation of `A`, of `1.25 n` rows and `|in|` columns, solves all of them. LSQR sees the same structure as repeated singular values. It converges in at most as many iterations as `A` has distinct singular values, which measured 33 to 53 for W2 and 21 for W^{O}. Each iteration evaluates the whole model forward and backward, so the matrix-free solver is slower by that number of passes and not by a larger factor.

When the downstream map is not the identity, the structured solver writes the change as `V C`. `V` spans the row space of `A`, and `C` solves `M C = r`. For W^{V} with one edited and two protected sequences of six tokens, `M` has `18 m` rows and `18 h k` columns, which is square when `h k = m`. The solver forms `M` with one forward-mode derivative per column, batched by `torch.func.vmap`, and factorises it densely, so its time grows as `m³`. `M` is formed from the derived downstream factor, and the factor is applied column by column with no use of its own structure. The downstream map of W^{V} is the attention matrix of each head tensored with the head's block of W^{O}, which a further structured solver could use.

Batching the columns of `M` with `torch.func.vmap` takes 0.40 s at m=48, against 1.62 s for the per-column loop of `structured_jacobian.downstream_on_row_space`, and the two agree exactly.

The matrix-free solver depends on the conditioning of the Jacobian, and the structured solver does not, because it factorises directly. With Gaussian weights the Jacobian of W^{V} at m=48 has singular values from 16.8 to 4.1e-4. W^{O} alone has a condition number of 205 there. The minimum-norm edit then has norm 90 against a weight of norm 7. With orthogonal weights LSQR converges in 246 to 577 iterations.

Gauss-Newton on W1 takes the step `Δ ← Δ + J⁺ r` from the model linearised at the current weights. The ReLU makes the model piecewise linear in W1, so a step is exact when no hidden unit at a constrained input changes sign. For a target shift of 0.1, the sign changes per iteration were 91, 28, 2 and 0 at m=48, and the fourth step reached 1e-15 with no protected drift. The structured and matrix-free iterations changed the same units at every step. For a target shift of 1.0, the sign changes fell to zero after eleven iterations with the edit residual at 1.9 and the protected drift at 0.3. The model is then linear on the piece it has reached, and the least-norm system on that piece has no exact solution. The least-squares step is zero, so the iteration stays there. An earlier run with another draw stopped at an edit residual of 0.75 with no protected drift.

The structured Gauss-Newton step for W1 is slow. `M` has `rank(A) f` columns, 5,760 at m=48 and 10,240 at m=64, and a dense least-squares solve of it at each iteration takes 2 to 10 s. The matrix-free step takes about 100 LSQR iterations of a small network.

The peak memory column reads the resident set of the process from `/proc/self/status` after resetting its peak through `/proc/self/clear_refs`. The allocator reuses memory already held by the process, so a small allocation reads as 0 MB, and only the large rows are informative: 1.3 GB for the structured W^{V} at m=512, about 860 MB for the explicit Jacobian at m=128, and under 200 MB for every matrix-free solve.

### Affine slots

Times are medians of three runs. The difference is relative to the explicit edit where it was computed and to the structured edit otherwise. The feed-forward sizes give `n` protected rows and `n/4` edited rows. The attention problems have six tokens, two protected sequences and one edited sequence.

| slot | sizes | solver | time (s) | peak RSS (MB) | difference | edit residual | protected drift | LSQR iterations |
|---|---|---|---|---|---|---|---|---|
| W2 | m=48 f=192 n=24+6 | structured | 0.002 | 5 | 1.3e-15 | 1.3e-15 | 1.8e-15 | |
| W2 | m=48 f=192 n=24+6 | matrix-free | 0.132 | 151 | 9.9e-11 | 5.6e-12 | 2.4e-11 | 33 |
| W2 | m=48 f=192 n=24+6 | explicit | 3.410 | 320 | 0 | 1.3e-15 | 1.8e-15 | |
| W2 | m=128 f=512 n=64+16 | structured | 0.005 | 0 | 0 | 2.1e-15 | 2.3e-15 | |
| W2 | m=128 f=512 n=64+16 | matrix-free | 0.154 | 6 | 1.0e-10 | 1.3e-11 | 1.6e-11 | 45 |
| W2 | m=256 f=1024 n=128+32 | structured | 0.025 | 0 | 0 | 2.0e-15 | 2.2e-15 | |
| W2 | m=256 f=1024 n=128+32 | matrix-free | 0.250 | 40 | 1.1e-10 | 1.7e-11 | 1.7e-11 | 49 |
| W2 | m=512 f=2048 n=256+64 | structured | 0.084 | 15 | 0 | 2.3e-15 | 2.9e-15 | |
| W2 | m=512 f=2048 n=256+64 | matrix-free | 1.350 | 171 | 1.2e-10 | 1.7e-11 | 2.0e-11 | 53 |
| W^{O} | m=48 h=4 k=12 | structured | 0.002 | 0 | 1.2e-15 | 8.9e-16 | 6.7e-16 | |
| W^{O} | m=48 h=4 k=12 | matrix-free | 0.339 | 1 | 2.9e-11 | 2.2e-11 | 1.5e-11 | 21 |
| W^{O} | m=48 h=4 k=12 | explicit | 0.233 | 0 | 0 | 6.7e-16 | 8.9e-16 | |
| W^{O} | m=128 h=4 k=32 | structured | 0.002 | 0 | 1.5e-15 | 1.6e-15 | 1.8e-15 | |
| W^{O} | m=128 h=4 k=32 | matrix-free | 0.482 | 0 | 1.6e-14 | 2.1e-14 | 9.6e-15 | 21 |
| W^{O} | m=128 h=4 k=32 | explicit | 12.454 | 865 | 0 | 1.6e-15 | 2.0e-15 | |
| W^{O} | m=256 h=8 k=32 | structured | 0.008 | 0 | 0 | 2.2e-15 | 4.0e-15 | |
| W^{O} | m=256 h=8 k=32 | matrix-free | 0.376 | 0 | 1.2e-15 | 2.4e-15 | 4.0e-15 | 21 |
| W^{O} | m=512 h=8 k=64 | structured | 0.014 | 0 | 0 | 2.2e-15 | 2.4e-15 | |
| W^{O} | m=512 h=8 k=64 | matrix-free | 0.339 | 26 | 1.3e-15 | 2.2e-15 | 2.2e-15 | 21 |
| W^{V} Gaussian | m=48 h=4 k=12 | structured | 0.356 | 3 | 7.4e-11 | 9.4e-13 | 8.0e-13 | |
| W^{V} Gaussian | m=48 h=4 k=12 | matrix-free | 4.081 | 4 | stopped at relative residual 0.14 | | | 3000 |
| W^{V} Gaussian | m=48 h=4 k=12 | explicit | 0.295 | 0 | 0 | 1.4e-12 | 2.1e-12 | |
| W^{V} Gaussian | m=128 h=4 k=32 | structured | 1.139 | 28 | 1.4e-11 | 1.3e-13 | 1.1e-13 | |
| W^{V} Gaussian | m=128 h=4 k=32 | matrix-free | 4.703 | 0 | stopped at relative residual 0.12 | | | 3000 |
| W^{V} Gaussian | m=128 h=4 k=32 | explicit | 12.490 | 864 | 0 | 1.0e-13 | 1.3e-13 | |
| W^{V} Gaussian | m=256 h=8 k=32 | structured | 6.379 | 324 | 0 | 2.5e-13 | 1.8e-13 | |
| W^{V} Gaussian | m=256 h=8 k=32 | matrix-free | 7.206 | 0 | stopped at relative residual 0.10 | | | 3000 |
| W^{V} orthogonal | m=48 h=4 k=12 | structured | 0.442 | 0 | 1.8e-13 | 1.7e-14 | 1.1e-14 | |
| W^{V} orthogonal | m=48 h=4 k=12 | matrix-free | 0.688 | 0 | 1.6e-11 | 2.0e-11 | 2.0e-11 | 316 |
| W^{V} orthogonal | m=48 h=4 k=12 | explicit | 0.246 | 0 | 0 | 1.1e-14 | 1.9e-14 | |
| W^{V} orthogonal | m=128 h=4 k=32 | structured | 1.243 | 40 | 8.0e-14 | 5.6e-15 | 3.4e-15 | |
| W^{V} orthogonal | m=128 h=4 k=32 | matrix-free | 0.807 | 0 | 6.9e-11 | 1.3e-11 | 3.5e-11 | 246 |
| W^{V} orthogonal | m=128 h=4 k=32 | explicit | 12.987 | 864 | 0 | 4.3e-15 | 7.0e-15 | |
| W^{V} orthogonal | m=256 h=8 k=32 | structured | 5.367 | 312 | 0 | 2.0e-12 | 1.0e-12 | |
| W^{V} orthogonal | m=256 h=8 k=32 | matrix-free | 1.552 | 0 | 6.8e-12 | 4.9e-11 | 1.1e-11 | 506 |
| W^{V} orthogonal | m=512 h=8 k=64 | structured | 51.411 | 1318 | 0 | 1.6e-14 | 8.4e-15 | |
| W^{V} orthogonal | m=512 h=8 k=64 | matrix-free | 2.812 | 0 | 2.0e-11 | 2.4e-11 | 2.5e-11 | 577 |

The explicit solver was skipped wherever its Jacobian alone would exceed 2 GB: W2 from m=128, and W^{O} and W^{V} from m=256. The Gaussian W^{V} at m=512 was dropped from the script to keep it under ten minutes. In an earlier run it took 51.3 s for the structured solver, and LSQR stopped at a relative residual of 0.08.

### Gauss-Newton on W1

| sizes | target shift | solver | time (s) | iterations | edit residual | protected drift | sign changes per iteration | LSQR iterations per step |
|---|---|---|---|---|---|---|---|---|
| m=48 f=192 n=24+6 | 0.1 | structured | 8.54 | 4 | 1.3e-15 | 2.2e-15 | 91, 28, 2, 0 | |
| m=48 f=192 n=24+6 | 0.1 | matrix-free | 1.09 | 4 | 1.6e-15 | 3.1e-15 | 91, 28, 2, 0 | 100, 107, 106, 102 |
| m=48 f=192 n=24+6 | 1.0 | structured | 29.66 | 15, the limit | 1.9 | 0.3 | 650, 475, 1514, 1004, 702, 676, 491, 253, 132, 41, 14, then 0 | |
| m=48 f=192 n=24+6 | 1.0 | matrix-free | 3.89 | stopped in the first step at relative residual 0.039 | | | | 3000 |
| m=64 f=256 n=32+8 | 0.1 | structured | 41.78 | 4 | 1.3e-15 | 2.7e-15 | 129, 46, 5, 0 | |
| m=64 f=256 n=32+8 | 0.1 | matrix-free | 0.91 | 4 | 1.1e-14 | 2.2e-14 | 129, 46, 5, 0 | 115, 119, 119, 119 |

## Negative results

1. The structured solver loses to the matrix-free solver on W^{V} at m=256 and above, and on every Gauss-Newton step for W1. In both cases `M` is formed densely from the downstream map applied one column at a time, so its side grows with the number of constrained outputs, and the factorisation dominates. The speedup on W2 and W^{O} comes from the Kronecker factor `A ⊗ I` alone. Where the downstream map is not the identity, the derived factors in their present form give no advantage beyond robustness.
2. Craig's method, conjugate gradients on `J Jᵀ y = r` carried in `Δ = Jᵀ y`, was the first matrix-free solver. On the Gaussian W^{V} at m=48 its residual grew to 18 times the right-hand side within 5000 iterations. It was replaced by LSQR, which still stops at a residual of about 0.1 on that problem. A preconditioner or a Golub-Kahan iteration with reorthogonalisation would be the next attempt. Reorthogonalisation stores one vector of the size of the weight per iteration, up to the rank of the Jacobian, which is close to the memory of the explicit Jacobian.
3. With m=6 and f=16, the linearised problem for W1 had no exact solution at the first step, and LSQR could not converge. An edited row whose number of active hidden units is below m cannot reach an arbitrary target to first order. The validator uses f=32.
4. The peak resident memory does not resolve allocations smaller than the memory the process already holds. `tracemalloc` does not see the tensors of torch at all, so it was not used.
5. The first benchmark run, with the Gaussian W^{V} at m=512 and both target shifts at m=64, ran beyond twenty minutes and was cut by its timeout. The structured Gauss-Newton edit at m=64 with a shift of 1.0 took 316 s over its thirty iterations.

## Verification

`python validations/run_validations.py weight_space/validate_constrained_edit.py weight_space/algebra/constrained_edit.py weight_space/algebra/constrained_edit_problems.py weight_space/benchmark_constrained_edit.py` ran five targets. The validator, `repository:imports`, `repository:calls` and `repository:notebooks` passed. `repository:vault` failed on the three `../tsncd` links in [[Diagram Viewer]], which failed before this work. The validator printed:

```
  ok    ffn W2 m=6 f=10                                  structured 6.3e-16, matrix-free 1.0e-12 from explicit; largest constraint residual 4.5e-13
  ok    attention W^{O}                                  structured 1.0e-15, matrix-free 4.7e-12 from explicit; largest constraint residual 2.4e-12
  ok    attention W^{V}                                  structured 9.3e-13, matrix-free 2.2e-11 from explicit; largest constraint residual 3.0e-11
  ok    ffn W1 Gauss-Newton, structured                  1 iterations, edit residual 1.3e-15, protected drift 3.3e-16, sign changes [0]
  ok    ffn W1 Gauss-Newton, matrix-free                 1 iterations, edit residual 1.1e-13, protected drift 7.5e-13, sign changes [0]
  ok    attention W^{V} and W^{O} together, linearised   matrix-free 3.3e-11 from explicit
all ok
```

`python weight_space/benchmark_constrained_edit.py` ran in 8.5 minutes and printed the tables above.

## Gaps

No item of [[Open Gaps]] was opened or closed. The structured solver handles one slot. Two slots are solved together only by the matrix-free and explicit solvers, and the validator checks them linearised on W^{V} and W^{O}, which are jointly bilinear.

## Follow-ups

1. Write the downstream map of W^{V} as the attention matrix of each head tensored with the head's block of W^{O}, and solve the least-norm problem through those two factors rather than through a dense `M`.
2. Precondition LSQR with the structured factor `A`, which the matrix-free solver can apply cheaply, and measure whether the Gaussian W^{V} then converges.
3. Combine the structured Gram matrices of several slots, `Σ J_i J_iᵀ`, for an edit of several affine slots solved in the dual.
4. Detect the piece of W1 on which the Gauss-Newton iteration has stopped, and report that the linearised system on that piece is inconsistent, instead of running to the iteration limit.
