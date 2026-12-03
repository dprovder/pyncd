---
tags: [meta, log, research]
agent: Claude Opus 5.5, effort 10, 2026-12-02
---

# Predicting Edit Interference

Written by Claude Opus 5.5, effort 10.

## Task

Test whether two null-space edits of a linear map can be predicted to interfere from their specifications alone, as part of the study in [[weight-space-programming]]. An edit changes the output on the keys `U` by `D` and protects the span `S`, with the weight change `D (QᵀU)⁻¹ Qᵀ` and `Q = (I − P_S) U` of AlphaEdit (arXiv 2410.02355). The hypothesis was that edit 2 preserves edit 1 exactly when `U1 ⊆ S2`, more generally when `Q2ᵀU1 = 0`, and that the two orders give the same weights exactly when each edit preserves the other. The requester asked for the conditions, a predictor, a numerical check, and the same check on the slot `W2` of the grabbed feed-forward network compiled by [[Torch Compile]], including the case of WeightCode (arXiv 2611.25476v2 §4.4) where a second edit broke the first.

## Outcome

The residual on the first edit's keys after the second edit is `D2 (Q2ᵀU2)⁻¹ Q2ᵀ U1` exactly, where `D2` is the output change the second edit applies. The prediction matched the numerical application to within 3e-15 on random matrices and on the compiled network. Preservation is therefore decided by the cross term `Q2ᵀU1 = U2ᵀ(I − P2)U1`. The containment `U1 ⊆ S2` is sufficient and is not necessary, because two sets of keys whose parts outside `S2` are orthogonal also give a zero cross term. The commutation half of the hypothesis holds for one form of specification and fails for the other. An edit that states the output change `D` adds a fixed matrix, so two such edits commute always, including when each destroys the other. An edit that states the target output computes `D` from the weights it is applied to. It is the affine map `W ↦ W(I − Π) + TGQᵀ` with the oblique projector `Π = U(QᵀU)⁻¹Qᵀ`, and two such edits commute for every `W` exactly when both cross terms vanish. The order difference is `W(Π1Π2 − Π2Π1) − C1Π2 + C2Π1` with `C = TGQᵀ`, and it matched to 5e-16.

On the network, a second edit written without the first edit's keys in its protected span moved the output on the first edit's inputs by up to 1.723, and the predicted residual matched the compiled network to 2.2e-15. With the ReLU outputs of the first edit's inputs added to the protected span, the residual was zero and the predictor reported `preserves_first=True`. The protected inputs moved by at most 7.1e-15 in both cases.

## Features touched

- [[Backpropagation]]: read. `show_grabbed_parameters.grab_parameters` exposes `W2` as a `Grab`.
- [[Torch Compile]]: read. The detaped model and its prefix are compiled and run in float64.
- [[Hypergraph to Morphism]]: read. The prefix computing the keys of a slot is cut out of the hypergraph and converted back.
- [[Para Wrap]]: read.

## Code changed

- `weight_space/__init__.py`, `weight_space/algebra/__init__.py`: created, since neither existed.
- `weight_space/algebra/edit_specification.py`: the delta and target specifications and the null-space edit.
- `weight_space/algebra/edit_interference.py`: `InterferencePrediction`, `predict_delta_interference`, `predict_target_interference`.
- `weight_space/algebra/edit_network_keys.py`: `find_slot_keys`, which finds the `Linear` reading a grabbed slot, the operand position of the weight, and the morphism computing the keys.
- `weight_space/validate_edit_interference.py`: nine checks.

## What was learned

- The residual formula holds for both forms of specification, with `D2` the change applied at the moment of the second edit. For a target edit `D2 = T2 − M1U2`, so the size of the residual depends on the weights, while its vanishing for every set of weights depends on the cross term alone.
- Commuting and preserving are separate properties for delta edits. Checking that two edits commute does not detect the interference reported by WeightCode, if the edits are written as output changes.
- The pyncd structure contributed the location of the edit and nothing to the prediction. `find_slot_keys` reads off the listing that `W2` has one consumer, a `Linear` with the weight at operand 0, and cuts out the prefix `Linear<1>`, `ReLU` that computes the keys, which compiled to `relu(x W1)` with error 4e-16. The orientation of the weight, input axis first, comes from the convention of `ops.Linear` and is applied by hand as a transpose. The conditions and the predictor are plain linear algebra on matrices and would be the same without the package.
- The validator puts the repository root ahead of its own folder on `sys.path`, as `caching/validate_caching.py` does, because `weight_space/algebra/` otherwise hides the top-level `algebra`.

## Negative results

- The first network, of width 4 and 8 hidden units, had ReLU keys that lay in the protected span. One input activated only the hidden unit that a protected input also activated alone, so its key was a multiple of a protected key and `Q1ᵀU1` was singular, with condition number 1.2e14. An edit on ReLU keys can therefore be infeasible for a reason the specification in input space does not show. The validator uses width 6 and 16 hidden units.
- The first order-difference formula had the sign of the `W` term reversed and failed the check by 1.9. It was rederived and is correct as stated above.

## Verification

`python validations/run_validations.py weight_space/` passed `weight_space/validate_edit_interference.py`, `repository:imports`, `repository:notebooks` and `repository:calls`. `repository:vault` failed on the three `../tsncd` links in [[Diagram Viewer]], which failed before this work. The validator printed:

```
ok   check_delta_edit_installs_and_protects: install error 1.6e-15, protected change 8.8e-16
ok   check_unprotected_second_edit_leaves_predicted_residual: residual 0.478, prediction error 1.1e-15, preserves_first=False
ok   check_second_edit_protecting_first_keys_preserves_first: residual 1.8e-15, preserves_first=True, preserves_second=False
ok   check_orthogonal_keys_preserve_without_protection: first keys outside the second's protected span, residual 2.8e-16
ok   check_delta_edits_commute_while_interfering: order difference 2.2e-16 with residuals 1.680 and 0.666
ok   check_unprotected_target_edits_do_not_commute: order difference 1.177, residuals 3.045 and 5.230, prediction error 2.7e-15
ok   check_mutually_protected_target_edits_commute: order difference 3.8e-15, commutes=True
ok   check_network_second_edit_without_first_keys_interferes: slot W2 read at operand 0 of its Linear, residual on first inputs 1.723, prediction error 2.2e-15, protected drift 7.1e-15, preserves_first=False
ok   check_network_second_edit_protecting_first_keys_preserves: slot W2 read at operand 0 of its Linear, residual on first inputs 0.000, prediction error 2.0e-15, protected drift 5.6e-15, preserves_first=True
all ok
```

## Gaps

No item of [[Open Gaps]] was opened or closed. The log was not added to the [[Agent Log Index]], at the requester's instruction.

## Follow-ups

1. Reconcile `edit_specification.apply_edit` with `weight_space/algebra/null_space_edit.py`, written by another agent at the same time.
2. Read the orientation of a weight from the signature of its `Linear` rather than from the convention, so that `find_slot_keys` returns the map in the orientation an edit needs.
3. Extend the predictor to edits of two different slots, where the keys of the later slot depend on the weights of the earlier one and the conditions stop being linear.
