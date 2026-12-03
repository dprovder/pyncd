'''Predicting whether two null-space edits interfere, from their specifications.

Written by Claude Opus 5.5, effort 10.

The edits are those of `edit_specification`. Write `G = inv(Q.T @ keys)` and
`Π = keys @ G @ Q.T` for an edit. `Π` is the oblique projector that fixes the
keys and sends the protected span to zero.

When a second edit is applied after a first, the second edit adds
`D2 @ G2 @ Q2.T` to the weights, and on the keys of the first edit it adds
`D2 @ G2 @ Q2.T @ U1`. That product is the residual error on the first edit's
keys, and it vanishes whenever `Q2.T @ U1` does. The cross term `Q2.T @ U1` is
`U2.T @ (I - P2) @ U1`, so it vanishes when `U1` lies in the protected span of the
second edit, and also when the parts of `U1` and `U2` outside that span are
orthogonal.

A delta edit adds a fixed matrix, so two delta edits give the same weights in
either order, whether or not either preserves the other. A target edit is the
affine map `W -> W @ (I - Π) + T @ G @ Q.T`. The two orders differ by
`W @ (Π1 @ Π2 - Π2 @ Π1) - T1 @ G1 @ Q1.T @ Π2 + T2 @ G2 @ Q2.T @ Π1`, which is zero
for every `W` exactly when both cross terms `Q1.T @ U2` and `Q2.T @ U1` are zero.
'''
from dataclasses import dataclass

import numpy as np

import weight_space.algebra.edit_specification as edit_specification

Matrix = edit_specification.Matrix


@dataclass(frozen=True)
class InterferencePrediction:
    '''`residual_on_first_keys` is the change of the output on the first edit's
    keys made by applying the second edit after the first, and
    `residual_on_second_keys` the change on the second edit's keys made by
    applying the first edit after the second. `order_difference` is the weights
    after first-then-second minus the weights after second-then-first.'''
    preserves_first: bool
    preserves_second: bool
    commutes: bool
    residual_on_first_keys: Matrix
    residual_on_second_keys: Matrix
    order_difference: Matrix


def key_crossing(
        later: edit_specification.EditSpecification,
        earlier: edit_specification.EditSpecification) -> Matrix:
    '''`Q_later.T @ U_earlier`, which is zero when the later edit leaves the
    earlier edit's keys alone.'''
    return edit_specification.edit_directions(later).T @ earlier.keys


def oblique_projector(specification: edit_specification.EditSpecification) -> Matrix:
    return (specification.keys
            @ edit_specification.key_gram_inverse(specification)
            @ edit_specification.edit_directions(specification).T)


def residual_on_earlier_keys(
        output_changes_of_later: Matrix,
        later: edit_specification.EditSpecification,
        earlier: edit_specification.EditSpecification) -> Matrix:
    '''`D_later @ G_later @ Q_later.T @ U_earlier`.'''
    return (output_changes_of_later
            @ edit_specification.key_gram_inverse(later)
            @ key_crossing(later, earlier))


def is_negligible(matrix: Matrix, tolerance: float) -> bool:
    return bool(np.max(np.abs(matrix), initial=0.0) <= tolerance)


def predict_delta_interference(
        first: edit_specification.DeltaEditSpecification,
        second: edit_specification.DeltaEditSpecification,
        tolerance: float = 1e-9) -> InterferencePrediction:
    residual_on_first_keys = residual_on_earlier_keys(
        second.output_changes, second, first)
    residual_on_second_keys = residual_on_earlier_keys(
        first.output_changes, first, second)
    return InterferencePrediction(
        preserves_first=is_negligible(residual_on_first_keys, tolerance),
        preserves_second=is_negligible(residual_on_second_keys, tolerance),
        commutes=True,
        residual_on_first_keys=residual_on_first_keys,
        residual_on_second_keys=residual_on_second_keys,
        order_difference=np.zeros(
            (first.output_changes.shape[0], first.keys.shape[0])))


def target_order_difference(
        weights: Matrix,
        first: edit_specification.TargetEditSpecification,
        second: edit_specification.TargetEditSpecification) -> Matrix:
    first_projector = oblique_projector(first)
    second_projector = oblique_projector(second)
    first_constant = (first.target_outputs
                      @ edit_specification.key_gram_inverse(first)
                      @ edit_specification.edit_directions(first).T)
    second_constant = (second.target_outputs
                       @ edit_specification.key_gram_inverse(second)
                       @ edit_specification.edit_directions(second).T)
    return (weights @ (first_projector @ second_projector
                       - second_projector @ first_projector)
            - first_constant @ second_projector
            + second_constant @ first_projector)


def predict_target_interference(
        weights: Matrix,
        first: edit_specification.TargetEditSpecification,
        second: edit_specification.TargetEditSpecification,
        tolerance: float = 1e-9) -> InterferencePrediction:
    '''The preservation and commutation flags are read from the cross terms
    alone and hold for every `weights`. The residuals depend on `weights`,
    because a target edit's output change is the target minus the output of the
    weights it is applied to.'''
    after_first = edit_specification.apply_edit(weights, first)
    after_second = edit_specification.apply_edit(weights, second)
    preserves_first = is_negligible(key_crossing(second, first), tolerance)
    preserves_second = is_negligible(key_crossing(first, second), tolerance)
    return InterferencePrediction(
        preserves_first=preserves_first,
        preserves_second=preserves_second,
        commutes=preserves_first and preserves_second,
        residual_on_first_keys=residual_on_earlier_keys(
            edit_specification.output_changes_at(after_first, second),
            second, first),
        residual_on_second_keys=residual_on_earlier_keys(
            edit_specification.output_changes_at(after_second, first),
            first, second),
        order_difference=target_order_difference(weights, first, second))
