'''Specifying and applying a null-space edit to a linear map.

Written by Claude Opus 5.5, effort 10.

A linear map `weights` of shape `(outputs, inputs)` sends a key `u` to
`weights @ u`. An edit names a set of keys, the columns of `keys`, and a set of
protected vectors, the columns of `protected`. It changes what the map returns on
the keys and leaves the map unchanged on the span of the protected vectors. The
edit is the one of AlphaEdit (arXiv 2410.02355): with `P` the orthogonal
projector onto the protected span and `Q = (I - P) @ keys`, the change of the
weights is `D @ inv(Q.T @ keys) @ Q.T`, where `D` holds the change of the output
on each key. `obsidian/00-meta/logs/2026-12-02 Predicting Edit Interference.md`
derives what two such edits do to each other.

A `DeltaEditSpecification` states `D` itself, so the change of the weights does
not depend on the weights it is applied to. A `TargetEditSpecification` states
the output wanted on each key, and `D` is the target minus what the weights
return there at the moment the edit is applied.
'''
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

type Matrix = npt.NDArray[np.float64]


class EditSpecificationError(ValueError):
    pass


@dataclass(frozen=True)
class DeltaEditSpecification:
    keys: Matrix
    output_changes: Matrix
    protected: Matrix


@dataclass(frozen=True)
class TargetEditSpecification:
    keys: Matrix
    target_outputs: Matrix
    protected: Matrix


type EditSpecification = DeltaEditSpecification | TargetEditSpecification


def protected_projector(protected: Matrix) -> Matrix:
    '''The orthogonal projector onto the span of the columns of `protected`.'''
    return protected @ np.linalg.pinv(protected)


def edit_directions(specification: EditSpecification) -> Matrix:
    '''`Q`, the keys with their component in the protected span removed.'''
    key_dimension = specification.keys.shape[0]
    if specification.protected.shape[0] != key_dimension:
        raise EditSpecificationError(
            f"protected vectors of dimension {specification.protected.shape[0]}"
            f" for keys of dimension {key_dimension}")
    projector = protected_projector(specification.protected)
    return (np.eye(key_dimension) - projector) @ specification.keys


def key_gram_inverse(specification: EditSpecification) -> Matrix:
    '''`inv(Q.T @ keys)`, which exists when no combination of the keys lies in
    the protected span.'''
    gram = edit_directions(specification).T @ specification.keys
    condition = np.linalg.cond(gram)
    if not np.isfinite(condition) or condition > 1e12:
        raise EditSpecificationError(
            f"Q.T @ keys has condition number {condition:.3g}, so a combination"
            " of the keys lies in the protected span")
    return np.linalg.inv(gram)


def output_changes_at(weights: Matrix, specification: EditSpecification) -> Matrix:
    '''`D`, the change of the output on each key when the edit is applied to
    `weights`.'''
    match specification:
        case DeltaEditSpecification(output_changes=output_changes):
            return output_changes
        case TargetEditSpecification(keys=keys, target_outputs=target_outputs):
            return target_outputs - weights @ keys


def weight_change(weights: Matrix, specification: EditSpecification) -> Matrix:
    '''`D @ inv(Q.T @ keys) @ Q.T` for the edit applied to `weights`.'''
    return (output_changes_at(weights, specification)
            @ key_gram_inverse(specification)
            @ edit_directions(specification).T)


def apply_edit(weights: Matrix, specification: EditSpecification) -> Matrix:
    return weights + weight_change(weights, specification)
