# Claude Opus 5.5, effort 10.
'''Three pieces of linear algebra that the compiler applies when a problem has more
than one slot or a symmetry: a canonical gauge for positive scalings, the factors
of a changed product slot, and the interference of two edits applied in turn.

A positive-scaling generator `g` of `weight_space.algebra.symmetry_derivation`
multiplies some slots along one position by `g` and the others by `g⁻¹`, and keeps
the function. `balanced_gauge` picks in each orbit the point at which, for every
index `j` of that position, the slots multiplied by `g` and those multiplied by
`g⁻¹` have equal norm along `j`. Every point of an orbit has the same balanced
point, so a least-norm edit made there and carried back gives one edited function
per orbit. Carrying a change `Δc` of the balanced slot back multiplies it by the
same scale that took the slot to the balanced point, so the objective solved is the
norm of the change divided by that scale, which is invariant under the group.

`factored_product` splits a changed product `M' = W1' W2'` of a chain of two
`Linear`s back into two factors. The factorisation is exact when the rank of `M'`
is at most the hidden size.

`sequential_interference` predicts what a second closed-form edit at an affine
output slot does to the targets of a first, from the cross term of experiment 2
in `weight_space.algebra.edit_interference`.

The note is `obsidian/06-practice/research/Compositional Inverse Compiler.md`.
'''
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum

import numpy as np
import torch

import weight_space.algebra.edit_interference as edit_interference
import weight_space.algebra.edit_specification as edit_specification
import weight_space.algebra.symmetry_derivation as symmetry_derivation
import weight_space.registries.symmetry_rules as symmetry_rules

type SlotWeights = dict[str, torch.Tensor]
RANK_RELATIVE_TOLERANCE = 1e-9


@dataclass(frozen=True, eq=False)
class GaugeFix:
    '''`scales[slot]` broadcasts against the slot and multiplies it to give the
    balanced point, `canonical`.'''
    scales: dict[str, torch.Tensor]
    canonical: SlotWeights
    generator_count: int

    def carried_back(self, slot_name: str, canonical_change: torch.Tensor) -> torch.Tensor:
        '''The change of the slot at the original point with the same effect on the
        function as `canonical_change` at the balanced point.'''
        return canonical_change / self.scales[slot_name]


def norms_along(weight: torch.Tensor, position: int) -> torch.Tensor:
    other = tuple(dim for dim in range(weight.dim()) if dim != position)
    return weight.pow(2).sum(dim=other)


def broadcast_along(values: torch.Tensor, weight: torch.Tensor, position: int) -> torch.Tensor:
    shape = [1] * weight.dim()
    shape[position] = values.numel()
    return values.reshape(shape)


def balanced_gauge(weights: SlotWeights,
                   generators: Sequence[symmetry_derivation.SymmetryGenerator]) -> GaugeFix:
    '''The balanced point of the orbit of `weights` under every positive-scaling
    generator that acts on a position with no index positions. For each index `j`
    the scale `s_j` solves `s_j² Σ_T ‖W_T[j]‖² = Σ_I ‖W_I[j]‖² / s_j²`, with `T` the
    slots multiplied by `g` and `I` those multiplied by `g⁻¹`.'''
    scales = {name: torch.ones((), dtype=value.dtype) for name, value in weights.items()}
    used = 0
    for generator in generators:
        if (generator.kind is not symmetry_rules.GroupKind.POSITIVE_SCALING
                or any(transform.index_positions for transform in generator.slot_transforms)):
            continue
        multiplied = [transform for transform in generator.slot_transforms
                      if transform.action is symmetry_rules.SlotAction.TRANSFORM]
        divided = [transform for transform in generator.slot_transforms
                   if transform.action is symmetry_rules.SlotAction.INVERSE_TRANSPOSE]
        if not multiplied or not divided:
            continue
        multiplied_norms = sum(norms_along(weights[transform.slot], transform.position)
                               for transform in multiplied)
        divided_norms = sum(norms_along(weights[transform.slot], transform.position)
                            for transform in divided)
        scale = (divided_norms / multiplied_norms).pow(0.25)
        for transform in multiplied:
            scales[transform.slot] = scales[transform.slot] * broadcast_along(
                scale, weights[transform.slot], transform.position)
        for transform in divided:
            scales[transform.slot] = scales[transform.slot] / broadcast_along(
                scale, weights[transform.slot], transform.position)
        used += 1
    return GaugeFix(scales=scales,
                    canonical={name: value * scales[name] for name, value in weights.items()},
                    generator_count=used)


class FactorChoice(Enum):
    FIRST_FACTOR_CHANGED = 'the second factor kept and the first solved for'
    SECOND_FACTOR_CHANGED = 'the first factor kept and the second solved for'
    ALIGNED_SINGULAR_FACTORS = ('the truncated singular factors of the product, aligned '
                                'with the first factor by least squares')


@dataclass(frozen=True, eq=False)
class FactoredProduct:
    first: torch.Tensor
    second: torch.Tensor
    product_rank: int
    hidden_size: int
    choice: FactorChoice
    reconstruction_error: float

    def is_exact(self) -> bool:
        return self.product_rank <= self.hidden_size


def numerical_rank(matrix: torch.Tensor) -> int:
    values = torch.linalg.svdvals(matrix)
    return int((values > RANK_RELATIVE_TOLERANCE * float(values.max())).sum())


def lies_in_row_space(change: torch.Tensor, factor: torch.Tensor) -> bool:
    '''Whether every row of `change` lies in the row space of `factor`.'''
    projected = change @ torch.linalg.pinv(factor) @ factor
    return float((change - projected).norm()) <= RANK_RELATIVE_TOLERANCE * (
        1.0 + float(change.norm()))


def factored_product(first: torch.Tensor, second: torch.Tensor,
                     product_change: torch.Tensor) -> FactoredProduct:
    '''Factors `W1' [in, r]` and `W2' [r, out]` with `W1' W2' = W1 W2 + ΔM`. One
    factor is kept when the change lies in its row or column space, and otherwise
    the product is split by its singular values.'''
    product = first @ second + product_change
    hidden = first.shape[1]
    rank = numerical_rank(product)
    if lies_in_row_space(product_change, second):
        new_first = first + product_change @ torch.linalg.pinv(second)
        new_second, choice = second, FactorChoice.FIRST_FACTOR_CHANGED
    elif lies_in_row_space(product_change.T, first.T):
        new_first = first
        new_second = second + torch.linalg.pinv(first) @ product_change
        choice = FactorChoice.SECOND_FACTOR_CHANGED
    else:
        left, values, right = torch.linalg.svd(product, full_matrices=False)
        root = values[:hidden].sqrt()
        singular_first = left[:, :hidden] * root
        singular_second = root.unsqueeze(1) * right[:hidden]
        alignment = torch.linalg.pinv(singular_first) @ first
        new_first = singular_first @ alignment
        new_second = torch.linalg.pinv(alignment) @ singular_second
        choice = FactorChoice.ALIGNED_SINGULAR_FACTORS
    return FactoredProduct(
        first=new_first, second=new_second, product_rank=rank, hidden_size=hidden,
        choice=choice,
        reconstruction_error=float((new_first @ new_second - product).abs().max()))


@dataclass(frozen=True)
class InterferencePrediction:
    '''`predicted_residual` is the change that the second edit makes to the outputs
    at the first edit's keys, `[keys, outputs]`.'''
    preserves_first: bool
    commutes: bool
    predicted_residual: torch.Tensor


def sequential_interference(weight: torch.Tensor, first_keys: torch.Tensor,
                            first_targets: torch.Tensor, first_protected: torch.Tensor,
                            second_keys: torch.Tensor, second_targets: torch.Tensor,
                            second_protected: torch.Tensor) -> InterferencePrediction:
    '''Two closed-form edits of an affine output slot `weight [in, out]`, each with
    keys and targets as rows and protected keys as rows, applied first then second.
    The rows are transposed into the column layout of `edit_specification`.'''
    def specification(keys: torch.Tensor, targets: torch.Tensor,
                      protected: torch.Tensor) -> edit_specification.TargetEditSpecification:
        return edit_specification.TargetEditSpecification(
            keys=keys.T.numpy(), target_outputs=targets.T.numpy(), protected=protected.T.numpy())
    prediction = edit_interference.predict_target_interference(
        weight.T.numpy(), specification(first_keys, first_targets, first_protected),
        specification(second_keys, second_targets, second_protected))
    return InterferencePrediction(
        preserves_first=prediction.preserves_first, commutes=prediction.commutes,
        predicted_residual=torch.from_numpy(np.ascontiguousarray(
            prediction.residual_on_first_keys.T)))
