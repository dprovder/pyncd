# Claude Opus 5.5, effort 10.
'''Drawing an element of a derived symmetry group and applying it to the weights.

A `symmetry_derivation.SymmetryGenerator` names a kind of group, the positions of
the slots it acts on, and the positions it varies along. `random_group_element`
draws one element per value of those positions, and `transformed_weights`
applies each element to every slot of the generator, as `g` or as `g^{-T}`.
A translation adds its constant to every entry of the slot along the position.

The general linear elements have singular values spread over two orders of
magnitude, so their condition number is close to one hundred, and the scalings
lie between a tenth and ten.
'''
from __future__ import annotations
import math

import torch

import weight_space.algebra.symmetry_derivation as symmetry_derivation
import weight_space.registries.symmetry_rules as symmetry_rules

GroupKind = symmetry_rules.GroupKind
CONDITION_NUMBER = 100.0
LARGEST_SINGULAR_VALUE = 10.0
SCALING_RANGE = 10.0
TRANSLATION_MAGNITUDE = 10.0


class NoSlotOfGenerator(ValueError):
    '''A generator that acts on no slot, so the sizes of its positions are unknown.'''


def random_orthogonal(batch: tuple[int, ...], size: int) -> torch.Tensor:
    return torch.linalg.qr(torch.randn(*batch, size, size))[0]


def random_group_element(kind: GroupKind, batch: tuple[int, ...],
                         size: int) -> torch.Tensor:
    '''A matrix per entry of `batch`, or for a translation a constant per entry.'''
    match kind:
        case GroupKind.PERMUTATION:
            identity = torch.eye(size)
            return torch.stack([identity[torch.randperm(size)]
                                for _ in range(math.prod(batch))]
                               ).reshape(*batch, size, size)
        case GroupKind.POSITIVE_SCALING:
            logarithms = (torch.rand(*batch, size) * 2 - 1) * torch.log(
                torch.tensor(SCALING_RANGE))
            return torch.diag_embed(torch.exp(logarithms))
        case GroupKind.ORTHOGONAL:
            return random_orthogonal(batch, size)
        case GroupKind.GENERAL_LINEAR:
            singular_values = LARGEST_SINGULAR_VALUE * torch.logspace(
                0, -torch.log10(torch.tensor(CONDITION_NUMBER)), size)
            return (random_orthogonal(batch, size)
                    @ torch.diag_embed(singular_values.expand(*batch, size))
                    @ random_orthogonal(batch, size))
        case GroupKind.TRANSLATION:
            return TRANSLATION_MAGNITUDE * torch.randn(batch)


def index_sizes(generator: symmetry_derivation.SymmetryGenerator,
                weights: dict[str, torch.Tensor]) -> tuple[tuple[int, ...], int]:
    '''The sizes of the positions the generator varies along, and the size of
    the position it transforms, read off the first slot it acts on.'''
    if not generator.slot_transforms:
        raise NoSlotOfGenerator(f'a {generator.kind.value} generator acts on no slot')
    first = generator.slot_transforms[0]
    shape = weights[first.slot].shape
    return tuple(shape[p] for p in first.index_positions), shape[first.position]


def random_element_of(generator: symmetry_derivation.SymmetryGenerator,
                      weights: dict[str, torch.Tensor]) -> torch.Tensor:
    batch, size = index_sizes(generator, weights)
    return random_group_element(generator.kind, batch, size)


def applied_to_slot(weight: torch.Tensor,
                    transform: symmetry_derivation.SlotTransform,
                    kind: GroupKind, element: torch.Tensor) -> torch.Tensor:
    leading = (*transform.index_positions, transform.position)
    order = (*leading, *(d for d in range(weight.dim()) if d not in leading))
    moved = weight.permute(order)
    batch_rank = len(transform.index_positions)
    if kind is GroupKind.TRANSLATION:
        constant = element.reshape(*element.shape, *(1,) * (moved.dim() - batch_rank))
        result = moved + constant
    else:
        matrix = (element if transform.action is symmetry_rules.SlotAction.TRANSFORM
                  else torch.linalg.inv(element).transpose(-1, -2))
        rest = moved.shape[batch_rank + 1:]
        flat = moved.reshape(*moved.shape[:batch_rank + 1], -1)
        result = (matrix @ flat).reshape(*moved.shape[:batch_rank + 1], *rest)
    return result.permute(tuple(order.index(d) for d in range(weight.dim())))


def transformed_weights(
    weights: dict[str, torch.Tensor],
    generator: symmetry_derivation.SymmetryGenerator,
    element: torch.Tensor,
) -> dict[str, torch.Tensor]:
    transformed = dict(weights)
    for transform in generator.slot_transforms:
        transformed[transform.slot] = applied_to_slot(
            transformed[transform.slot], transform, generator.kind, element)
    return transformed
