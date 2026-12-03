'''Completing the commutative square of a parametrised model.

Written by Claude Opus 5.5, effort 10.

A square task gives a model `f_θ : X -> Y` in its grabbed form, a map `φ : X' -> X`
and a map `ψ : Y -> Y'`, and asks for weights `θ'` of the same architecture with
`f_θ' = ψ ∘ f_θ ∘ φ`. This module derives `θ'` when `φ` and `ψ` are reindexings of one
position of the input or of the output array, and classifies the task as derived,
impossible or undecided.

A reindexing of one axis is an affine map `i -> stride * i + shift` from the stride
category, and a read outside the axis yields zero. An input reindexing reaches the
first `Linear` that consumes its position, and enters that `Linear`'s weight as the
covariant read of the map, which adds row `i` of the weight into row `ρ(i)`. An output
reindexing enters the weight of the last `Linear` as the contravariant read, which
reads column `ρ(i)` into column `i`. A position that an operation broadcasts over is
carried through the operation unchanged. A convolution window meets an input
reindexing of its position axis, and the two compose to a window only when the
reindexing is a bijection and the composite row factors through one bijection of the
position axis and one of the window axis.

`reindexing_absorption.absorb` refuses every reindexing used here, because it composes
rearrangements alone, and a flip or a shift has a stride of minus one or a shift. The
weights are `Grab`s whose weaves have no tiled position, so a reindexing of a target
axis has no reindexing of the consumer to be folded into. The transforms below are
therefore applied to the weight arrays directly, by position.
`obsidian/00-meta/logs/2026-12-02 Completing the Commutative Square.md` records the
derivation and the experiments.
'''
from __future__ import annotations
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import Enum

import torch

import data_structure.Category as cat
import data_structure.Numeric as nm
import data_structure.Operators as ops
import data_structure.Term as fd
import para.data_structure.Para as para
import term_utilities.term_utilities as tutil


class Feasibility(Enum):
    DERIVED = 'derived'
    IMPOSSIBLE = 'impossible'
    UNDECIDED = 'undecided'


class SquareLevel(Enum):
    END_WEIGHT_REINDEXING = 'a'
    SHARED_WEIGHT_REINDEXING = 'b'
    NON_AFFINE_MAP = 'c'


class NotASingleAxisRow(ValueError):
    '''A stride morphism handed to a single-axis evaluation with another shape.'''


class NotASequentialChain(ValueError):
    '''A grabbed model that is not a composite of operations and grabs.'''


@dataclass(frozen=True)
class ConcreteAffineMap:
    '''The map `i -> stride * i + shift` on the positions `0 .. size - 1` of an axis.'''
    stride: int
    shift: int
    size: int

    def index_map(self) -> tuple[int | None, ...]:
        return tuple(
            image if 0 <= image < self.size else None
            for image in (self.stride * position + self.shift
                          for position in range(self.size)))

    def is_bijection(self) -> bool:
        return sorted(image for image in self.index_map() if image is not None) \
            == list(range(self.size))


def flip_row(axis: cat.Axis) -> cat.StrideMorphism:
    return cat.StrideMorphism(
        _dom=(axis,),
        _cod_stride_shift=((axis, (nm.Integer(-1),),
                            axis.local_size() + nm.Integer(-1)),),
        name=fd.DynamicName('flip'))


def shift_row(axis: cat.Axis, offset: int) -> cat.StrideMorphism:
    return cat.StrideMorphism(
        _dom=(axis,),
        _cod_stride_shift=((axis, (nm.Integer(1),), nm.Integer(offset)),),
        name=fd.DynamicName(f'shift_{{{offset}}}'))


def window_row(positions: cat.Axis, offsets: cat.Axis,
               shift: int) -> cat.StrideMorphism:
    return cat.StrideMorphism(
        _dom=(positions, offsets),
        _cod_stride_shift=((positions, (nm.Integer(1), nm.Integer(1)),
                            nm.Integer(shift)),),
        name=fd.DynamicName('win'))


def concrete_single_axis_map(
    row: cat.StrideMorphism, sizes: Mapping[nm.Numeric, int],
) -> ConcreteAffineMap:
    if len(row._dom) != 1 or len(row._cod_stride_shift) != 1:
        raise NotASingleAxisRow(
            f'{len(row._dom)} domain axes and {len(row._cod_stride_shift)} rows')
    axis, (stride,), shift = row._cod_stride_shift[0]
    return ConcreteAffineMap(
        stride=nm.evaluate_integer(stride, sizes),
        shift=nm.evaluate_integer(shift, sizes),
        size=nm.evaluate_integer(axis.local_size(), sizes))


@dataclass(frozen=True)
class AxisReindexing:
    '''A reindexing of the axis at `position` of an array onto itself.'''
    position: int
    row: cat.StrideMorphism

    def description(self) -> str:
        axis, (stride,), shift = self.row._cod_stride_shift[0]
        name = axis.uid._name.to_bodies()
        return (f'position {self.position} ({name}): '
                f'i -> {stride.to_latex()} * i + {shift.to_latex()}')


@dataclass(frozen=True)
class ConvolutionWindow:
    '''The window read of a convolution, `(p, k) -> p + k + shift`, applied at
    `position` of the array the operation at `operation_index` reads.'''
    operation_index: int
    position: int
    row: cat.StrideMorphism


@dataclass(frozen=True)
class SquareDerivation:
    feasibility: Feasibility
    weights: Mapping[str, torch.Tensor]
    method: str


def gather_along_dim(tensor: torch.Tensor, dim: int,
                     index_map: tuple[int | None, ...]) -> torch.Tensor:
    '''Slice `i` of the result is slice `index_map[i]` of `tensor`, and zero where the
    map leaves the axis.'''
    moved = tensor.movedim(dim, 0)
    gathered = torch.stack([
        moved[image] if image is not None else torch.zeros_like(moved[0])
        for image in index_map])
    return gathered.movedim(0, dim)


def scatter_add_along_dim(tensor: torch.Tensor, dim: int,
                          index_map: tuple[int | None, ...]) -> torch.Tensor:
    '''Slice `index_map[i]` of the result is the sum of the slices `i` of `tensor`
    sent there, which is the covariant read of the map.'''
    moved = tensor.movedim(dim, 0)
    scattered = torch.zeros_like(moved)
    for position, image in enumerate(index_map):
        if image is not None:
            scattered[image] = scattered[image] + moved[position]
    return scattered.movedim(0, dim)


def chain_operations(grabbed: cat.Morphism) -> tuple[cat.Broadcasted, ...]:
    '''The operations of a grabbed sequential model in order, without its grabs.'''
    if not isinstance(grabbed, cat.Composed):
        raise NotASequentialChain(f'{type(grabbed).__name__} is not a Composed')
    operations = tuple(stage for stage in grabbed.content
                       if isinstance(stage, cat.Broadcasted))
    others = [stage for stage in grabbed.content
              if not isinstance(stage, (cat.Broadcasted, cat.ProductOfMorphisms))]
    if others:
        raise NotASequentialChain(f'{len(others)} stages that are neither '
                                  'operations nor products of grabs')
    return operations


def grabbed_slot_names(grabbed: cat.Morphism) -> tuple[str, ...]:
    '''The slot read by each parametric operation of a chain, in chain order.'''
    names = []
    for stage in grabbed.content:
        if isinstance(stage, cat.ProductOfMorphisms):
            names.extend(factor.tape.uid._name.to_bodies()
                         for factor in stage.content
                         if isinstance(factor, para.Grab))
    return tuple(names)


def _tiled_positions(weave: cat.Weave) -> tuple[int, ...]:
    return tuple(position for position, entry in enumerate(weave._shape)
                 if isinstance(entry, cat.WeaveMode))


def _target_positions(weave: cat.Weave) -> tuple[int, ...]:
    return tuple(position for position, entry in enumerate(weave._shape)
                 if not isinstance(entry, cat.WeaveMode))


def _degree_mapping(reindexing: cat.Morphism) -> tuple[int, ...] | None:
    if not tutil.is_mappable(reindexing):
        return None
    return tuple(tutil.get_mapping(reindexing))


def carried_output_position(operation: cat.Broadcasted, position: int) -> int | None:
    '''The output position of a single-output operation that holds the degree
    position read at `position` of its last operand, or `None` where the operand's
    position is a target position.'''
    operand = operation.input_weaves[-1]
    tiled = _tiled_positions(operand)
    if position not in tiled:
        return None
    reads = _degree_mapping(operation.reindexings[-1])
    if reads is None:
        return None
    degree_position = reads[tiled.index(position)]
    return _tiled_positions(operation.output_weaves[0])[degree_position]


def _is_unit_preserving_elementwise(operation: cat.Broadcasted) -> bool:
    return isinstance(operation.operator, ops.ReLU)


def _is_contracting_linear(operation: cat.Broadcasted) -> bool:
    return isinstance(operation.operator, ops.Linear) and not operation.operator.bias


def _weight_dim_of_operand_position(linear: cat.Broadcasted, position: int) -> int:
    return _target_positions(linear.input_weaves[-1]).index(position)


def _weight_dim_of_output_position(linear: cat.Broadcasted, position: int) -> int:
    operand_rank = len(_target_positions(linear.input_weaves[-1]))
    return operand_rank + _target_positions(linear.output_weaves[0]).index(position)


BIJECTIONS_OF_AN_AXIS: tuple[Callable[[int], ConcreteAffineMap], ...] = (
    lambda size: ConcreteAffineMap(stride=1, shift=0, size=size),
    lambda size: ConcreteAffineMap(stride=-1, shift=size - 1, size=size),
)


@dataclass(frozen=True)
class WindowFactorisation:
    positions: ConcreteAffineMap
    offsets: ConcreteAffineMap


def factor_through_window(
    input_map: ConcreteAffineMap, window: cat.StrideMorphism,
    sizes: Mapping[nm.Numeric, int],
) -> WindowFactorisation | None:
    '''Bijections `σ` of the positions and `τ` of the window offsets with
    `ρ(p + k + s) = σ(p) + τ(k) + s` as affine forms, where `ρ` is a bijection.'''
    if not input_map.is_bijection():
        return None
    positions, offsets = window._dom
    _, _, window_shift = window._cod_stride_shift[0]
    shift = nm.evaluate_integer(window_shift, sizes)
    position_count = nm.evaluate_integer(positions.local_size(), sizes)
    offset_count = nm.evaluate_integer(offsets.local_size(), sizes)
    composite = (input_map.stride, input_map.stride,
                 input_map.stride * shift + input_map.shift)
    for position_bijection in BIJECTIONS_OF_AN_AXIS:
        for offset_bijection in BIJECTIONS_OF_AN_AXIS:
            sigma = position_bijection(position_count)
            tau = offset_bijection(offset_count)
            if (sigma.stride, tau.stride, sigma.shift + tau.shift + shift) == composite:
                return WindowFactorisation(positions=sigma, offsets=tau)
    return None


@dataclass(frozen=True)
class _PendingReindexing:
    position: int
    index_map: tuple[int | None, ...]


def derive_input_reindexing(
    grabbed: cat.Morphism,
    weights: Mapping[str, torch.Tensor],
    reindexing: AxisReindexing,
    sizes: Mapping[nm.Numeric, int],
    window: ConvolutionWindow | None = None,
) -> SquareDerivation:
    '''The weights `θ'` with `f_θ' = f_θ ∘ φ`, where `φ` reads the model's input
    through `reindexing`.'''
    operations = chain_operations(grabbed)
    slots = iter(grabbed_slot_names(grabbed))
    new_weights = dict(weights)
    input_map = concrete_single_axis_map(reindexing.row, sizes)
    pending = (_PendingReindexing(reindexing.position, input_map.index_map()),)
    steps = []
    for index, operation in enumerate(operations):
        slot = next(slots) if isinstance(operation.operator, ops.Linear) else None
        if window is not None and index == window.operation_index:
            if any(item.position != window.position for item in pending):
                return SquareDerivation(Feasibility.UNDECIDED, weights,
                                        'a reindexing meets the window off its axis')
            factorisation = factor_through_window(input_map, window.row, sizes)
            if factorisation is None:
                return SquareDerivation(
                    Feasibility.IMPOSSIBLE, weights,
                    'the composite of the reindexing and the window row is no window '
                    'read through bijections of the positions and the offsets')
            position_out = _tiled_positions(operation.output_weaves[0])[
                window.position]
            pending = (
                _PendingReindexing(position_out, factorisation.positions.index_map()),
                _PendingReindexing(position_out + 1,
                                   factorisation.offsets.index_map()))
            steps.append('window factored')
            continue
        if _is_unit_preserving_elementwise(operation):
            pending = tuple(
                _PendingReindexing(carried_output_position(operation, item.position),
                                   item.index_map) for item in pending)
            if any(item.position is None for item in pending):
                return SquareDerivation(Feasibility.UNDECIDED, weights,
                                        'an elementwise operation consumes the axis')
            continue
        if not _is_contracting_linear(operation):
            return SquareDerivation(Feasibility.UNDECIDED, weights,
                                    f'no rule for {type(operation.operator).__name__}')
        carried = []
        for item in pending:
            output_position = carried_output_position(operation, item.position)
            if output_position is not None:
                carried.append(_PendingReindexing(output_position, item.index_map))
                continue
            dim = _weight_dim_of_operand_position(operation, item.position)
            new_weights[slot] = scatter_add_along_dim(new_weights[slot], dim,
                                                      item.index_map)
            steps.append(f'covariant read of {slot} along dim {dim}')
        pending = tuple(carried)
        if not pending:
            return SquareDerivation(Feasibility.DERIVED, new_weights,
                                    '; '.join(steps))
    return SquareDerivation(Feasibility.UNDECIDED, weights,
                            'the reindexing reaches the output unconsumed')


def derive_output_reindexing(
    grabbed: cat.Morphism,
    weights: Mapping[str, torch.Tensor],
    reindexing: AxisReindexing,
    sizes: Mapping[nm.Numeric, int],
) -> SquareDerivation:
    '''The weights `θ'` with `f_θ' = ψ ∘ f_θ`, where `ψ` reads the model's output
    through `reindexing`.'''
    last = chain_operations(grabbed)[-1]
    if not _is_contracting_linear(last):
        return SquareDerivation(Feasibility.UNDECIDED, weights,
                                f'the output is written by '
                                f'{type(last.operator).__name__}')
    if reindexing.position not in _target_positions(last.output_weaves[0]):
        return SquareDerivation(Feasibility.UNDECIDED, weights,
                                'the last Linear broadcasts over the axis')
    slot = grabbed_slot_names(grabbed)[-1]
    dim = _weight_dim_of_output_position(last, reindexing.position)
    index_map = concrete_single_axis_map(reindexing.row, sizes).index_map()
    return SquareDerivation(
        Feasibility.DERIVED,
        dict(weights) | {slot: gather_along_dim(weights[slot], dim, index_map)},
        f'contravariant read of {slot} along dim {dim}')


class MapKind(Enum):
    REINDEXING = 'reindexing'
    LINEAR_MIXING = 'linear mixing'
    NONLINEAR = 'nonlinear'


@dataclass(frozen=True)
class SquareMap:
    '''One side of a square: `apply` is the map on a batch of arrays, and
    `reindexing` states it when `kind` is a reindexing.'''
    kind: MapKind
    description: str
    apply: Callable[[torch.Tensor], torch.Tensor]
    reindexing: AxisReindexing | None = None


def complete_square(
    grabbed: cat.Morphism,
    weights: Mapping[str, torch.Tensor],
    input_map: SquareMap | None,
    output_map: SquareMap | None,
    sizes: Mapping[nm.Numeric, int],
    window: ConvolutionWindow | None = None,
) -> SquareDerivation:
    '''The weights `θ'` with `f_θ' = ψ ∘ f_θ ∘ φ`, or the reason none was derived.

    A nonlinear map on either side is classified as impossible, because every
    architecture here ends in a `Linear` and begins with a `Linear` or a window
    read, and neither composes with a nonlinear map into a map of its own kind. A
    linear mixing of an axis lies outside the stride category, and the task is
    classified as undecided.'''
    sides = tuple(side for side in (input_map, output_map) if side is not None)
    if any(side.kind is MapKind.NONLINEAR for side in sides):
        return SquareDerivation(Feasibility.IMPOSSIBLE, weights,
                                'a nonlinear map has no reindexing to move')
    if any(side.kind is MapKind.LINEAR_MIXING for side in sides):
        return SquareDerivation(Feasibility.UNDECIDED, weights,
                                'a linear mixing is no reindexing in St')
    derivation = SquareDerivation(Feasibility.DERIVED, weights, '')
    if input_map is not None:
        derivation = derive_input_reindexing(grabbed, weights, input_map.reindexing,
                                             sizes, window)
    if output_map is not None and derivation.feasibility is Feasibility.DERIVED:
        output_derivation = derive_output_reindexing(
            grabbed, derivation.weights, output_map.reindexing, sizes)
        derivation = SquareDerivation(
            output_derivation.feasibility, output_derivation.weights,
            '; '.join(part for part in (derivation.method, output_derivation.method)
                      if part))
    return derivation


def apply_reindexing_to_array(array: torch.Tensor, dim: int,
                              reindexing: AxisReindexing,
                              sizes: Mapping[nm.Numeric, int]) -> torch.Tensor:
    return gather_along_dim(
        array, dim, concrete_single_axis_map(reindexing.row, sizes).index_map())
