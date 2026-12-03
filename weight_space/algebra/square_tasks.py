'''Generating commutative square tasks on three parametrised models.

Written by Claude Opus 5.5, effort 10.

Each task holds a grabbed model, random weights, the maps `φ` and `ψ`, the level of
the task and the label the derivation in `commutative_square` is expected to give.
`task_record` writes a task as a JSON-serialisable dictionary that a language model
could be given.
'''
from __future__ import annotations
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import Enum

import torch

import construction_helpers as ch  # noqa: F401
import agent_display
import data_structure.Category as cat
import data_structure.Numeric as nm
import data_structure.Operators as ops
import para.data_structure.Para as para
import para.processing.show_grabbed_parameters as show_grabbed_parameters
import term_utilities.term_utilities as tutil
import weight_space.algebra.commutative_square as commutative_square

Feasibility = commutative_square.Feasibility
SquareLevel = commutative_square.SquareLevel
MapKind = commutative_square.MapKind
SquareMap = commutative_square.SquareMap

BATCH_SIZE = 256


class ArchitectureKind(Enum):
    FEED_FORWARD = 'feed-forward network'
    POINTWISE_POLICY = 'policy with a weight shared over positions'
    WINDOWED_POLICY = 'policy with a convolution window'


@dataclass(frozen=True)
class SquareModel:
    architecture: ArchitectureKind
    model: cat.Morphism
    grabbed: cat.Morphism
    sizes: Mapping[nm.Numeric, int]
    window: commutative_square.ConvolutionWindow | None


@dataclass(frozen=True)
class SquareTask:
    name: str
    level: SquareLevel
    expected: Feasibility
    square_model: SquareModel
    weights: Mapping[str, torch.Tensor]
    input_map: SquareMap | None
    output_map: SquareMap | None


def sizes_of_every_axis(term: cat.Morphism,
                        size_by_name: Mapping[str, int]) -> dict[nm.Numeric, int]:
    return {axis.local_size(): size_by_name[axis.uid._name.to_bodies()]
            for axis in tutil.type_search(cat.Axis, term)}


def feed_forward_model() -> SquareModel:
    model = cat.RawAxis.named('q') >> (
        ops.Linear.template('m', 'f', name='1')
        @ ops.ReLU.template(name='ReLU')
        @ ops.Linear.template('f', 'm', name='2'))
    grabbed = show_grabbed_parameters.grab_parameters(model)
    return SquareModel(
        architecture=ArchitectureKind.FEED_FORWARD, model=model, grabbed=grabbed,
        sizes=sizes_of_every_axis(grabbed, {'q': BATCH_SIZE, 'm': 4, 'f': 7}),
        window=None)


def pointwise_policy_model() -> SquareModel:
    model = cat.RawAxis.named('q') >> (
        (cat.RawAxis.named('p') >> (ops.Linear.template('c', 'h', name='1')
                                    @ ops.ReLU.template(name='ReLU')))
        @ ops.Linear.template(('p', 'h'), ('a',), name='2'))
    grabbed = show_grabbed_parameters.grab_parameters(model)
    return SquareModel(
        architecture=ArchitectureKind.POINTWISE_POLICY, model=model, grabbed=grabbed,
        sizes=sizes_of_every_axis(
            grabbed, {'q': BATCH_SIZE, 'p': 5, 'c': 3, 'h': 6, 'a': 4}),
        window=None)


def windowed_policy_model(window_shift: int) -> SquareModel:
    batch, positions, offsets, channels = (
        cat.RawAxis.named(name) for name in ('q', 'p', 'k', 'c'))
    window = commutative_square.window_row(positions, offsets, window_shift)
    window_view = ops.View.template(
        reindexing=(cat.ProdObject((batch,)).identity(), window,
                    cat.ProdObject((channels,)).identity()),
        name='win')
    model = window_view @ (batch >> (
        (cat.RawAxis.named('p') >> (ops.Linear.template(('k', 'c'), ('h',), name='1')
                                    @ ops.ReLU.template(name='ReLU')))
        @ ops.Linear.template(('p', 'h'), ('a',), name='2')))
    grabbed = show_grabbed_parameters.grab_parameters(model)
    return SquareModel(
        architecture=ArchitectureKind.WINDOWED_POLICY, model=model, grabbed=grabbed,
        sizes=sizes_of_every_axis(
            grabbed, {'q': BATCH_SIZE, 'p': 6, 'k': 3, 'c': 3, 'h': 5, 'a': 4}),
        window=commutative_square.ConvolutionWindow(
            operation_index=0, position=1, row=window))


def random_weights(square_model: SquareModel,
                   generator: torch.Generator) -> dict[str, torch.Tensor]:
    grab_shapes = {
        stage.tape.uid._name.to_bodies(): tuple(
            square_model.sizes[axis.local_size()] for axis in stage.cod()[0].shape())
        for stage in tutil.type_search(para.Grab,
                                       square_model.grabbed)}
    return {name: torch.randn(*shape, generator=generator)
            for name, shape in sorted(grab_shapes.items())}


def axis_at(square_model: SquareModel, position: int, of_output: bool) -> cat.Axis:
    array = (square_model.model.cod() if of_output else square_model.model.dom())[0]
    return array.shape()[position]


def reindexing_map(square_model: SquareModel, position: int, of_output: bool,
                   row_for_axis: Callable[[cat.Axis], cat.StrideMorphism]) -> SquareMap:
    reindexing = commutative_square.AxisReindexing(
        position=position,
        row=row_for_axis(axis_at(square_model, position, of_output)))

    def apply(array: torch.Tensor) -> torch.Tensor:
        return commutative_square.apply_reindexing_to_array(
            array, position, reindexing, square_model.sizes)
    return SquareMap(kind=MapKind.REINDEXING, description=reindexing.description(),
                     apply=apply, reindexing=reindexing)


def flip_map(square_model: SquareModel, position: int, of_output: bool) -> SquareMap:
    return reindexing_map(square_model, position, of_output, commutative_square.flip_row)


def shift_map(square_model: SquareModel, position: int, of_output: bool,
              offset: int) -> SquareMap:
    return reindexing_map(square_model, position, of_output,
                          lambda axis: commutative_square.shift_row(axis, offset))


def hyperbolic_tangent_map() -> SquareMap:
    return SquareMap(kind=MapKind.NONLINEAR, description='tanh of every output',
                     apply=torch.tanh)


def channel_product_map() -> SquareMap:
    def apply(array: torch.Tensor) -> torch.Tensor:
        mixed = array.clone()
        mixed[..., 0] = array[..., 0] * array[..., 1]
        return mixed
    return SquareMap(kind=MapKind.NONLINEAR,
                     description='channel 0 replaced by the product of channels 0 and 1',
                     apply=apply)


def channel_mixing_map(size: int, generator: torch.Generator) -> SquareMap:
    mixing = torch.randn(size, size, generator=generator) + 3 * torch.eye(size)
    return SquareMap(kind=MapKind.LINEAR_MIXING,
                     description=f'an invertible {size}x{size} mixing of the last axis',
                     apply=lambda array: array @ mixing.T)


def generate_square_tasks(generator: torch.Generator) -> tuple[SquareTask, ...]:
    feed_forward = feed_forward_model()
    pointwise = pointwise_policy_model()
    centred = windowed_policy_model(window_shift=-1)
    leading = windowed_policy_model(window_shift=0)

    def task(name: str, level: SquareLevel, expected: Feasibility,
             square_model: SquareModel, input_map: SquareMap | None,
             output_map: SquareMap | None) -> SquareTask:
        return SquareTask(name=name, level=level, expected=expected,
                          square_model=square_model,
                          weights=random_weights(square_model, generator),
                          input_map=input_map, output_map=output_map)

    a, b, c = (SquareLevel.END_WEIGHT_REINDEXING, SquareLevel.SHARED_WEIGHT_REINDEXING,
               SquareLevel.NON_AFFINE_MAP)
    derived, impossible, undecided = (Feasibility.DERIVED, Feasibility.IMPOSSIBLE,
                                      Feasibility.UNDECIDED)
    return (
        task('ffn, flip m in, flip m out', a, derived, feed_forward,
             flip_map(feed_forward, 1, of_output=False),
             flip_map(feed_forward, 1, of_output=True)),
        task('ffn, shift m in by 1, shift m out by -1', a, derived, feed_forward,
             shift_map(feed_forward, 1, of_output=False, offset=1),
             shift_map(feed_forward, 1, of_output=True, offset=-1)),
        task('pointwise policy, flip c in, flip a out', a, derived, pointwise,
             flip_map(pointwise, 2, of_output=False),
             flip_map(pointwise, 1, of_output=True)),
        task('pointwise policy, mirror p', b, derived, pointwise,
             flip_map(pointwise, 1, of_output=False), None),
        task('pointwise policy, shift p by 1', b, derived, pointwise,
             shift_map(pointwise, 1, of_output=False, offset=1), None),
        task('centred window, mirror p, flip a out', b, derived, centred,
             flip_map(centred, 1, of_output=False),
             flip_map(centred, 1, of_output=True)),
        task('leading window, mirror p', b, impossible, leading,
             flip_map(leading, 1, of_output=False), None),
        task('centred window, shift p by 1', b, impossible, centred,
             shift_map(centred, 1, of_output=False, offset=1), None),
        task('ffn, tanh out', c, impossible, feed_forward,
             None, hyperbolic_tangent_map()),
        task('pointwise policy, product of channels in', c, impossible, pointwise,
             channel_product_map(), None),
        task('ffn, linear mixing of m in', c, undecided, feed_forward,
             channel_mixing_map(4, generator), None),
    )


def window_description(window: commutative_square.ConvolutionWindow | None) -> str:
    if window is None:
        return 'none'
    _, strides, shift = window.row._cod_stride_shift[0]
    positions, offsets = window.row._dom
    terms = ' + '.join(f'{stride.to_latex()} * {axis.uid._name.to_bodies()}'
                       for stride, axis in zip(strides, (positions, offsets)))
    return f'the View win reads position {terms} + {shift.to_latex()}'


def task_record(task: SquareTask) -> dict[str, object]:
    return {
        'name': task.name,
        'level': task.level.value,
        'label': task.expected.value,
        'architecture': task.square_model.architecture.value,
        'listing': agent_display.listing(task.square_model.grabbed),
        'weight_shapes': {name: list(weight.shape)
                          for name, weight in task.weights.items()},
        'window': window_description(task.square_model.window),
        'phi': task.input_map.description if task.input_map else 'identity',
        'psi': task.output_map.description if task.output_map else 'identity',
        'goal': "weights theta' of the same architecture with "
                "f_theta'(x) = psi(f_theta(phi(x))) for every x",
    }
