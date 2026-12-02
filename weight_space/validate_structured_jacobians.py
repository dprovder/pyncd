'''Checking the factored Jacobian of protected behaviour against `torch.autograd`.

Written by Claude Opus 5.5, effort 10.

For each slot, the null space computed from the factors in
`weight_space.algebra.structured_jacobian` is compared with the null space of the
Jacobian from `torch.autograd.functional.jacobian`. A random edit projected into
the factored null space is then applied, and the change of the outputs at the
protected inputs is measured. The slots are W1 and W2 of a feed-forward network and
W^{Q}, W^{V} and W^{O} of the encoder self-attention of
`notebooks/classic/attention_is_all_you_need.py`.

The folder of this file is taken off the import path, because its `algebra`
folder would otherwise hide the package's top-level `algebra`.
'''
import pathlib
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass

FEATURE_FOLDER = pathlib.Path(__file__).resolve().parent
sys.path = [str(FEATURE_FOLDER.parent),
            *(entry for entry in sys.path
              if pathlib.Path(entry or '.').resolve() != FEATURE_FOLDER)]

import torch  # noqa: E402

import construction_helpers as ch  # noqa: E402, F401
import data_structure.Category as cat  # noqa: E402
import data_structure.Operators as ops  # noqa: E402
import notebooks.classic.attention_is_all_you_need as attention_is_all_you_need  # noqa: E402
import weight_space.algebra.structured_jacobian as structured_jacobian  # noqa: E402

PROJECTOR_TOLERANCE = 1e-6
AFFINE_EDIT_TOLERANCE = 1e-5
ROUNDING_FLOOR = 1e-10
FFN_SIZES = {'q': 1, 'm': 6, 'f': 10}
ATTENTION_SIZES = {'x': 3, 'm': 12, 'h': 2, 'k': 4}
FINITE_EDIT_SCALES = (1e-4, 1e-2, 1.0)
TIMED_FFN_SIZES = ((6, 10, 4), (24, 96, 12), (48, 192, 24))


@dataclass(frozen=True)
class ProtectedPoint:
    '''Weights by slot name in slot order, the protected inputs, and inputs
    outside the protected set on which an edit is expected to act.'''
    weights: dict[str, torch.Tensor]
    protected_inputs: list[tuple[torch.Tensor, ...]]
    unprotected_inputs: list[tuple[torch.Tensor, ...]]


@dataclass(frozen=True)
class SlotCase:
    model_name: str
    slot_name: str
    is_affine_in_slot: bool


def feed_forward_network() -> cat.Morphism:
    return cat.RawAxis.named('q') >> (
        ops.Linear.template('m', 'f', name='1')
        @ ops.ReLU.template(name='ReLU')
        @ ops.Linear.template('f', 'm', name='2'))


def array_shape(array: cat.Array, sizes: dict[str, int]) -> list[int]:
    return [sizes[axis.uid._name.to_bodies()] for axis in array.shape()]


def random_protected_point(
        flat: structured_jacobian.FlatParametrisedModel, sizes: dict[str, int],
        protected_count: int) -> ProtectedPoint:
    def random_inputs() -> tuple[torch.Tensor, ...]:
        return tuple(torch.randn(*array_shape(wire.obj, sizes), dtype=torch.float64)
                     for wire in flat.model_inputs)
    return ProtectedPoint(
        weights={name: torch.randn(*array_shape(wire.obj, sizes), dtype=torch.float64)
                 for name, wire in flat.slot_wires},
        protected_inputs=[random_inputs() for _ in range(protected_count)],
        unprotected_inputs=[random_inputs() for _ in range(2)])


def outputs_at(factors: structured_jacobian.CompiledSlotFactors,
               inputs: list[tuple[torch.Tensor, ...]],
               weights: dict[str, torch.Tensor]) -> torch.Tensor:
    return torch.cat([factors.model_of(*model_inputs, *weights.values()).reshape(-1)
                      for model_inputs in inputs])


def largest_output_change(factors: structured_jacobian.CompiledSlotFactors,
                          inputs: list[tuple[torch.Tensor, ...]],
                          weights: dict[str, torch.Tensor],
                          edit: torch.Tensor) -> float:
    edited = {name: value + edit if name == factors.site.slot_name else value
              for name, value in weights.items()}
    return float((outputs_at(factors, inputs, edited)
                  - outputs_at(factors, inputs, weights)).abs().max())


def report(label: str, holds: bool, detail: str) -> dict[str, bool]:
    print(f'  {label:44} {"ok" if holds else "FAIL"}  {detail}')
    return {label: holds}


@dataclass(frozen=True)
class EditMeasurement:
    '''The largest change of a protected output for an edit of the slot's norm
    times each scale, and the largest change of an unprotected output at scale 1.'''
    protected_changes: dict[float, float]
    unprotected_change: float

    def grows_faster_than_linearly(self) -> bool:
        '''The change at the largest scale exceeds rounding and exceeds the change
        at the middle scale times the ratio of the two scales.'''
        middle_scale, largest_scale = FINITE_EDIT_SCALES[-2], FINITE_EDIT_SCALES[-1]
        largest_change = self.protected_changes[largest_scale]
        return (largest_change > ROUNDING_FLOOR and largest_change
                > self.protected_changes[middle_scale] * largest_scale / middle_scale)

    def describe(self) -> str:
        measured = ', '.join(f'{scale:g}: {change:.1e}'
                             for scale, change in self.protected_changes.items())
        return (f'protected change at edit scale {measured}; unprotected change '
                f'{self.unprotected_change:.1e}')


def measure_edit(factors: structured_jacobian.CompiledSlotFactors,
                 point: ProtectedPoint, unit_edit: torch.Tensor) -> EditMeasurement:
    return EditMeasurement(
        protected_changes={scale: largest_output_change(
            factors, point.protected_inputs, point.weights, scale * unit_edit)
            for scale in FINITE_EDIT_SCALES},
        unprotected_change=largest_output_change(
            factors, point.unprotected_inputs, point.weights, unit_edit))


def check_slot(case: SlotCase, flat: structured_jacobian.FlatParametrisedModel,
               sizes: dict[str, int], point: ProtectedPoint) -> dict[str, bool]:
    factors = structured_jacobian.compile_slot_factors(flat, case.slot_name, sizes)
    jacobian = structured_jacobian.factored_jacobian(
        factors, point.protected_inputs, point.weights)
    null_space = structured_jacobian.protected_null_space(jacobian)
    explicit = structured_jacobian.explicit_jacobian(
        factors, point.protected_inputs, point.weights)
    explicit_projector = structured_jacobian.explicit_null_projector(explicit)
    projector_difference = float(
        (null_space.as_matrix() - explicit_projector).abs().max())
    explicit_dimension = round(float(explicit_projector.trace()))
    prefix = f'{case.model_name} {case.slot_name}'
    axes = (f'[{", ".join(jacobian.weight_input_axes)}] -> '
            f'[{", ".join(jacobian.weight_output_axes)}]')
    results = report(
        f'{prefix}: null spaces agree', projector_difference < PROJECTOR_TOLERANCE
        and null_space.dimension() == explicit_dimension,
        f'{axes}, downstream identity {factors.site.downstream_is_identity}, '
        f'dimension {null_space.dimension()} factored, {explicit_dimension} explicit, '
        f'projector difference {projector_difference:.1e}')
    random_edit = torch.randn(jacobian.weight_shape, dtype=torch.float64)
    edits = {'whole null space': null_space.project(random_edit)}
    if null_space.row_space_null_coefficients.shape[1] > 0:
        edits['row-space part'] = null_space.project_onto_row_space_null(random_edit)
    for edit_name, direction in edits.items():
        measurement = measure_edit(
            factors, point, direction * point.weights[case.slot_name].norm()
            / direction.norm())
        if case.is_affine_in_slot:
            results |= report(
                f'{prefix}: {edit_name} edit keeps outputs',
                max(measurement.protected_changes.values()) < AFFINE_EDIT_TOLERANCE
                and measurement.unprotected_change > 1e-3, measurement.describe())
        elif edit_name == 'row-space part':
            results |= report(
                f'{prefix}: {edit_name} edit grows faster than linearly',
                measurement.grows_faster_than_linearly(), measurement.describe())
    return results


def check_feed_forward_slots() -> dict[str, bool]:
    flat = structured_jacobian.flatten_parametrised_model(feed_forward_network())
    point = random_protected_point(flat, FFN_SIZES, protected_count=4)
    return (check_slot(SlotCase(model_name='ffn', slot_name='W2', is_affine_in_slot=True),
                       flat, FFN_SIZES, point)
            | check_slot(SlotCase(model_name='ffn', slot_name='W1',
                                  is_affine_in_slot=False), flat, FFN_SIZES, point))


def check_attention_slots() -> dict[str, bool]:
    flat = structured_jacobian.flatten_parametrised_model(
        attention_is_all_you_need.encoder_self_attention())
    point = random_protected_point(flat, ATTENTION_SIZES, protected_count=2)
    results: dict[str, bool] = {}
    for slot_name, is_affine_in_slot in (('W^{V}', True), ('W^{O}', True),
                                         ('W^{Q}', False)):
        results |= check_slot(
            SlotCase(model_name='attention', slot_name=slot_name,
                     is_affine_in_slot=is_affine_in_slot),
            flat, ATTENTION_SIZES, point)
    return results


def seconds_taken[T](compute: Callable[[], T]) -> tuple[T, float]:
    start = time.perf_counter()
    result = compute()
    return result, time.perf_counter() - start


def check_factored_cost() -> dict[str, bool]:
    flat = structured_jacobian.flatten_parametrised_model(feed_forward_network())
    results: dict[str, bool] = {}
    for model_size, hidden_size, protected_count in TIMED_FFN_SIZES:
        sizes = {'q': 1, 'm': model_size, 'f': hidden_size}
        point = random_protected_point(flat, sizes, protected_count)
        factors = structured_jacobian.compile_slot_factors(flat, 'W2', sizes)
        null_space, factored_seconds = seconds_taken(
            lambda: structured_jacobian.protected_null_space(
                structured_jacobian.factored_jacobian(
                    factors, point.protected_inputs, point.weights)))
        explicit, explicit_seconds = seconds_taken(
            lambda: structured_jacobian.explicit_jacobian(
                factors, point.protected_inputs, point.weights))
        edit = torch.randn(tuple(point.weights['W2'].shape), dtype=torch.float64)
        explicit_projection, projection_seconds = seconds_taken(
            lambda: structured_jacobian.project_onto_explicit_null_space(explicit, edit))
        difference = float((null_space.project(edit) - explicit_projection).abs().max())
        factored_entries = (null_space.free_input_directions.numel()
                            + null_space.row_space.numel())
        results |= report(
            f'ffn W2 cost at m={model_size} f={hidden_size} n={protected_count}',
            difference < PROJECTOR_TOLERANCE,
            f'factored {factored_seconds:.3f} s, {factored_entries} entries; explicit '
            f'{explicit_seconds + projection_seconds:.3f} s, {explicit.numel()} entries;'
            f' projection difference {difference:.1e}')
    return results


def cases() -> dict[str, bool]:
    return check_feed_forward_slots() | check_attention_slots() | check_factored_cost()


if __name__ == '__main__':
    torch.manual_seed(0)
    results = cases()
    failed = [label for label, holds in results.items() if not holds]
    print('all ok' if not failed else f'FAILED: {failed}')
    sys.exit(1 if failed else 0)
