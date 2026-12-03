'''Checking the predicted interference of two null-space edits against applying them.

Written by Claude Opus 5.5, effort 10.

    python weight_space/validate_edit_interference.py

The first group of checks applies edits to a random matrix with numpy. The second
group edits the slot `W2` of the grabbed feed-forward network, whose keys are the
ReLU outputs, and runs the network compiled by `torch_compile`. Each check prints
one line with the largest error it measured.
'''
import pathlib
import sys
from collections.abc import Callable
from dataclasses import dataclass

FEATURE_FOLDER = pathlib.Path(__file__).resolve().parent
sys.path = [str(FEATURE_FOLDER.parent),
            *(entry for entry in sys.path
              if pathlib.Path(entry or '.').resolve() != FEATURE_FOLDER)]

import numpy as np  # noqa: E402
import torch  # noqa: E402

import construction_helpers as ch  # noqa: E402, F401
import data_structure.Category as cat  # noqa: E402
import data_structure.Operators as ops  # noqa: E402
import para.algebra.detape as detape  # noqa: E402
import para.processing.show_grabbed_parameters as show_grabbed_parameters  # noqa: E402
import torch_compile.torch_compile as torch_compile  # noqa: E402
import weight_space.algebra.edit_interference as edit_interference  # noqa: E402
import weight_space.algebra.edit_network_keys as edit_network_keys  # noqa: E402
import weight_space.algebra.edit_specification as edit_specification  # noqa: E402

Matrix = edit_specification.Matrix

OUTPUT_DIMENSION = 5
KEY_DIMENSION = 9
NETWORK_WIDTH = 6
NETWORK_HIDDEN = 16
AGREEMENT_TOLERANCE = 1e-8


def largest_entry(matrix: Matrix) -> float:
    return float(np.max(np.abs(matrix), initial=0.0))


def random_delta_edit(
        generator: np.random.Generator,
        key_count: int,
        protected: Matrix) -> edit_specification.DeltaEditSpecification:
    return edit_specification.DeltaEditSpecification(
        keys=generator.standard_normal((KEY_DIMENSION, key_count)),
        output_changes=generator.standard_normal((OUTPUT_DIMENSION, key_count)),
        protected=protected)


def random_target_edit(
        generator: np.random.Generator,
        keys: Matrix,
        protected: Matrix) -> edit_specification.TargetEditSpecification:
    return edit_specification.TargetEditSpecification(
        keys=keys,
        target_outputs=generator.standard_normal((OUTPUT_DIMENSION, keys.shape[1])),
        protected=protected)


def check_delta_edit_installs_and_protects() -> tuple[bool, str]:
    generator = np.random.default_rng(1)
    weights = generator.standard_normal((OUTPUT_DIMENSION, KEY_DIMENSION))
    protected = generator.standard_normal((KEY_DIMENSION, 3))
    edit = random_delta_edit(generator, 2, protected)
    edited = edit_specification.apply_edit(weights, edit)
    install_error = largest_entry(edited @ edit.keys - weights @ edit.keys
                                  - edit.output_changes)
    protect_error = largest_entry((edited - weights) @ protected)
    return (max(install_error, protect_error) < AGREEMENT_TOLERANCE,
            f"install error {install_error:.1e}, protected change {protect_error:.1e}")


def check_unprotected_second_edit_leaves_predicted_residual() -> tuple[bool, str]:
    generator = np.random.default_rng(2)
    weights = generator.standard_normal((OUTPUT_DIMENSION, KEY_DIMENSION))
    shared_protected = generator.standard_normal((KEY_DIMENSION, 2))
    first = random_delta_edit(generator, 2, shared_protected)
    second = random_delta_edit(generator, 2, shared_protected)
    after_first = edit_specification.apply_edit(weights, first)
    after_both = edit_specification.apply_edit(after_first, second)
    measured = after_both @ first.keys - after_first @ first.keys
    prediction = edit_interference.predict_delta_interference(first, second)
    agreement = largest_entry(measured - prediction.residual_on_first_keys)
    return (agreement < AGREEMENT_TOLERANCE and not prediction.preserves_first,
            f"residual {largest_entry(measured):.3f}, prediction error"
            f" {agreement:.1e}, preserves_first={prediction.preserves_first}")


def check_second_edit_protecting_first_keys_preserves_first() -> tuple[bool, str]:
    generator = np.random.default_rng(3)
    weights = generator.standard_normal((OUTPUT_DIMENSION, KEY_DIMENSION))
    shared_protected = generator.standard_normal((KEY_DIMENSION, 2))
    first = random_delta_edit(generator, 2, shared_protected)
    second = random_delta_edit(
        generator, 2, np.hstack([shared_protected, first.keys]))
    after_first = edit_specification.apply_edit(weights, first)
    after_both = edit_specification.apply_edit(after_first, second)
    measured = largest_entry(after_both @ first.keys - after_first @ first.keys)
    prediction = edit_interference.predict_delta_interference(first, second)
    return (measured < AGREEMENT_TOLERANCE and prediction.preserves_first
            and not prediction.preserves_second,
            f"residual {measured:.1e}, preserves_first={prediction.preserves_first},"
            f" preserves_second={prediction.preserves_second}")


def check_orthogonal_keys_preserve_without_protection() -> tuple[bool, str]:
    generator = np.random.default_rng(4)
    weights = generator.standard_normal((OUTPUT_DIMENSION, KEY_DIMENSION))
    orthonormal, _ = np.linalg.qr(generator.standard_normal((KEY_DIMENSION, 4)))
    nothing_protected = np.zeros((KEY_DIMENSION, 0))
    first = edit_specification.DeltaEditSpecification(
        keys=orthonormal[:, :2],
        output_changes=generator.standard_normal((OUTPUT_DIMENSION, 2)),
        protected=nothing_protected)
    second = edit_specification.DeltaEditSpecification(
        keys=orthonormal[:, 2:],
        output_changes=generator.standard_normal((OUTPUT_DIMENSION, 2)),
        protected=nothing_protected)
    after_first = edit_specification.apply_edit(weights, first)
    after_both = edit_specification.apply_edit(after_first, second)
    measured = largest_entry(after_both @ first.keys - after_first @ first.keys)
    prediction = edit_interference.predict_delta_interference(first, second)
    return (measured < AGREEMENT_TOLERANCE and prediction.preserves_first
            and prediction.preserves_second,
            f"first keys outside the second's protected span, residual {measured:.1e}")


def check_delta_edits_commute_while_interfering() -> tuple[bool, str]:
    generator = np.random.default_rng(5)
    weights = generator.standard_normal((OUTPUT_DIMENSION, KEY_DIMENSION))
    first = random_delta_edit(generator, 2, np.zeros((KEY_DIMENSION, 0)))
    second = random_delta_edit(generator, 3, np.zeros((KEY_DIMENSION, 0)))
    both_orders = apply_edits_in_both_orders(weights, first, second)
    order_difference = largest_entry(
        both_orders.first_then_second - both_orders.second_then_first)
    prediction = edit_interference.predict_delta_interference(first, second)
    return (order_difference < AGREEMENT_TOLERANCE and prediction.commutes
            and not prediction.preserves_first and not prediction.preserves_second,
            f"order difference {order_difference:.1e} with residuals"
            f" {largest_entry(prediction.residual_on_first_keys):.3f} and"
            f" {largest_entry(prediction.residual_on_second_keys):.3f}")


@dataclass(frozen=True)
class WeightsInBothOrders:
    first_then_second: Matrix
    second_then_first: Matrix


def apply_edits_in_both_orders(
        weights: Matrix,
        first: edit_specification.EditSpecification,
        second: edit_specification.EditSpecification) -> WeightsInBothOrders:
    return WeightsInBothOrders(
        first_then_second=edit_specification.apply_edit(
            edit_specification.apply_edit(weights, first), second),
        second_then_first=edit_specification.apply_edit(
            edit_specification.apply_edit(weights, second), first))


def check_unprotected_target_edits_do_not_commute() -> tuple[bool, str]:
    generator = np.random.default_rng(6)
    weights = generator.standard_normal((OUTPUT_DIMENSION, KEY_DIMENSION))
    protected = generator.standard_normal((KEY_DIMENSION, 2))
    first = random_target_edit(
        generator, generator.standard_normal((KEY_DIMENSION, 2)), protected)
    second = random_target_edit(
        generator, generator.standard_normal((KEY_DIMENSION, 2)), protected)
    both_orders = apply_edits_in_both_orders(weights, first, second)
    prediction = edit_interference.predict_target_interference(weights, first, second)
    first_residual_error = largest_entry(
        both_orders.first_then_second @ first.keys - first.target_outputs
        - prediction.residual_on_first_keys)
    second_residual_error = largest_entry(
        both_orders.second_then_first @ second.keys - second.target_outputs
        - prediction.residual_on_second_keys)
    order_error = largest_entry(
        both_orders.first_then_second - both_orders.second_then_first
        - prediction.order_difference)
    worst = max(first_residual_error, second_residual_error, order_error)
    return (worst < AGREEMENT_TOLERANCE and not prediction.commutes,
            f"order difference {largest_entry(prediction.order_difference):.3f},"
            f" residuals {largest_entry(prediction.residual_on_first_keys):.3f} and"
            f" {largest_entry(prediction.residual_on_second_keys):.3f},"
            f" prediction error {worst:.1e}")


def check_mutually_protected_target_edits_commute() -> tuple[bool, str]:
    generator = np.random.default_rng(7)
    weights = generator.standard_normal((OUTPUT_DIMENSION, KEY_DIMENSION))
    protected = generator.standard_normal((KEY_DIMENSION, 2))
    first_keys = generator.standard_normal((KEY_DIMENSION, 2))
    second_keys = generator.standard_normal((KEY_DIMENSION, 2))
    first = random_target_edit(
        generator, first_keys, np.hstack([protected, second_keys]))
    second = random_target_edit(
        generator, second_keys, np.hstack([protected, first_keys]))
    both_orders = apply_edits_in_both_orders(weights, first, second)
    order_difference = largest_entry(
        both_orders.first_then_second - both_orders.second_then_first)
    prediction = edit_interference.predict_target_interference(weights, first, second)
    return (order_difference < AGREEMENT_TOLERANCE and prediction.commutes,
            f"order difference {order_difference:.1e}, commutes={prediction.commutes}")


def grabbed_feed_forward_network() -> cat.Morphism:
    return show_grabbed_parameters.grab_parameters(cat.RawAxis.named('q') >> (
        ops.Linear.template('m', 'f', name='1')
        @ ops.ReLU.template(name='ReLU')
        @ ops.Linear.template('f', 'm', name='2')))


class CompiledFeedForward:
    def __init__(self) -> None:
        detaped, tape = detape.detape(grabbed_feed_forward_network())
        self.slot_keys = edit_network_keys.find_slot_keys(detaped, tape, 'W2')
        self.network = torch_compile.ConstructedModule.construct(detaped)
        self.key_network = torch_compile.ConstructedModule.construct(
            self.slot_keys.key_morphism)

    def outputs(self, inputs: Matrix, first_weight: Matrix,
                second_weight: Matrix) -> Matrix:
        result = self.network(*(torch.from_numpy(array) for array in
                                (inputs, first_weight, second_weight)))
        return result[0].numpy()

    def keys(self, inputs: Matrix, first_weight: Matrix) -> Matrix:
        result = self.key_network(torch.from_numpy(inputs),
                                  torch.from_numpy(first_weight))
        return result[0].numpy().T


@dataclass(frozen=True)
class NetworkEditMeasurement:
    '''Largest entries of the measured and predicted residuals on the first
    edit's inputs, of the change of the network on the protected inputs, of the
    error of the second edit on its own inputs, and of the keys read through the
    compiled prefix against `relu(x @ W1)`.'''
    weight_operand_position: int
    measured_residual: float
    prediction_error: float
    protected_drift: float
    second_install_error: float
    key_error: float
    predicted_preserves_first: bool

    def largest_error(self) -> float:
        return max(self.prediction_error, self.protected_drift,
                   self.second_install_error, self.key_error)

    def describe(self) -> str:
        return (f"slot W2 read at operand {self.weight_operand_position} of its"
                f" Linear, residual on first inputs {self.measured_residual:.3f},"
                f" prediction error {self.prediction_error:.1e}, protected drift"
                f" {self.protected_drift:.1e},"
                f" preserves_first={self.predicted_preserves_first}")


def measure_network_edit_pair(
        second_protected_keys: Callable[[Matrix, Matrix], Matrix],
) -> NetworkEditMeasurement:
    '''`second_protected_keys` receives the protected keys and the first edit's
    keys and returns the keys protected by the second edit.'''
    generator = np.random.default_rng(8)
    compiled = CompiledFeedForward()
    first_weight = generator.standard_normal((NETWORK_WIDTH, NETWORK_HIDDEN))
    second_weight = generator.standard_normal((NETWORK_HIDDEN, NETWORK_WIDTH))
    protected_inputs = generator.standard_normal((3, NETWORK_WIDTH))
    first_inputs = generator.standard_normal((2, NETWORK_WIDTH))
    second_inputs = generator.standard_normal((2, NETWORK_WIDTH))
    protected_keys = compiled.keys(protected_inputs, first_weight)
    first_keys = compiled.keys(first_inputs, first_weight)
    first = edit_specification.DeltaEditSpecification(
        keys=first_keys,
        output_changes=generator.standard_normal((NETWORK_WIDTH, 2)),
        protected=protected_keys)
    second = edit_specification.DeltaEditSpecification(
        keys=compiled.keys(second_inputs, first_weight),
        output_changes=generator.standard_normal((NETWORK_WIDTH, 2)),
        protected=second_protected_keys(protected_keys, first_keys))
    after_first = edit_specification.apply_edit(second_weight.T, first).T
    after_both = edit_specification.apply_edit(after_first.T, second).T
    prediction = edit_interference.predict_delta_interference(first, second)
    measured_residual = (compiled.outputs(first_inputs, first_weight, after_both)
                         - compiled.outputs(first_inputs, first_weight, after_first)).T
    return NetworkEditMeasurement(
        weight_operand_position=compiled.slot_keys.weight_operand_position,
        measured_residual=largest_entry(measured_residual),
        prediction_error=largest_entry(
            measured_residual - prediction.residual_on_first_keys),
        protected_drift=largest_entry(
            compiled.outputs(protected_inputs, first_weight, after_both)
            - compiled.outputs(protected_inputs, first_weight, second_weight)),
        second_install_error=largest_entry(
            (compiled.outputs(second_inputs, first_weight, after_both)
             - compiled.outputs(second_inputs, first_weight, after_first)).T
            - second.output_changes),
        key_error=largest_entry(
            first_keys - np.maximum(first_inputs @ first_weight, 0.0).T),
        predicted_preserves_first=prediction.preserves_first)


def check_network_second_edit_without_first_keys_interferes() -> tuple[bool, str]:
    measurement = measure_network_edit_pair(
        lambda protected_keys, first_keys: protected_keys)
    return (measurement.largest_error() < AGREEMENT_TOLERANCE
            and measurement.measured_residual > 1e-3
            and not measurement.predicted_preserves_first,
            measurement.describe())


def check_network_second_edit_protecting_first_keys_preserves() -> tuple[bool, str]:
    measurement = measure_network_edit_pair(
        lambda protected_keys, first_keys: np.hstack([protected_keys, first_keys]))
    return (measurement.largest_error() < AGREEMENT_TOLERANCE
            and measurement.measured_residual < AGREEMENT_TOLERANCE
            and measurement.predicted_preserves_first,
            measurement.describe())


CHECKS: tuple[Callable[[], tuple[bool, str]], ...] = (
    check_delta_edit_installs_and_protects,
    check_unprotected_second_edit_leaves_predicted_residual,
    check_second_edit_protecting_first_keys_preserves_first,
    check_orthogonal_keys_preserve_without_protection,
    check_delta_edits_commute_while_interfering,
    check_unprotected_target_edits_do_not_commute,
    check_mutually_protected_target_edits_commute,
    check_network_second_edit_without_first_keys_interferes,
    check_network_second_edit_protecting_first_keys_preserves,
)


if __name__ == '__main__':
    torch.set_default_dtype(torch.float64)
    failures = []
    for check in CHECKS:
        passed, detail = check()
        print(f"{'ok  ' if passed else 'FAIL'} {check.__name__}: {detail}")
        if not passed:
            failures.append(check.__name__)
    print('all ok' if not failures else f"FAILED: {failures}")
    sys.exit(1 if failures else 0)
