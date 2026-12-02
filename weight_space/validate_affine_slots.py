'''Checking the affine-slot classification and the null-space edit against torch.

Written by Claude Opus 5.5, effort 10.

    python weight_space/validate_affine_slots.py

The classification of `weight_space.algebra.affine_slots` is checked on the
feed-forward network and on the encoder self-attention of
`notebooks/classic/attention_is_all_you_need.py`, and on two products of
`Linear` results that differ only in whether the two factors read one slot.

The edits are checked numerically in double precision. The edit morphisms of
`weight_space.algebra.null_space_edit` are compiled with `torch_compile` and
applied to the second weight of the network and to the output projection of
attention. Their keys are computed by compiling the part of the model that
produces the input of the edited `Linear`. Each edited input must reach its
target output, and each protected input must keep its output, within `1e-5`.

The linearised edit solves the same two conditions with the Jacobian of the
model's output with respect to one slot. The null-space edit is that edit for a
`Linear` whose Jacobian is the key times the identity. On an affine slot the
linearisation is the model, so the edit is exact. On a nonaffine slot the
edited input misses its target, which confirms the classification.

The folder holds an `algebra` package, which would stand in front of the
repository's `algebra` when the script runs from here, so the folder is replaced
by the root of the repository, as `caching/validate_caching.py` does.
'''
from __future__ import annotations
import pathlib
import sys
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
import graphs.data_structure.Hypergraph as hg  # noqa: E402
import para.algebra.detape as detape  # noqa: E402
import para.data_structure.Para as para  # noqa: E402
import para.processing.show_grabbed_parameters as show_grabbed_parameters  # noqa: E402
import term_utilities.generate_config as generate_config  # noqa: E402
import torch_compile.torch_compile as tc  # noqa: E402
import notebooks.classic.attention_is_all_you_need as attention_is_all_you_need  # noqa: E402
import weight_space.algebra.affine_slots as affine_slots  # noqa: E402
import weight_space.algebra.null_space_edit as null_space_edit  # noqa: E402

TOLERANCE = 1e-5
MISS_THRESHOLD = 1e-3
FEED_FORWARD_SIZES = {'q': 8, 'm': 12, 'f': 16}
ATTENTION_SIZES = {'x': 5, 'm': 6, 'h': 3, 'k': 4}
EDITED_POSITIONS = 2

AFFINE = affine_slots.SlotClassification.AFFINE
NONAFFINE = affine_slots.SlotClassification.NONAFFINE


def feed_forward_network() -> cat.Morphism:
    return show_grabbed_parameters.grab_parameters(cat.RawAxis.named('q') >> (
        ops.Linear.template('m', 'f', name='1')
        @ ops.ReLU.template(name='ReLU')
        @ ops.Linear.template('f', 'm', name='2')))


def encoder_self_attention() -> cat.Morphism:
    '''The block with its size symbols bound, because `torch_compile` cannot
    evaluate the `|k|` in the scaling of the scores.'''
    config = generate_config.NumericConfig.template(
        attention_is_all_you_need.encoder_self_attention())
    config.assign_values(**ATTENTION_SIZES)
    return show_grabbed_parameters.grab_parameters(config.apply_context(
        attention_is_all_you_need.encoder_self_attention()))


def product_of_one_projection_with_itself() -> cat.Morphism:
    projection = cat.RawAxis.named('q') >> ops.Linear.template('m', 'f', name='1')
    return show_grabbed_parameters.grab_parameters(
        projection @ (0, 0) @ ops.Einops.template('q f, q f -> q f'))


def product_of_two_projections() -> cat.Morphism:
    first = cat.RawAxis.named('q') >> ops.Linear.template('m', 'f', name='a')
    second = cat.RawAxis.named('q') >> ops.Linear.template('m', 'f', name='b')
    return show_grabbed_parameters.grab_parameters(
        (0, 0) @ (first * second) @ ops.Einops.template('q f, q f -> q f'))


def classification_cases() -> dict[str, bool]:
    expected = {
        'feed-forward network': (feed_forward_network(),
                                 {'W1': NONAFFINE, 'W2': AFFINE}),
        'encoder self-attention': (encoder_self_attention(),
                                   {'W^{Q}': NONAFFINE, 'W^{K}': NONAFFINE,
                                    'W^{V}': AFFINE, 'W^{O}': AFFINE}),
        'one projection squared': (product_of_one_projection_with_itself(),
                                   {'W1': NONAFFINE}),
        'two projections multiplied': (product_of_two_projections(),
                                       {'Wa': AFFINE, 'Wb': AFFINE}),
    }
    results = {}
    for name, (model, classification) in expected.items():
        found = affine_slots.classify_slots_at_output(model)
        results[f'classification of {name}'] = found == classification
        print(f'  {name:30}', ', '.join(
            f'{slot} {kind.value}' for slot, kind in sorted(found.items())))
    return results


def without_outer_block(model: cat.Morphism) -> cat.Morphism:
    return model.body if isinstance(model, cat.Block) else model


@dataclass(frozen=True)
class CompiledModel:
    module: torch.nn.Module
    slot_names: tuple[str, ...]

    def __call__(self, inputs: torch.Tensor,
                 weights: dict[str, torch.Tensor]) -> torch.Tensor:
        result = self.module(inputs, *(weights[name] for name in self.slot_names))
        return result[0] if isinstance(result, tuple) else result


def compiled_with_slots_as_inputs(model: cat.Morphism) -> CompiledModel:
    morphism, tape = detape.detape(without_outer_block(model))
    return CompiledModel(
        module=tc.ConstructedModule.construct(morphism),
        slot_names=tuple(name for name, is_grab in tape if is_grab))


def compiled_key_of_slot(model: cat.Morphism, slot: str) -> CompiledModel:
    graph = hg.Multigraph.from_morphism(model)
    edited_linear = affine_slots.linear_fed_by_slot(graph, slot)
    return compiled_with_slots_as_inputs(
        affine_slots.morphism_producing_wire(graph, edited_linear.dom[1]))


def random_weights(model: cat.Morphism,
                   sizes: dict[str, int]) -> dict[str, torch.Tensor]:
    graph = hg.Multigraph.from_morphism(model)
    leaves = affine_slots.leaves_in_dependency_order(graph)
    return {affine_slots.slot_name(slot): torch.randn(*(
                sizes[axis.uid._name.to_bodies()] for axis in slot_shape(leaves, slot)))
            for slot in affine_slots.grabbed_slots(leaves)}


def slot_shape(leaves: tuple[hg.HypergraphRoot, ...],
              slot: para.TapeSlot) -> tuple[cat.Axis, ...]:
    return next(leaf.wraps.size.shape() for leaf in leaves
                if isinstance(leaf.wraps, para.Grab)
                and leaf.wraps.tape.uid == slot.uid)


def orthonormal_rows(rows: torch.Tensor) -> torch.Tensor:
    return torch.linalg.qr(rows.T)[0].T.contiguous()


def run(morphism: cat.Morphism, *inputs: torch.Tensor) -> tuple[torch.Tensor, ...]:
    result = tc.ConstructedModule.construct(morphism)(*inputs)
    return result if isinstance(result, tuple) else (result,)


@dataclass(frozen=True)
class EditProblem:
    '''A model with random weights, inputs whose outputs are to change to the
    `targets`, and inputs whose outputs are to stay as they are.'''
    model: CompiledModel
    weights: dict[str, torch.Tensor]
    edited_inputs: torch.Tensor
    targets: torch.Tensor
    protected_inputs: tuple[torch.Tensor, ...]

    def edited_outputs(self, weights: dict[str, torch.Tensor]) -> torch.Tensor:
        return self.model(self.edited_inputs, weights)[:EDITED_POSITIONS]

    def protected_outputs(
        self, weights: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, ...]:
        edited_sequence_rest = self.model(
            self.edited_inputs, weights)[EDITED_POSITIONS:]
        return (edited_sequence_rest,
                *(self.model(inputs, weights) for inputs in self.protected_inputs))


@dataclass(frozen=True)
class EditMeasurement:
    target_error: float
    protected_change: float

    def hits_target(self) -> bool:
        return (self.target_error < TOLERANCE
                and self.protected_change < TOLERANCE)

    def describe(self) -> str:
        return (f'target error {self.target_error:.2e}, '
                f'protected change {self.protected_change:.2e}')


def measured_edit(problem: EditProblem,
                  edited_weights: dict[str, torch.Tensor]) -> EditMeasurement:
    before = problem.protected_outputs(problem.weights)
    after = problem.protected_outputs(edited_weights)
    return EditMeasurement(
        target_error=float((problem.edited_outputs(edited_weights)
                            - problem.targets).abs().max()),
        protected_change=max(float((b - a).abs().max())
                             for b, a in zip(before, after)))


def feed_forward_problem() -> EditProblem:
    model = feed_forward_network()
    sizes = FEED_FORWARD_SIZES
    return EditProblem(
        model=compiled_with_slots_as_inputs(model),
        weights=random_weights(model, sizes),
        edited_inputs=torch.randn(sizes['q'], sizes['m']),
        targets=torch.randn(EDITED_POSITIONS, sizes['m']),
        protected_inputs=())


def attention_problem() -> EditProblem:
    model = encoder_self_attention()
    sizes = ATTENTION_SIZES
    return EditProblem(
        model=compiled_with_slots_as_inputs(model),
        weights=random_weights(model, sizes),
        edited_inputs=torch.randn(sizes['x'], sizes['m']),
        targets=torch.randn(EDITED_POSITIONS, sizes['m']),
        protected_inputs=(torch.randn(sizes['x'], sizes['m']),))


@dataclass(frozen=True)
class NullSpaceEditInputs:
    weight: torch.Tensor
    protected_basis: torch.Tensor
    keys: torch.Tensor
    deltas: torch.Tensor


def null_space_edit_inputs(problem: EditProblem, model: cat.Morphism,
                           slot: str) -> NullSpaceEditInputs:
    key_model = compiled_key_of_slot(model, slot)
    edited_sequence_keys = key_model(problem.edited_inputs, problem.weights)
    protected_keys = torch.cat(
        (edited_sequence_keys[EDITED_POSITIONS:],
         *(key_model(inputs, problem.weights) for inputs in problem.protected_inputs)))
    return NullSpaceEditInputs(
        weight=problem.weights[slot],
        protected_basis=orthonormal_rows(protected_keys.flatten(start_dim=1)).reshape(
            -1, *protected_keys.shape[1:]),
        keys=edited_sequence_keys[:EDITED_POSITIONS],
        deltas=problem.targets - problem.edited_outputs(problem.weights))


def rank_one_edit_of_slot(problem: EditProblem, model: cat.Morphism, slot: str,
                          key_axes: str, value_axes: str) -> dict[str, torch.Tensor]:
    inputs = null_space_edit_inputs(problem, model, slot)
    edited_weight, = run(null_space_edit.rank_one_edit(key_axes, value_axes),
                         inputs.weight, inputs.protected_basis,
                         inputs.keys[:1], inputs.deltas[:1])
    return problem.weights | {slot: edited_weight}


def several_key_edit_of_slot(problem: EditProblem, model: cat.Morphism, slot: str,
                             key_axes: str, value_axes: str) -> dict[str, torch.Tensor]:
    inputs = null_space_edit_inputs(problem, model, slot)
    projected, gram = run(null_space_edit.projected_gram(key_axes),
                          inputs.protected_basis, inputs.keys)
    edited_weight, = run(
        null_space_edit.edit_from_inverse_gram(key_axes, value_axes),
        inputs.weight, projected, torch.linalg.inv(gram), inputs.deltas)
    return problem.weights | {slot: edited_weight}


def linearised_edit_of_slot(problem: EditProblem,
                            slot: str) -> dict[str, torch.Tensor]:
    '''The smallest change of the slot under which the first-order change of the
    edited outputs is their deltas and that of the protected outputs is zero.'''
    weight = problem.weights[slot]

    def outputs_at(flat_weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        weights = problem.weights | {slot: flat_weight.reshape(weight.shape)}
        return (problem.edited_outputs(weights).flatten(),
                torch.cat([o.flatten() for o in problem.protected_outputs(weights)]))

    edited_jacobian, protected_jacobian = torch.autograd.functional.jacobian(
        outputs_at, weight.flatten())
    _, singular_values, right_vectors = torch.linalg.svd(protected_jacobian)
    rank = int((singular_values > 1e-10 * singular_values[0]).sum())
    null_space = right_vectors[rank:].T
    deltas = (problem.targets - problem.edited_outputs(problem.weights)).flatten()
    step = null_space @ torch.linalg.pinv(edited_jacobian @ null_space) @ deltas
    return problem.weights | {slot: weight + step.reshape(weight.shape)}


def edit_cases() -> dict[str, bool]:
    results = {}
    feed_forward = feed_forward_problem()
    attention = attention_problem()
    measured: dict[str, tuple[EditMeasurement, Callable[[EditMeasurement], bool]]] = {
        'ffn W2 rank-one morphism edit': (measured_edit_of_first_key(
            feed_forward, rank_one_edit_of_slot(
                feed_forward, feed_forward_network(), 'W2', 'f', 'm')), EditMeasurement.hits_target),
        'ffn W2 two-key morphism edit': (measured_edit(
            feed_forward, several_key_edit_of_slot(
                feed_forward, feed_forward_network(), 'W2', 'f', 'm')), EditMeasurement.hits_target),
        'attention W^{O} two-key morphism edit': (measured_edit(
            attention, several_key_edit_of_slot(
                attention, encoder_self_attention(), 'W^{O}', 'h k', 'm')), EditMeasurement.hits_target),
        'ffn W2 linearised edit': (measured_edit(
            feed_forward, linearised_edit_of_slot(feed_forward, 'W2')),
            EditMeasurement.hits_target),
        'ffn W1 linearised edit misses': (measured_edit(
            feed_forward, linearised_edit_of_slot(feed_forward, 'W1')),
            misses_target),
    }
    for slot, expectation in (('W^{O}', EditMeasurement.hits_target),
                              ('W^{V}', EditMeasurement.hits_target),
                              ('W^{Q}', misses_target),
                              ('W^{K}', misses_target)):
        label = 'misses' if expectation is misses_target else 'hits'
        measured[f'attention {slot} linearised edit {label}'] = (
            measured_edit(attention, linearised_edit_of_slot(attention, slot)),
            expectation)
    for name, (measurement, expectation) in measured.items():
        results[name] = expectation(measurement)
        print(f'  {"ok  " if results[name] else "FAIL"}  {name:42}',
              measurement.describe())
    return results


def misses_target(measurement: EditMeasurement) -> bool:
    return measurement.target_error > MISS_THRESHOLD


def measured_edit_of_first_key(
    problem: EditProblem, edited_weights: dict[str, torch.Tensor],
) -> EditMeasurement:
    '''The first edited input against its target, with the second edited input
    counted among the protected inputs, which the rank-one edit leaves free.'''
    first_error = float((problem.edited_outputs(edited_weights)[0]
                         - problem.targets[0]).abs().max())
    return EditMeasurement(
        target_error=first_error,
        protected_change=measured_edit(problem, edited_weights).protected_change)


def cases() -> dict[str, bool]:
    torch.manual_seed(0)
    torch.set_default_dtype(torch.float64)
    results = classification_cases()
    for name, passed in results.items():
        print(f'  {"ok  " if passed else "FAIL"}  {name}')
    return results | edit_cases()


if __name__ == '__main__':
    results = cases()
    failed = [name for name, passed in results.items() if not passed]
    print('all ok' if not failed else f'FAILED: {failed}')
    sys.exit(1 if failed else 0)
