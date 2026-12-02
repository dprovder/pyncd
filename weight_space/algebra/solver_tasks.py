# Claude Opus 5.5, effort 10.
'''The edit tasks on which `solver_plan` is compared with penalised fine-tuning.

Each task holds a compiled model, its weights, an `EditRequest` and inputs held
out from both sets. A target that the output slot alone cannot reach is the
output of a teacher whose upstream slot differs from the weights by a change
orthogonal to every protected activation of that slot, so a solution keeping the
protected outputs exactly is known to exist.

The second feed-forward task puts forty protected inputs in a twelve-dimensional
subspace of the sixteen input dimensions. Their thirty-two hidden ReLU codes then
span every hidden direction, so every edit key at `W2` lies in the protected span,
while `W1` keeps four free input directions.
'''
from dataclasses import dataclass

import torch

import construction_helpers as ch  # noqa: F401
import data_structure.Category as cat
import data_structure.Operators as ops
import notebooks.classic.attention_is_all_you_need as attention_is_all_you_need
import weight_space.algebra.solver_plan as solver_plan

FEED_FORWARD_SIZES = {'q': 1, 'm': 16, 'f': 32}
PROTECTED_SUBSPACE_SIZE = 12
INFEASIBLE_PROTECTED_COUNT = 40
HELD_OUT_COUNT = 64
ATTENTION_HELD_OUT_COUNT = 16


@dataclass(frozen=True)
class SolverTask:
    name: str
    model: solver_plan.ParametrisedModel
    weights: solver_plan.SlotWeights
    request: solver_plan.EditRequest
    held_out_inputs: tuple[solver_plan.ModelInputs, ...]
    teacher_weights: solver_plan.SlotWeights | None = None


def feed_forward_network() -> cat.Morphism:
    return cat.RawAxis.named('q') >> (
        ops.Linear.template('m', 'f', name='1')
        @ ops.ReLU.template(name='ReLU')
        @ ops.Linear.template('f', 'm', name='2'))


def shape_of(array: cat.Array, sizes: dict[str, int]) -> list[int]:
    return [sizes[axis.uid._name.to_bodies()] for axis in array.shape()]


def scaled_random_weights(model: solver_plan.ParametrisedModel,
                          sizes: dict[str, int]) -> solver_plan.SlotWeights:
    weights = {}
    for name, wire in model.flat.slot_wires:
        shape = shape_of(wire.obj, sizes)
        input_size = model.factors[name].site.input_rank
        fan_in = int(torch.tensor(shape[:input_size]).prod())
        weights[name] = torch.randn(*shape, dtype=torch.float64) / fan_in ** 0.5
    return weights


def teacher_weights(model: solver_plan.ParametrisedModel, slot_name: str,
                    protected_inputs: tuple[solver_plan.ModelInputs, ...],
                    weights: solver_plan.SlotWeights,
                    change_norm: float) -> solver_plan.SlotWeights:
    basis = solver_plan.free_input_basis(model, slot_name, protected_inputs, weights)
    change = basis @ torch.randn(basis.shape[1], dtype=torch.float64)
    return weights | {slot_name: weights[slot_name] + (
        change * change_norm / change.norm()).reshape(weights[slot_name].shape)}


def outputs_of_teacher(model: solver_plan.ParametrisedModel,
                       edit_inputs: tuple[solver_plan.ModelInputs, ...],
                       teacher: solver_plan.SlotWeights) -> tuple[torch.Tensor, ...]:
    return tuple(model.output_at(model_inputs, teacher) for model_inputs in edit_inputs)


def feed_forward_inputs(count: int, size: int) -> solver_plan.ModelInputs:
    return (torch.randn(count, size, dtype=torch.float64),)


def feasible_feed_forward_task() -> SolverTask:
    model = solver_plan.compile_parametrised_model(
        feed_forward_network(), FEED_FORWARD_SIZES)
    weights = scaled_random_weights(model, FEED_FORWARD_SIZES)
    model_size = FEED_FORWARD_SIZES['m']
    edit_inputs = (feed_forward_inputs(2, model_size),)
    current = model.output_at(edit_inputs[0], weights)
    return SolverTask(
        name='ffn feasible',
        model=model, weights=weights,
        request=solver_plan.EditRequest(
            edit_inputs=edit_inputs,
            edit_targets=(current + torch.randn_like(current),),
            protected_inputs=(feed_forward_inputs(8, model_size),)),
        held_out_inputs=(feed_forward_inputs(HELD_OUT_COUNT, model_size),))


def infeasible_feed_forward_task(teacher_change_norm: float) -> SolverTask:
    model = solver_plan.compile_parametrised_model(
        feed_forward_network(), FEED_FORWARD_SIZES)
    weights = scaled_random_weights(model, FEED_FORWARD_SIZES)
    model_size = FEED_FORWARD_SIZES['m']
    subspace = torch.linalg.qr(torch.randn(model_size, PROTECTED_SUBSPACE_SIZE,
                                           dtype=torch.float64)).Q
    protected_inputs = ((torch.randn(INFEASIBLE_PROTECTED_COUNT, PROTECTED_SUBSPACE_SIZE,
                                     dtype=torch.float64) @ subspace.T,),)
    edit_inputs = (feed_forward_inputs(2, model_size),)
    teacher = teacher_weights(model, 'W1', protected_inputs, weights, teacher_change_norm)
    return SolverTask(
        name=f'ffn infeasible at W2, teacher change {teacher_change_norm:g}',
        model=model, weights=weights,
        request=solver_plan.EditRequest(
            edit_inputs=edit_inputs,
            edit_targets=outputs_of_teacher(model, edit_inputs, teacher),
            protected_inputs=protected_inputs),
        held_out_inputs=(feed_forward_inputs(HELD_OUT_COUNT, model_size),),
        teacher_weights=teacher)


def attention_sequence(sizes: dict[str, int]) -> solver_plan.ModelInputs:
    return (torch.randn(sizes['x'], sizes['m'], dtype=torch.float64),)


def attention_task(name: str, sizes: dict[str, int], protected_count: int) -> SolverTask:
    model = solver_plan.compile_parametrised_model(
        attention_is_all_you_need.encoder_self_attention(), sizes)
    weights = scaled_random_weights(model, sizes)
    protected_inputs = tuple(attention_sequence(sizes) for _ in range(protected_count))
    edit_inputs = (attention_sequence(sizes),)
    teacher = teacher_weights(model, 'W^{V}', protected_inputs, weights, change_norm=2.0)
    return SolverTask(
        name=name,
        model=model, weights=weights,
        request=solver_plan.EditRequest(
            edit_inputs=edit_inputs,
            edit_targets=outputs_of_teacher(model, edit_inputs, teacher),
            protected_inputs=protected_inputs),
        held_out_inputs=tuple(attention_sequence(sizes)
                              for _ in range(ATTENTION_HELD_OUT_COUNT)),
        teacher_weights=teacher)


def feasible_attention_task() -> SolverTask:
    return attention_task('attention feasible', {'x': 3, 'm': 12, 'h': 2, 'k': 4},
                          protected_count=1)


def infeasible_attention_task() -> SolverTask:
    return attention_task('attention infeasible at W^{O}',
                          {'x': 3, 'm': 12, 'h': 2, 'k': 2}, protected_count=2)
