# Claude Opus 5.5, effort 10.
'''Composing two inverse problems that are to be solved one after the other.

Preservation composes sequentially, and reaching a target does not, which section
5.5 of the note states. When both problems edit the same affine output slot by the
closed form, the cross term of experiment 2 predicts from the specifications alone
whether the second edit moves the outputs at the first edit's keys.
`compose_in_sequence` makes that prediction, and when the second edit disturbs the
first it compiles the conjunction of the two problems in its place. The
conjunction holds the requirements and the preservations of both, so its program
keeps both edits.

The note is `obsidian/06-practice/research/Compositional Inverse Compiler.md`.
'''
from dataclasses import dataclass, replace
from enum import Enum

import torch

import weight_space.algebra.solver_execution as solver_execution
import weight_space.algebra.solver_plan as solver_plan
import weight_space.inverse_compiler.algebra.multi_slot_synthesis as multi_slot_synthesis
import weight_space.inverse_compiler.data_structure.inverse_problem as inverse_problem
import weight_space.inverse_compiler.processing.compiler_passes as compiler_passes

INTERFERENCE_TOLERANCE = 1e-9


class CompositionStrategy(Enum):
    IN_SEQUENCE = 'the two programs run one after the other'
    CONJUNCTION = 'one program for the conjunction of the two problems'
    NO_PREDICTION = ('the two programs run one after the other, with no prediction of '
                     'their interference')


@dataclass(frozen=True, eq=False)
class SequentialComposition:
    strategy: CompositionStrategy
    prediction: multi_slot_synthesis.InterferencePrediction | None
    first: compiler_passes.CompilationState
    conjunction: compiler_passes.CompilationState | None


def conjunction_of(first: inverse_problem.InverseProblem,
                   second: inverse_problem.InverseProblem) -> inverse_problem.InverseProblem:
    return replace(first, decision_slots=first.decision_slots | second.decision_slots,
                   specification=inverse_problem.Specification(
                       requirements=(*first.specification.requirements,
                                     *second.specification.requirements),
                       preservations=(*first.specification.preservations,
                                      *second.specification.preservations),
                       objective=first.specification.objective))


def closed_form_slot(state: compiler_passes.CompilationState) -> str | None:
    result = state.result
    if (state.verification is None or len(result.steps) != 1
            or result.steps[0].solver
            is not compiler_passes.SolverKind.CLOSED_FORM_KEY_NULL_SPACE):
        return None
    return result.steps[0].slot_name


def edit_rows(state: compiler_passes.CompilationState, slot_name: str,
              weights: inverse_problem.SlotWeights
              ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    inputs, targets = compiler_passes.edit_inputs_and_targets(state.problem)
    keys = solver_plan.slot_keys(state.compiled, slot_name, inputs, weights)
    return (keys, solver_execution.target_rows(targets, keys),
            compiler_passes.protected_keys(state, slot_name, weights))


def predicted_interference(first: compiler_passes.CompilationState,
                           second: compiler_passes.CompilationState
                           ) -> multi_slot_synthesis.InterferencePrediction | None:
    slot = closed_form_slot(first)
    if slot is None or closed_form_slot(second) != slot:
        return None
    weights = compiler_passes.ordered_weights(first.compiled, first.problem.weights)
    return multi_slot_synthesis.sequential_interference(
        weights[slot], *edit_rows(first, slot, weights), *edit_rows(second, slot, weights))


def compose_in_sequence(first: inverse_problem.InverseProblem,
                        second: inverse_problem.InverseProblem) -> SequentialComposition:
    '''`second` is stated at the weights of `first`. Each is compiled at those
    weights, which is enough for the prediction because the keys of an affine
    output slot do not depend on the slot.'''
    first_state = compiler_passes.compile_inverse_problem(first)
    second_state = compiler_passes.compile_inverse_problem(second)
    prediction = predicted_interference(first_state, second_state)
    if prediction is None:
        return SequentialComposition(CompositionStrategy.NO_PREDICTION, None, first_state,
                                     None)
    if prediction.preserves_first or float(
            prediction.predicted_residual.abs().max()) <= INTERFERENCE_TOLERANCE:
        return SequentialComposition(CompositionStrategy.IN_SEQUENCE, prediction,
                                     first_state, None)
    return SequentialComposition(
        CompositionStrategy.CONJUNCTION, prediction, first_state,
        compiler_passes.compile_inverse_problem(conjunction_of(first, second)))
