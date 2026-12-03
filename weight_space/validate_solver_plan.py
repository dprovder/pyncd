# Claude Opus 5.5, effort 10.
'''Checking the feasibility test, the edit planner and its comparison with fine-tuning.

The tasks are built by `weight_space.algebra.solver_tasks`. For each one the
validator prints the feasibility of the closed form at the affine slot writing
the output, the plan, and a table of the planner against penalised fine-tuning of
every slot with Adam at two penalties. The columns are the largest edit residual,
the largest change at the protected inputs, the largest change at held-out
inputs, the norm of the weight change, the wall time and the example passes.

The folder of this file is taken off the import path, because its `algebra`
folder would otherwise hide the package's top-level `algebra`.
'''
import pathlib
import sys
from dataclasses import dataclass

FEATURE_FOLDER = pathlib.Path(__file__).resolve().parent
sys.path = [str(FEATURE_FOLDER.parent),
            *(entry for entry in sys.path
              if pathlib.Path(entry or '.').resolve() != FEATURE_FOLDER)]

import torch  # noqa: E402

import weight_space.algebra.solver_execution as solver_execution  # noqa: E402
import weight_space.algebra.solver_finetuning as solver_finetuning  # noqa: E402
import weight_space.algebra.solver_plan as solver_plan  # noqa: E402
import weight_space.algebra.solver_tasks as solver_tasks  # noqa: E402

EXACT_RESIDUAL = 1e-8
EXACT_DRIFT = 1e-10
FINETUNING_STEPS = 500
FINETUNING_LEARNING_RATE = 1e-2
FINETUNING_PENALTIES = (1.0, 100.0)
CLOSED_FORM = solver_plan.EditSolver.CLOSED_FORM_NULL_SPACE
GAUSS_NEWTON = solver_plan.EditSolver.PROJECTED_GAUSS_NEWTON
GRADIENT = solver_plan.EditSolver.PROJECTED_GRADIENT


@dataclass(frozen=True)
class EditMeasurement:
    edit_residual: float
    protected_drift: float
    held_out_drift: float
    change_norm: float


def report(label: str, holds: bool, detail: str) -> dict[str, bool]:
    print(f'  {label:52} {"ok" if holds else "FAIL"}  {detail}')
    return {label: holds}


def measure(task: solver_tasks.SolverTask,
            edited: solver_plan.SlotWeights) -> EditMeasurement:
    model, request, original = task.model, task.request, task.weights
    return EditMeasurement(
        edit_residual=float(solver_plan.edit_residual(model, request, edited).abs().max()),
        protected_drift=float((model.outputs_at(request.protected_inputs, edited)
                               - model.outputs_at(request.protected_inputs, original))
                              .abs().max()),
        held_out_drift=float((model.outputs_at(task.held_out_inputs, edited)
                              - model.outputs_at(task.held_out_inputs, original))
                             .abs().max()),
        change_norm=float(sum((edited[name] - original[name]).pow(2).sum()
                              for name in original) ** 0.5))


def table_row(method: str, measurement: EditMeasurement,
              outcome: solver_execution.EditOutcome) -> str:
    return (f'      {method:22} residual {measurement.edit_residual:8.1e}  protected '
            f'{measurement.protected_drift:8.1e}  held-out {measurement.held_out_drift:8.1e}'
            f'  |Δθ| {measurement.change_norm:6.3f}  {outcome.seconds:6.3f} s  '
            f'{outcome.example_passes:7d} passes')


def solvers_of(plan: solver_plan.EditPlan) -> tuple[solver_plan.EditSolver, ...]:
    return tuple(step.solver for step in plan.steps)


def teacher_activation_changes(task: solver_tasks.SolverTask) -> int:
    '''The hidden units whose ReLU switches on or off at an edit input between
    the weights and the teacher.'''
    def active(weights: solver_plan.SlotWeights) -> torch.Tensor:
        return solver_plan.slot_keys(task.model, 'W2', task.request.edit_inputs,
                                     weights) > 0
    return int((active(task.weights) != active(task.teacher_weights)).sum())


def compare_with_finetuning(task: solver_tasks.SolverTask,
                            planner: EditMeasurement) -> dict[str, bool]:
    results: dict[str, bool] = {}
    for penalty in FINETUNING_PENALTIES:
        outcome = solver_finetuning.penalised_finetuning(
            task.model, task.request, task.weights,
            solver_finetuning.FineTuningSettings(
                penalty=penalty, steps=FINETUNING_STEPS,
                learning_rate=FINETUNING_LEARNING_RATE))
        finetuned = measure(task, outcome.weights)
        print(table_row(f'fine-tuning λ={penalty:g}', finetuned, outcome))
        results |= report(
            f'{task.name}: planner drifts less than λ={penalty:g}',
            planner.protected_drift < finetuned.protected_drift,
            f'{planner.protected_drift:.1e} against {finetuned.protected_drift:.1e}')
    return results


def check_task(task: solver_tasks.SolverTask,
               expected_feasibility: solver_plan.Feasibility,
               expected_solvers: tuple[solver_plan.EditSolver, ...],
               expects_exact_edit: bool) -> dict[str, bool]:
    plan = solver_plan.plan_edit(task.model, task.request, task.weights)
    print(f'    plan for {task.name}: {plan.describe()}')
    for step in plan.steps:
        print(f'      reason: {step.reason}')
    results = report(
        f'{task.name}: feasibility', plan.feasibility.feasibility is expected_feasibility,
        f'{plan.feasibility.feasibility.value}')
    results |= report(f'{task.name}: plan', solvers_of(plan) == expected_solvers,
                      ', '.join(solver.value for solver in solvers_of(plan)))
    outcome = solver_execution.execute_plan(task.model, plan, task.request, task.weights)
    planner = measure(task, outcome.weights)
    print(table_row('planner', planner, outcome))
    edit_holds = (planner.edit_residual < EXACT_RESIDUAL if expects_exact_edit
                  else planner.edit_residual > 1e-3)
    results |= report(
        f'{task.name}: planner keeps protected outputs, edit '
        f'{"exact" if expects_exact_edit else "missed"}',
        edit_holds and planner.protected_drift < EXACT_DRIFT,
        f'residual {planner.edit_residual:.1e}, drift {planner.protected_drift:.1e}, '
        f'iterations {[record.iterations for record in outcome.records]}')
    return results | compare_with_finetuning(task, planner)


def check_closed_form_alone_misses(task: solver_tasks.SolverTask) -> dict[str, bool]:
    output_slot = task.model.affine_output_slot()
    plan = solver_plan.EditPlan(
        steps=(solver_plan.PlanStep(slot_names=(output_slot,), solver=CLOSED_FORM,
                                    reason='closed form alone, against the plan'),),
        feasibility=None)
    outcome = solver_execution.execute_plan(task.model, plan, task.request, task.weights)
    alone = measure(task, outcome.weights)
    return report(f'{task.name}: closed form at {output_slot} alone misses',
                  alone.edit_residual > 1e-2 and alone.protected_drift < EXACT_DRIFT,
                  f'residual {alone.edit_residual:.1e}, drift {alone.protected_drift:.1e}')


def check_projected_gradient(task: solver_tasks.SolverTask) -> dict[str, bool]:
    plan = solver_plan.plan_edit(task.model, task.request, task.weights,
                                 gauss_newton_entry_limit=0)
    outcome = solver_execution.execute_plan(task.model, plan, task.request, task.weights)
    gradient = measure(task, outcome.weights)
    print(table_row('planner, gradient', gradient, outcome))
    initial = float(solver_plan.edit_residual(
        task.model, task.request, task.weights).abs().max())
    return report(
        f'{task.name}: projected gradient keeps protected outputs',
        solvers_of(plan) == (GRADIENT, CLOSED_FORM)
        and gradient.protected_drift < EXACT_DRIFT and gradient.edit_residual < initial,
        f'residual {initial:.1e} -> {gradient.edit_residual:.1e} in '
        f'{outcome.records[0].iterations} iterations, drift {gradient.protected_drift:.1e}')


def cases() -> dict[str, bool]:
    results: dict[str, bool] = {}
    results |= check_task(solver_tasks.feasible_feed_forward_task(),
                          solver_plan.Feasibility.FEASIBLE, (CLOSED_FORM,), True)
    for teacher_change_norm, expects_exact_edit in ((0.3, True), (2.0, False)):
        task = solver_tasks.infeasible_feed_forward_task(teacher_change_norm)
        unit_changes = teacher_activation_changes(task)
        results |= report(f'{task.name}: teacher switches ReLU units',
                          expects_exact_edit or unit_changes > 0,
                          f'{unit_changes} unit changes at the edit inputs')
        results |= check_task(task, solver_plan.Feasibility.INFEASIBLE,
                              (GAUSS_NEWTON, CLOSED_FORM), expects_exact_edit)
        results |= check_closed_form_alone_misses(task)
        if expects_exact_edit:
            results |= check_projected_gradient(task)
    results |= check_task(solver_tasks.feasible_attention_task(),
                          solver_plan.Feasibility.FEASIBLE, (CLOSED_FORM,), True)
    infeasible_attention = solver_tasks.infeasible_attention_task()
    results |= check_task(infeasible_attention, solver_plan.Feasibility.INFEASIBLE,
                          (GAUSS_NEWTON, CLOSED_FORM), True)
    return results | check_closed_form_alone_misses(infeasible_attention)


if __name__ == '__main__':
    torch.manual_seed(0)
    results = cases()
    failed = [label for label, holds in results.items() if not holds]
    print('all ok' if not failed else f'FAILED: {failed}')
    sys.exit(1 if failed else 0)
