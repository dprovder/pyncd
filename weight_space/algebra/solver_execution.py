# Claude Opus 5.5, effort 10.
'''Carrying out an `EditPlan` of `weight_space.algebra.solver_plan`.

The closed-form step at an affine slot writing the output solves two sets of
equations for the change `ΔW` of the weight, read as a matrix from key entries to
output entries. With `U_p` the protected keys and `D_p` the change that returns
the protected outputs to their values before the edit, the first part is the
least-norm solution of `U_p ΔW = D_p`. With `U_e` the edit keys, `Q` the edit keys
projected off the protected span and `R` the edit residual left by the first
part, the second part is `Qᵀ (Q Qᵀ)⁺ R`. The second part leaves every protected
key unchanged, and it removes the whole residual when `Q` has full row rank.

The iterative steps change one upstream slot inside a null space of the protected
outputs. Projected Gauss–Newton solves the damped linearised least-squares
problem in that null space at each iteration, and projected gradient descent
follows the projected gradient of half the squared residual. Both halve a step
until the residual decreases.
'''
import time
from collections.abc import Sequence
from dataclasses import dataclass

import torch

import weight_space.algebra.solver_plan as solver_plan
import weight_space.algebra.structured_jacobian as structured_jacobian

ITERATION_LIMIT = 30
GRADIENT_ITERATION_LIMIT = 400
RESIDUAL_TOLERANCE = 1e-10
GAUSS_NEWTON_DAMPING = 1e-9
HALVING_LIMIT = 30
PSEUDO_INVERSE_RELATIVE_TOLERANCE = 1e-9


@dataclass(frozen=True)
class StepRecord:
    step: solver_plan.PlanStep
    iterations: int
    edit_residual_after: float


@dataclass(frozen=True)
class EditOutcome:
    weights: solver_plan.SlotWeights
    records: tuple[StepRecord, ...]
    example_passes: int
    seconds: float


def with_slot_changed(weights: solver_plan.SlotWeights, slot_name: str,
                      flat_change: torch.Tensor) -> solver_plan.SlotWeights:
    return weights | {slot_name: weights[slot_name]
                      + flat_change.reshape(weights[slot_name].shape)}


def output_rows(model: solver_plan.ParametrisedModel, inputs: Sequence[solver_plan.ModelInputs], keys: torch.Tensor,
                weights: solver_plan.SlotWeights) -> torch.Tensor:
    return solver_plan.slot_output_rows(model.outputs_at(inputs, weights), keys)


def target_rows(targets: tuple[torch.Tensor, ...], keys: torch.Tensor) -> torch.Tensor:
    return solver_plan.slot_output_rows(
        torch.cat([target.reshape(-1) for target in targets]), keys)


def closed_form_correction(model: solver_plan.ParametrisedModel, slot_name: str,
                           request: solver_plan.EditRequest,
                           reference_protected_outputs: torch.Tensor,
                           weights: solver_plan.SlotWeights) -> solver_plan.SlotWeights:
    edit_keys = solver_plan.slot_keys(model, slot_name, request.edit_inputs, weights)
    protected_keys = solver_plan.slot_keys(
        model, slot_name, request.protected_inputs, weights)
    protected_drift_correction = solver_plan.slot_output_rows(
        reference_protected_outputs, protected_keys) - output_rows(
        model, request.protected_inputs, protected_keys, weights)
    protected_part = torch.linalg.pinv(
        protected_keys, rtol=PSEUDO_INVERSE_RELATIVE_TOLERANCE) @ protected_drift_correction
    remaining_edit = (target_rows(request.edit_targets, edit_keys)
                      - output_rows(model, request.edit_inputs, edit_keys, weights)
                      - edit_keys @ protected_part)
    protected_basis = structured_jacobian.orthonormal_row_space(protected_keys)
    projected = edit_keys - edit_keys @ protected_basis @ protected_basis.T
    edit_part = projected_least_norm_solution(projected, edit_keys, remaining_edit)
    return with_slot_changed(weights, slot_name, (protected_part + edit_part).reshape(-1))


def projected_least_norm_solution(projected: torch.Tensor, edit_keys: torch.Tensor,
                                  remaining_edit: torch.Tensor) -> torch.Tensor:
    '''`Qᵀ (Q Qᵀ)⁺ R`, written as `V S⁻¹ Uᵀ R` from the singular value
    decomposition `Q = U S Vᵀ`. Singular values below the feasibility tolerance
    times the largest singular value of the edit keys are dropped, so edit keys
    lying in the protected span contribute nothing.'''
    left, values, right_transposed = torch.linalg.svd(projected, full_matrices=False)
    edit_scale = float(torch.linalg.svdvals(edit_keys).max())
    kept = values > solver_plan.FEASIBILITY_RELATIVE_TOLERANCE * edit_scale
    return (right_transposed[kept].T / values[kept]) @ (left[:, kept].T @ remaining_edit)


def residual_norm(model: solver_plan.ParametrisedModel, request: solver_plan.EditRequest,
                  weights: solver_plan.SlotWeights) -> float:
    return float(solver_plan.edit_residual(model, request, weights).norm())


def halved_until_decrease(model: solver_plan.ParametrisedModel,
                          request: solver_plan.EditRequest, slot_name: str,
                          weights: solver_plan.SlotWeights, flat_step: torch.Tensor,
                          current_norm: float) -> solver_plan.SlotWeights | None:
    for halving in range(HALVING_LIMIT):
        trial = with_slot_changed(weights, slot_name, flat_step / 2 ** halving)
        if residual_norm(model, request, trial) < current_norm:
            return trial
    return None


def gauss_newton_direction(jacobian: torch.Tensor, basis: torch.Tensor,
                           residual: torch.Tensor) -> torch.Tensor:
    projected = jacobian @ basis
    normal = projected.T @ projected
    damping = GAUSS_NEWTON_DAMPING * float(normal.diagonal().max())
    coefficients = torch.linalg.solve(
        normal + damping * torch.eye(normal.shape[0], dtype=normal.dtype),
        projected.T @ residual)
    return basis @ coefficients


def gradient_direction(jacobian: torch.Tensor, basis: torch.Tensor,
                       residual: torch.Tensor) -> torch.Tensor:
    projected_gradient = basis @ (basis.T @ (jacobian.T @ residual))
    curvature = float((jacobian @ projected_gradient).norm() ** 2)
    return projected_gradient * float(projected_gradient.norm() ** 2) / curvature


def iterative_edit(model: solver_plan.ParametrisedModel, step: solver_plan.PlanStep,
                   request: solver_plan.EditRequest,
                   weights: solver_plan.SlotWeights) -> tuple[solver_plan.SlotWeights, int]:
    slot_name = step.slot_names[0]
    direction_of = (gauss_newton_direction
                    if step.solver is solver_plan.EditSolver.PROJECTED_GAUSS_NEWTON
                    else gradient_direction)
    limit = (ITERATION_LIMIT if step.solver is solver_plan.EditSolver.PROJECTED_GAUSS_NEWTON
             else GRADIENT_ITERATION_LIMIT)
    basis = solver_plan.null_basis(model, slot_name, step.null_space_kind,
                                   request.protected_inputs, weights)
    for iteration in range(limit):
        residual = solver_plan.edit_residual(model, request, weights)
        if float(residual.norm()) < RESIDUAL_TOLERANCE:
            return weights, iteration
        if step.null_space_kind is solver_plan.NullSpaceKind.FIRST_ORDER and iteration:
            basis = solver_plan.null_basis(model, slot_name, step.null_space_kind,
                                           request.protected_inputs, weights)
        jacobian = solver_plan.edit_jacobian(model, slot_name, request, weights)
        improved = halved_until_decrease(
            model, request, slot_name, weights,
            direction_of(jacobian, basis, residual), float(residual.norm()))
        if improved is None:
            return weights, iteration
        weights = improved
    return weights, limit


def execute_plan(model: solver_plan.ParametrisedModel, plan: solver_plan.EditPlan,
                 request: solver_plan.EditRequest,
                 weights: solver_plan.SlotWeights) -> EditOutcome:
    start_passes = model.counter.example_passes
    start = time.perf_counter()
    reference_protected_outputs = model.outputs_at(request.protected_inputs, weights)
    records = []
    for step in plan.steps:
        iterations = 1
        if step.solver is solver_plan.EditSolver.CLOSED_FORM_NULL_SPACE:
            weights = closed_form_correction(model, step.slot_names[0], request,
                                             reference_protected_outputs, weights)
        else:
            weights, iterations = iterative_edit(model, step, request, weights)
        records.append(StepRecord(step=step, iterations=iterations,
                                  edit_residual_after=residual_norm(model, request, weights)))
    return EditOutcome(weights=weights, records=tuple(records),
                       example_passes=model.counter.example_passes - start_passes,
                       seconds=time.perf_counter() - start)
