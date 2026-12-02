# Claude Opus 5.5, effort 10.
'''The projected Gauss–Newton step of experiment 10, for any decision slot that the
classification isolates, with no knowledge of the architecture.

`weight_space.algebra.factored_upstream_edit` wrote the step for the feed-forward
`c_proj` of GPT-2 through hooks on the `transformers` model. The step needs four
facts, and each one is available from the expression or from linear algebra.

- The slot is the weight of one `Linear` whose key the slot does not reach. The
  pullback rule of `weight_space/inverse_compiler/registries/preservation_pullback.py`
  states it, so a change orthogonal to every protected key keeps every protected
  output to every order.
- The derivative of the result of that `Linear` in its weight is the key tensored
  with the identity, the `Linear` rule of `para/registries/derivative.py`.
- The derivative of the watched outputs in the result of that `Linear` is the
  reverse derivative of the rest of the model, compiled by
  `weight_space.algebra.structured_jacobian.compile_slot_factors` and differentiated
  by torch.
- The change of least norm that solves the linearised equations among the changes
  `ΔW = Ũᵀ G` is `G = Jᵀ (J (Ũ Ũᵀ ⊗ I) Jᵀ + μ I)⁻¹ r`, the dual form of the step,
  where `Ũ` holds the edit keys with their component in the protected span removed.

The note is `obsidian/06-practice/research/Compositional Inverse Compiler.md`.
'''
from collections.abc import Sequence
from dataclasses import dataclass

import torch

import weight_space.algebra.constrained_edit as constrained_edit
import weight_space.algebra.solver_execution as solver_execution
import weight_space.algebra.solver_plan as solver_plan
import weight_space.algebra.structured_jacobian as structured_jacobian
import weight_space.inverse_compiler.data_structure.inverse_problem as inverse_problem

EQUAL_RESIDUAL_TOLERANCE = 1e-6


@dataclass(frozen=True, eq=False)
class WatchedRequirement:
    '''The output entries at the flat indices `watched_entries[i]` of the output at
    `inputs[i]` are to equal `targets[i]`.'''
    inputs: tuple[inverse_problem.ModelInputs, ...]
    watched_entries: tuple[torch.Tensor, ...]
    targets: tuple[torch.Tensor, ...]


@dataclass(frozen=True, eq=False)
class FactoredSlotProblem:
    slot_name: str
    requirement: WatchedRequirement
    edit_keys: torch.Tensor
    projected_edit_keys: torch.Tensor
    rows_per_input: tuple[int, ...]
    protected_key_rank: int

    def key_gram(self) -> torch.Tensor:
        return self.projected_edit_keys @ self.projected_edit_keys.T

    def row_slices(self) -> tuple[slice, ...]:
        starts = [0]
        for count in self.rows_per_input:
            starts.append(starts[-1] + count)
        return tuple(slice(start, end) for start, end in zip(starts, starts[1:]))

    def free_dimension(self, output_width: int) -> int:
        return (self.edit_keys.shape[1] - self.protected_key_rank) * output_width


@dataclass(frozen=True)
class GaussNewtonSettings:
    iteration_limit: int = solver_execution.ITERATION_LIMIT
    residual_tolerance: float = solver_execution.RESIDUAL_TOLERANCE
    damping: float = solver_execution.GAUSS_NEWTON_DAMPING
    halving_limit: int = solver_execution.HALVING_LIMIT


@dataclass(frozen=True, eq=False)
class SlotEditOutcome:
    '''`weight_change` has the shape of the slot, and `residual_norms` holds the
    norm of the watched residual before each iteration and after the last.'''
    weight_change: torch.Tensor
    iterations: int
    residual_norms: tuple[float, ...]


@dataclass(frozen=True)
class LinearisedCandidate:
    slot_name: str
    null_dimension: int
    relative_linearised_residual: float
    predicted_change_norm: float

    def ordering_key(self) -> tuple[float, float]:
        residual = (0.0 if self.relative_linearised_residual < EQUAL_RESIDUAL_TOLERANCE
                    else self.relative_linearised_residual)
        return residual, self.predicted_change_norm


def orthonormal_protected_basis(protected_keys: torch.Tensor, key_size: int) -> torch.Tensor:
    if protected_keys.shape[0] == 0:
        return torch.zeros(key_size, 0, dtype=protected_keys.dtype)
    return structured_jacobian.orthonormal_row_space(protected_keys)


def factored_slot_problem(model: solver_plan.ParametrisedModel, slot_name: str,
                          requirement: WatchedRequirement, protected_keys: torch.Tensor,
                          weights: inverse_problem.SlotWeights) -> FactoredSlotProblem:
    per_input = [solver_plan.slot_keys(model, slot_name, (model_inputs,), weights)
                 for model_inputs in requirement.inputs]
    edit_keys = torch.cat(per_input)
    basis = orthonormal_protected_basis(protected_keys, edit_keys.shape[1])
    return FactoredSlotProblem(
        slot_name=slot_name, requirement=requirement, edit_keys=edit_keys,
        projected_edit_keys=edit_keys - edit_keys @ basis @ basis.T,
        rows_per_input=tuple(keys.shape[0] for keys in per_input),
        protected_key_rank=basis.shape[1])


def output_change_rows(problem: FactoredSlotProblem,
                       coefficients: torch.Tensor) -> tuple[torch.Tensor, ...]:
    '''`U ΔW = Ũ Ũᵀ G`, cut into the rows of each input.'''
    changes = problem.key_gram() @ coefficients
    return tuple(changes[rows] for rows in problem.row_slices())


def watched_outputs(model: solver_plan.ParametrisedModel, problem: FactoredSlotProblem,
                    weights: inverse_problem.SlotWeights, input_index: int,
                    change_rows: torch.Tensor) -> torch.Tensor:
    factors = model.factors[problem.slot_name]
    model_inputs = problem.requirement.inputs[input_index]
    values = tuple(weights.values())
    activation = factors.activation_of(*model_inputs, *values)
    slot_output = factors.consumer_of(weights[problem.slot_name], activation)
    changed = slot_output + constrained_edit.slot_output_from_rows(
        change_rows, slot_output.shape, factors.site)
    output = (changed if factors.downstream_of is None
              else factors.downstream_of(*model_inputs, changed, *values))
    return output.reshape(-1)[problem.requirement.watched_entries[input_index]]


def watched_residual(model: solver_plan.ParametrisedModel, problem: FactoredSlotProblem,
                     weights: inverse_problem.SlotWeights,
                     coefficients: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        return torch.cat([
            target.reshape(-1) - watched_outputs(model, problem, weights, index, change)
            for index, (target, change) in enumerate(
                zip(problem.requirement.targets, output_change_rows(problem, coefficients)))])


def watched_jacobian(model: solver_plan.ParametrisedModel, problem: FactoredSlotProblem,
                     weights: inverse_problem.SlotWeights,
                     coefficients: torch.Tensor) -> torch.Tensor:
    '''The Jacobian of the watched outputs with respect to the result of the slot's
    `Linear` at every edit row, `[watched entries, rows, width]`. It is zero between
    the outputs of one input and the rows of another.'''
    changes = output_change_rows(problem, coefficients)
    width = coefficients.shape[1]
    entry_count = sum(len(entries) for entries in problem.requirement.watched_entries)
    jacobian = torch.zeros(entry_count, problem.edit_keys.shape[0], width,
                           dtype=coefficients.dtype)
    row = 0
    for index, (change, rows) in enumerate(zip(changes, problem.row_slices())):
        block = torch.autograd.functional.jacobian(
            lambda varied: watched_outputs(model, problem, weights, index, varied), change)
        jacobian[row:row + block.shape[0], rows] = block
        row += block.shape[0]
    return jacobian


def dual_normal_matrix(jacobian: torch.Tensor, key_gram: torch.Tensor) -> torch.Tensor:
    '''`A = J (Ũ Ũᵀ ⊗ I) Jᵀ`.'''
    return torch.einsum('rpw,pq,sqw->rs', jacobian, key_gram, jacobian)


def gauss_newton_coefficients(jacobian: torch.Tensor, key_gram: torch.Tensor,
                              residual: torch.Tensor, damping: float) -> torch.Tensor:
    normal = dual_normal_matrix(jacobian, key_gram)
    scale = damping * float(normal.diagonal().max())
    dual = torch.linalg.solve(
        normal + scale * torch.eye(normal.shape[0], dtype=normal.dtype), residual)
    return torch.einsum('rpw,r->pw', jacobian, dual)


def linearised_candidate(model: solver_plan.ParametrisedModel,
                         problem: FactoredSlotProblem,
                         weights: inverse_problem.SlotWeights) -> LinearisedCandidate:
    '''The residual left by the first undamped linearised step relative to the
    residual before it, and the `‖ΔW‖` of that step, `sqrt(yᵀ A y)`.'''
    width = weights[problem.slot_name].numel() // problem.edit_keys.shape[1]
    coefficients = torch.zeros(problem.edit_keys.shape[0], width,
                               dtype=problem.edit_keys.dtype)
    residual = watched_residual(model, problem, weights, coefficients)
    normal = dual_normal_matrix(watched_jacobian(model, problem, weights, coefficients),
                                problem.key_gram())
    dual = torch.linalg.pinv(normal, rtol=solver_execution.PSEUDO_INVERSE_RELATIVE_TOLERANCE,
                             hermitian=True) @ residual
    residual_norm = float(residual.norm())
    return LinearisedCandidate(
        slot_name=problem.slot_name, null_dimension=problem.free_dimension(width),
        relative_linearised_residual=(float((residual - normal @ dual).norm()) / residual_norm
                                      if residual_norm > 0 else 0.0),
        predicted_change_norm=max(float(dual @ normal @ dual), 0.0) ** 0.5)


def halved_until_decrease(model: solver_plan.ParametrisedModel,
                          problem: FactoredSlotProblem,
                          weights: inverse_problem.SlotWeights, coefficients: torch.Tensor,
                          step: torch.Tensor, current_norm: float,
                          halving_limit: int) -> tuple[torch.Tensor, float] | None:
    for halving in range(halving_limit):
        trial = coefficients + step / 2 ** halving
        trial_norm = float(watched_residual(model, problem, weights, trial).norm())
        if trial_norm < current_norm:
            return trial, trial_norm
    return None


def gauss_newton_slot_edit(model: solver_plan.ParametrisedModel,
                           problem: FactoredSlotProblem,
                           weights: inverse_problem.SlotWeights,
                           settings: GaussNewtonSettings) -> SlotEditOutcome:
    width = weights[problem.slot_name].numel() // problem.edit_keys.shape[1]
    key_gram = problem.key_gram()
    coefficients = torch.zeros(problem.edit_keys.shape[0], width,
                               dtype=problem.edit_keys.dtype)
    norms = [float(watched_residual(model, problem, weights, coefficients).norm())]
    iterations = 0
    while iterations < settings.iteration_limit and norms[-1] > settings.residual_tolerance:
        residual = watched_residual(model, problem, weights, coefficients)
        step = gauss_newton_coefficients(
            watched_jacobian(model, problem, weights, coefficients), key_gram, residual,
            settings.damping)
        improved = halved_until_decrease(model, problem, weights, coefficients, step,
                                         norms[-1], settings.halving_limit)
        if improved is None:
            break
        coefficients, improved_norm = improved
        norms.append(improved_norm)
        iterations += 1
    return SlotEditOutcome(
        weight_change=(problem.projected_edit_keys.T @ coefficients).reshape(
            weights[problem.slot_name].shape),
        iterations=iterations, residual_norms=tuple(norms))


def every_entry(requirement: inverse_problem.ExactOutputEquality) -> WatchedRequirement:
    return WatchedRequirement(
        inputs=requirement.inputs,
        watched_entries=tuple(torch.arange(target.numel()) for target in requirement.targets),
        targets=requirement.targets)


def merged_watched(requirements: Sequence[WatchedRequirement]) -> WatchedRequirement:
    return WatchedRequirement(
        inputs=tuple(model_inputs for requirement in requirements
                     for model_inputs in requirement.inputs),
        watched_entries=tuple(entries for requirement in requirements
                              for entries in requirement.watched_entries),
        targets=tuple(target for requirement in requirements
                      for target in requirement.targets))
