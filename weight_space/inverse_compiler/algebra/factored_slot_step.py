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

The functions from `general_slot_problem` onwards take the same step on the
evaluated pyncd expression of `expression_evaluation`, for a slot read by any
operation that has a rule in `preservation_pullback` and `slot_derivative_structure`:
a weight or bias of a `Linear`, an operand of an `Einops`, a summand of an
`AdditionOp`, read once, at several tied readers, or once per iteration of a loop.
The slot is arranged as a matrix whose rows are its positions contracted against
the key, and the key rows are read from the operands of every reader at every
iteration. `J` is obtained by adding offsets to the results of the readers in the
evaluator, so no cut of the expression is compiled. The dual system is solved
directly or by conjugate gradients on matrix-free products with `J`, as
`solver_selection` chooses.

The note is `obsidian/06-practice/research/Compositional Inverse Compiler.md`.
'''
from collections.abc import Sequence
from dataclasses import dataclass

import torch

import weight_space.algebra.constrained_edit as constrained_edit
import weight_space.algebra.solver_execution as solver_execution
import weight_space.algebra.solver_plan as solver_plan
import weight_space.algebra.structured_jacobian as structured_jacobian
import weight_space.inverse_compiler.algebra.expression_evaluation as expression_evaluation
import weight_space.inverse_compiler.algebra.slot_reading as slot_reading
import weight_space.inverse_compiler.algebra.solver_selection as solver_selection
import weight_space.inverse_compiler.data_structure.inverse_problem as inverse_problem
import weight_space.inverse_compiler.registries.slot_derivative_structure as slot_derivative_structure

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


@dataclass(frozen=True)
class SlotLayout:
    '''The slot's positions contracted against its key and the positions passed to
    the result, by position, from the pullback rule.'''
    slot_shape: tuple[int, ...]
    key_positions: tuple[int, ...]
    free_positions: tuple[int, ...]

    def key_size(self) -> int:
        return int(torch.tensor([self.slot_shape[p] for p in self.key_positions]).prod())

    def as_matrix(self, slot_change: torch.Tensor) -> torch.Tensor:
        return slot_change.permute(*self.key_positions, *self.free_positions).reshape(
            self.key_size(), -1)

    def as_slot(self, matrix: torch.Tensor) -> torch.Tensor:
        order = (*self.key_positions, *self.free_positions)
        arranged = matrix.reshape(*(self.slot_shape[position] for position in order))
        return arranged.permute(*(order.index(position) for position in range(len(order))))


def slot_layout(reading: slot_reading.SlotReading, slot_shape: tuple[int, ...]) -> SlotLayout:
    orthogonality = reading.readers[0].orthogonality
    return SlotLayout(slot_shape=slot_shape, key_positions=orthogonality.slot_key_positions,
                      free_positions=orthogonality.slot_free_positions)


def reader_targets(reading: slot_reading.SlotReading) -> tuple[tuple[object, slot_reading.SlotReader], ...]:
    '''Each distinct operation reading the slot once, in the order of the readers. Two
    readers that are one term occur as occurrences of that term.'''
    seen: dict[object, slot_reading.SlotReader] = {}
    for reader in reading.readers:
        seen.setdefault(reader.leaf.wraps, reader)
    return tuple(seen.items())


@dataclass(frozen=True, eq=False)
class FactorsAtInput:
    '''The Kronecker factor of every occurrence of every reader at one input, and
    the shape of each result, in the order the evaluation met them.'''
    factors: tuple[slot_derivative_structure.KroneckerFactor, ...]
    result_shapes: tuple[torch.Size, ...]
    occurrence_counts: tuple[int, ...]

    def key_rows(self) -> torch.Tensor:
        return torch.cat([factor.key_rows for factor in self.factors])


def factors_at(model: expression_evaluation.EvaluatedModel,
               reading: slot_reading.SlotReading, model_inputs: inverse_problem.ModelInputs,
               weights: inverse_problem.SlotWeights) -> FactorsAtInput:
    targets = reader_targets(reading)
    watched = {target: expression_evaluation.OperationWatch() for target, _ in targets}
    with torch.no_grad():
        model.run(model_inputs, weights, watched)
    factors, shapes, counts = [], [], []
    for target, reader in targets:
        watch = watched[target]
        counts.append(len(watch.results))
        for reads, result in zip(watch.reads, watch.results):
            factors.append(slot_derivative_structure.kronecker_factor_of(
                target, reader.slot_position, reader.orthogonality, reads, result))
            shapes.append(result.shape)
    return FactorsAtInput(factors=tuple(factors), result_shapes=tuple(shapes),
                          occurrence_counts=tuple(counts))


def stacked_key_rows(model: expression_evaluation.EvaluatedModel,
                     reading: slot_reading.SlotReading,
                     inputs: Sequence[inverse_problem.ModelInputs],
                     weights: inverse_problem.SlotWeights, key_size: int) -> torch.Tensor:
    rows = [factors_at(model, reading, model_inputs, weights).key_rows()
            for model_inputs in inputs]
    return (torch.cat(rows) if rows
            else torch.zeros(0, key_size, dtype=next(iter(weights.values())).dtype))


@dataclass(frozen=True, eq=False)
class GeneralSlotProblem:
    '''The data of the projected Gauss–Newton step at a slot isolated by
    `slot_reading`, for any operator with a derivative structure rule.'''
    slot_name: str
    reading: slot_reading.SlotReading
    layout: SlotLayout
    requirement: WatchedRequirement
    edit_factors: tuple[FactorsAtInput, ...]
    projected_edit_keys: torch.Tensor
    protected_key_rank: int

    def rows_per_input(self) -> tuple[int, ...]:
        return tuple(factors.key_rows().shape[0] for factors in self.edit_factors)

    def row_slices(self) -> tuple[slice, ...]:
        starts = [0]
        for count in self.rows_per_input():
            starts.append(starts[-1] + count)
        return tuple(slice(start, end) for start, end in zip(starts, starts[1:]))

    def key_gram(self) -> torch.Tensor:
        return self.projected_edit_keys @ self.projected_edit_keys.T

    def free_size(self) -> int:
        return int(torch.tensor(self.layout.slot_shape).prod()) // self.layout.key_size()

    def free_dimension(self) -> int:
        return (self.layout.key_size() - self.protected_key_rank) * self.free_size()

    def slot_change(self, coefficients: torch.Tensor) -> torch.Tensor:
        return self.layout.as_slot(self.projected_edit_keys.T @ coefficients)


def general_slot_problem(model: expression_evaluation.EvaluatedModel,
                         reading: slot_reading.SlotReading, requirement: WatchedRequirement,
                         protected_keys: torch.Tensor,
                         weights: inverse_problem.SlotWeights) -> GeneralSlotProblem:
    layout = slot_layout(reading, tuple(weights[reading.slot_name].shape))
    edit_factors = tuple(factors_at(model, reading, model_inputs, weights)
                         for model_inputs in requirement.inputs)
    edit_keys = torch.cat([factors.key_rows() for factors in edit_factors])
    basis = orthonormal_protected_basis(protected_keys, layout.key_size())
    return GeneralSlotProblem(
        slot_name=reading.slot_name, reading=reading, layout=layout,
        requirement=requirement, edit_factors=edit_factors,
        projected_edit_keys=edit_keys - edit_keys @ basis @ basis.T,
        protected_key_rank=basis.shape[1])


def changed_weights(problem: GeneralSlotProblem, weights: inverse_problem.SlotWeights,
                    coefficients: torch.Tensor) -> inverse_problem.SlotWeights:
    return weights | {problem.slot_name: weights[problem.slot_name]
                      + problem.slot_change(coefficients)}


def general_watched_residual(model: expression_evaluation.EvaluatedModel,
                             problem: GeneralSlotProblem,
                             weights: inverse_problem.SlotWeights,
                             coefficients: torch.Tensor) -> torch.Tensor:
    changed = changed_weights(problem, weights, coefficients)
    with torch.no_grad():
        return torch.cat([
            target.reshape(-1) - model.run(model_inputs, changed).reshape(-1)[entries]
            for model_inputs, entries, target in zip(
                problem.requirement.inputs, problem.requirement.watched_entries,
                problem.requirement.targets)])


def result_jacobian_at_input(model: expression_evaluation.EvaluatedModel,
                             problem: GeneralSlotProblem,
                             weights: inverse_problem.SlotWeights,
                             input_index: int) -> torch.Tensor:
    '''`[watched entries, rows, passed entries]`: the derivative of the watched
    outputs at one input in the result of every occurrence of every reader, arranged
    by the Kronecker factor, from one batched reverse pass through offsets on the
    results.'''
    factors = problem.edit_factors[input_index]
    offsets = [offset.requires_grad_(True)
               for offset in offsets_for(problem, input_index, None)]
    selected = selected_outputs(model, problem, weights, input_index, offsets)
    cotangents = torch.eye(selected.numel(), dtype=selected.dtype)
    try:
        gradients = torch.autograd.grad(selected, offsets, cotangents,
                                        is_grads_batched=True, allow_unused=True)
    except RuntimeError:
        gradients = tuple(torch.stack(columns) for columns in zip(*(
            torch.autograd.grad(selected, offsets, cotangent, retain_graph=True,
                                allow_unused=True) for cotangent in cotangents)))
    blocks = [torch.stack([factor.result_as_rows(
        gradient[index] if gradient is not None else torch.zeros_like(offset))
        for index in range(selected.numel())])
        for factor, gradient, offset in zip(factors.factors, gradients, offsets)]
    return torch.cat(blocks, dim=1)


def general_watched_jacobian(model: expression_evaluation.EvaluatedModel,
                             problem: GeneralSlotProblem,
                             weights: inverse_problem.SlotWeights,
                             coefficients: torch.Tensor) -> torch.Tensor:
    changed = changed_weights(problem, weights, coefficients)
    entry_count = sum(len(entries) for entries in problem.requirement.watched_entries)
    jacobian = torch.zeros(entry_count, problem.projected_edit_keys.shape[0],
                           problem.free_size(), dtype=coefficients.dtype)
    row = 0
    for index, rows in enumerate(problem.row_slices()):
        block = result_jacobian_at_input(model, problem, changed, index)
        jacobian[row:row + block.shape[0], rows] = block
        row += block.shape[0]
    return jacobian


@dataclass(frozen=True)
class DualStepSettings:
    iteration_limit: int = solver_execution.ITERATION_LIMIT
    residual_tolerance: float = solver_execution.RESIDUAL_TOLERANCE
    damping: float = solver_execution.GAUSS_NEWTON_DAMPING
    halving_limit: int = solver_execution.HALVING_LIMIT


def general_gauss_newton_edit(model: expression_evaluation.EvaluatedModel,
                              problem: GeneralSlotProblem,
                              weights: inverse_problem.SlotWeights,
                              settings: DualStepSettings,
                              solver: solver_selection.SlotSolver = (
                                  solver_selection.SlotSolver.DUAL_DIRECT)) -> SlotEditOutcome:
    '''Gauss–Newton in the dual form, each step `ΔW = Ũᵀ G` with
    `G = Jᵀ (J (Ũ Ũᵀ ⊗ I) Jᵀ + μ I)⁻¹ r`, halved until the watched residual falls.
    `solver` chooses between factorising the dual normal matrix and conjugate
    gradients on it.'''
    key_gram = problem.key_gram()
    coefficients = torch.zeros(problem.projected_edit_keys.shape[0], problem.free_size(),
                               dtype=problem.projected_edit_keys.dtype)
    norms = [float(general_watched_residual(model, problem, weights, coefficients).norm())]
    iterations = 0
    while iterations < settings.iteration_limit and norms[-1] > settings.residual_tolerance:
        residual = general_watched_residual(model, problem, weights, coefficients)
        if solver is solver_selection.SlotSolver.DUAL_CONJUGATE_GRADIENT:
            step = conjugate_gradient_coefficients(
                model, problem, changed_weights(problem, weights, coefficients), residual,
                settings.damping,
                solver_selection.CONJUGATE_GRADIENT_ITERATIONS_PER_WATCHED * residual.numel())
        else:
            step = gauss_newton_coefficients(
                general_watched_jacobian(model, problem, weights, coefficients), key_gram,
                residual, settings.damping)
        improved = None
        for halving in range(settings.halving_limit):
            trial = coefficients + step / 2 ** halving
            trial_norm = float(general_watched_residual(model, problem, weights, trial).norm())
            if trial_norm < norms[-1]:
                improved = trial, trial_norm
                break
        if improved is None:
            break
        coefficients, improved_norm = improved
        norms.append(improved_norm)
        iterations += 1
    return SlotEditOutcome(weight_change=problem.slot_change(coefficients),
                           iterations=iterations, residual_norms=tuple(norms))


def general_linearised_candidate(model: expression_evaluation.EvaluatedModel,
                                 problem: GeneralSlotProblem,
                                 weights: inverse_problem.SlotWeights) -> LinearisedCandidate:
    coefficients = torch.zeros(problem.projected_edit_keys.shape[0], problem.free_size(),
                               dtype=problem.projected_edit_keys.dtype)
    residual = general_watched_residual(model, problem, weights, coefficients)
    normal = dual_normal_matrix(
        general_watched_jacobian(model, problem, weights, coefficients), problem.key_gram())
    dual = torch.linalg.pinv(normal, rtol=solver_execution.PSEUDO_INVERSE_RELATIVE_TOLERANCE,
                             hermitian=True) @ residual
    residual_norm = float(residual.norm())
    return LinearisedCandidate(
        slot_name=problem.slot_name, null_dimension=problem.free_dimension(),
        relative_linearised_residual=(float((residual - normal @ dual).norm()) / residual_norm
                                      if residual_norm > 0 else 0.0),
        predicted_change_norm=max(float(dual @ normal @ dual), 0.0) ** 0.5)


def offsets_for(problem: GeneralSlotProblem, input_index: int,
                rows: torch.Tensor | None) -> list[torch.Tensor]:
    '''An offset on every occurrence of every reader at one input, zero when `rows`
    is `None` and otherwise `rows` cut into the occurrences and arranged as results.'''
    factors = problem.edit_factors[input_index]
    offsets, start = [], 0
    for factor, shape in zip(factors.factors, factors.result_shapes):
        count = factor.key_rows.shape[0]
        offsets.append(torch.zeros(shape, dtype=problem.projected_edit_keys.dtype)
                       if rows is None
                       else factor.rows_as_result(rows[start:start + count], shape))
        start += count
    return offsets


def watches_for(problem: GeneralSlotProblem, input_index: int,
                offsets: Sequence[torch.Tensor]) -> dict[object, expression_evaluation.OperationWatch]:
    watched, start = {}, 0
    for (target, _), count in zip(reader_targets(problem.reading),
                                  problem.edit_factors[input_index].occurrence_counts):
        watched[target] = expression_evaluation.OperationWatch(
            offsets=tuple(offsets[start:start + count]))
        start += count
    return watched


def selected_outputs(model: expression_evaluation.EvaluatedModel,
                     problem: GeneralSlotProblem, weights: inverse_problem.SlotWeights,
                     input_index: int, offsets: Sequence[torch.Tensor]) -> torch.Tensor:
    return model.run(problem.requirement.inputs[input_index], weights,
                     watches_for(problem, input_index, offsets)).reshape(
        -1)[problem.requirement.watched_entries[input_index]]


def transposed_jacobian_product(model: expression_evaluation.EvaluatedModel,
                                problem: GeneralSlotProblem,
                                weights: inverse_problem.SlotWeights,
                                dual: torch.Tensor) -> torch.Tensor:
    '''`Jᵀ y` as `[rows, passed entries]`, one reverse pass per input.'''
    blocks, start = [], 0
    for index in range(len(problem.requirement.inputs)):
        offsets = [offset.requires_grad_(True) for offset in offsets_for(problem, index, None)]
        selected = selected_outputs(model, problem, weights, index, offsets)
        part = dual[start:start + selected.numel()]
        start += selected.numel()
        gradients = torch.autograd.grad(selected, offsets, part, allow_unused=True)
        blocks.extend(factor.result_as_rows(
            gradient if gradient is not None else torch.zeros_like(offset))
            for factor, gradient, offset in zip(
                problem.edit_factors[index].factors, gradients, offsets))
    return torch.cat(blocks)


def jacobian_product(model: expression_evaluation.EvaluatedModel,
                     problem: GeneralSlotProblem, weights: inverse_problem.SlotWeights,
                     rows: torch.Tensor) -> torch.Tensor:
    '''`J t` for a change `t` of every reader's result, given as `[rows, passed
    entries]`, by one forward-mode derivative per input.'''
    parts = []
    for index, row_slice in enumerate(problem.row_slices()):
        zeros = offsets_for(problem, index, None)
        tangents = offsets_for(problem, index, rows[row_slice])

        def outputs_of(*varied: torch.Tensor) -> torch.Tensor:
            return selected_outputs(model, problem, weights, index, varied)
        _, change = torch.autograd.functional.jvp(outputs_of, tuple(zeros), tuple(tangents))
        parts.append(change)
    return torch.cat(parts)


def conjugate_gradient_coefficients(model: expression_evaluation.EvaluatedModel,
                                    problem: GeneralSlotProblem,
                                    weights: inverse_problem.SlotWeights,
                                    residual: torch.Tensor, damping: float,
                                    iteration_limit: int,
                                    relative_tolerance: float = 1e-12) -> torch.Tensor:
    '''`G = Jᵀ y` with `y` solving `(J (Ũ Ũᵀ ⊗ I) Jᵀ + μ I) y = r` by conjugate
    gradients, each product applied through one reverse and one forward pass.'''
    key_gram = problem.key_gram()

    def normal_product(dual: torch.Tensor) -> torch.Tensor:
        return (jacobian_product(model, problem, weights, key_gram @ transposed_jacobian_product(
            model, problem, weights, dual)) + damping * dual)
    dual = torch.zeros_like(residual)
    remainder = residual.clone()
    direction = remainder.clone()
    squared = float(remainder @ remainder)
    for _ in range(iteration_limit):
        if squared <= (relative_tolerance * float(residual.norm())) ** 2:
            break
        product = normal_product(direction)
        step = squared / float(direction @ product)
        dual = dual + step * direction
        remainder = remainder - step * product
        new_squared = float(remainder @ remainder)
        direction = remainder + (new_squared / squared) * direction
        squared = new_squared
    return transposed_jacobian_product(model, problem, weights, dual)
