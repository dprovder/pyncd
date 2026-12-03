# Claude Opus 5.5, effort 10.
'''The minimum-norm edit of weight slots that reaches targets at edited inputs and
keeps the outputs at protected inputs, solved three ways.

The problem is to minimise the squared norm of the change of the slots subject to
two sets of equations. The model at the edited inputs equals the targets, and the
model at the protected inputs equals its value before the edit. When the outputs
are affine in the edited slot, the equations are linear in the change, and the
problem is a linear least-norm problem `J Δ = r`. Here `J` is the Jacobian of the
stacked outputs with respect to the slot, and `r` stacks the misses at the edited
inputs and zeros at the protected inputs.

The structured solver reads `J` in the factored form of
`weight_space.algebra.structured_jacobian`. When the slot output is a model
output, `J` is the activation tensored with the identity, and the minimum-norm
change is `A⁺ R` for the stacked activation `A` and the misses `R` arranged in its
rows. Otherwise the change is `V C`, with `V` an orthonormal basis of the row
space of `A` and `C` the minimum-norm solution of `M C = r`, where `M` is the
downstream map applied to the slot output changes of the columns of `V`. The
matrix-free solver runs LSQR from zero, which reaches the minimum-norm solution
of a consistent system, using forward-mode and reverse-mode derivatives of the
compiled model alone. The explicit solver forms `J` with
`torch.autograd.functional.jacobian` and calls a least-squares routine.

A slot through which the outputs are not affine is edited by Gauss-Newton
iterations. Each iteration solves the least-norm problem of the model linearised
at the current weights with one of the three solvers.

The note is `obsidian/06-practice/research/weight-space-programming.md`, and the
log is `obsidian/00-meta/logs/2026-12-02 Constrained Edits without the Jacobian.md`.
'''
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import Enum

import torch

import data_structure.Category as cat
import weight_space.algebra.structured_jacobian as structured_jacobian

LEAST_SQUARES_RELATIVE_CONDITION = 1e-12
MATRIX_FREE_RELATIVE_TOLERANCE = 1e-10
MATRIX_FREE_ITERATION_LIMIT = 20000
DOWNSTREAM_COLUMN_CHUNK = 512

type ModelInputs = tuple[torch.Tensor, ...]
type Weights = dict[str, torch.Tensor]
type CompiledModel = Callable[..., torch.Tensor]


class EditSolver(Enum):
    STRUCTURED = 'structured'
    MATRIX_FREE = 'matrix-free'
    EXPLICIT = 'explicit'


class SlotLayoutError(ValueError):
    pass


class MatrixFreeConvergenceError(ArithmeticError):
    pass


@dataclass(frozen=True)
class ConstrainedEditProblem:
    '''`weights` is keyed by slot name in slot order. `required_outputs` holds,
    for each constrained input, the output the edited model has to give: the
    target at an edited input, and the unedited output at a protected input.
    The edited inputs come first in `constrained_inputs`.'''
    weights: Weights
    constrained_inputs: tuple[ModelInputs, ...]
    required_outputs: tuple[torch.Tensor, ...]
    edited_count: int


@dataclass(frozen=True)
class LinearisedSolve:
    '''The change of each solved slot, and the iterations of the matrix-free
    solver, which is zero for the other two solvers.'''
    changes: Weights
    iterations: int


@dataclass(frozen=True)
class ConstraintResiduals:
    '''The largest miss of a target at an edited input, and the largest change of
    an output at a protected input.'''
    edit_residual: float
    protected_drift: float


@dataclass(frozen=True)
class GaussNewtonIteration:
    residuals: ConstraintResiduals
    inner_iterations: int
    slot_output_sign_changes: int


@dataclass(frozen=True)
class GaussNewtonEdit:
    change: torch.Tensor
    iterations: tuple[GaussNewtonIteration, ...]


def constrained_edit_problem(
        model_of: CompiledModel, weights: Weights,
        edited_inputs: Sequence[ModelInputs], targets: Sequence[torch.Tensor],
        protected_inputs: Sequence[ModelInputs]) -> ConstrainedEditProblem:
    unedited = tuple(model_of(*inputs, *weights.values()) for inputs in protected_inputs)
    return ConstrainedEditProblem(
        weights=weights,
        constrained_inputs=(*edited_inputs, *protected_inputs),
        required_outputs=(*targets, *unedited),
        edited_count=len(edited_inputs))


def with_changes(weights: Weights, changes: Weights) -> Weights:
    return {name: value + changes[name] if name in changes else value
            for name, value in weights.items()}


def constraint_misses(model_of: CompiledModel, problem: ConstrainedEditProblem,
                      weights: Weights) -> tuple[torch.Tensor, ...]:
    return tuple(required - model_of(*inputs, *weights.values())
                 for inputs, required in zip(problem.constrained_inputs,
                                             problem.required_outputs))


def constraint_residuals(model_of: CompiledModel, problem: ConstrainedEditProblem,
                         weights: Weights) -> ConstraintResiduals:
    misses = constraint_misses(model_of, problem, weights)

    def largest(parts: Sequence[torch.Tensor]) -> float:
        return max((float(part.abs().max()) for part in parts), default=0.0)
    return ConstraintResiduals(edit_residual=largest(misses[:problem.edited_count]),
                               protected_drift=largest(misses[problem.edited_count:]))


def minimum_norm_solution(matrix: torch.Tensor, right_side: torch.Tensor) -> torch.Tensor:
    return torch.linalg.lstsq(matrix, right_side, rcond=LEAST_SQUARES_RELATIVE_CONDITION,
                              driver='gelsy').solution


def slot_output_target_positions(site: structured_jacobian.SlotSite) -> tuple[int, ...]:
    output_weave = site.consumer.wraps.output_weaves[0]
    return tuple(i for i, entry in enumerate(output_weave._shape)
                 if entry is not cat.WeaveMode.TILED)


def slot_output_rows(slot_output: torch.Tensor,
                     site: structured_jacobian.SlotSite) -> torch.Tensor:
    '''The slot output with its broadcast positions in the rows, in the order
    `structured_jacobian.activation_rows` gives the activation.'''
    target_positions = slot_output_target_positions(site)
    broadcast_positions = tuple(i for i in range(slot_output.dim())
                                if i not in target_positions)
    arranged = slot_output.permute(*broadcast_positions, *target_positions)
    return arranged.reshape(-1, int(torch.tensor(
        [slot_output.shape[i] for i in target_positions]).prod()))


def slot_output_from_rows(rows: torch.Tensor, slot_output_shape: torch.Size,
                          site: structured_jacobian.SlotSite) -> torch.Tensor:
    '''The inverse of `slot_output_rows`, for rows that may carry leading batch
    positions.'''
    target_positions = slot_output_target_positions(site)
    broadcast_positions = tuple(i for i in range(len(slot_output_shape))
                                if i not in target_positions)
    order = (*broadcast_positions, *target_positions)
    batch_shape = rows.shape[:-2]
    arranged = rows.reshape(*batch_shape, *(slot_output_shape[i] for i in order))
    inverse = sorted(range(len(order)), key=lambda position: order[position])
    return arranged.permute(*range(len(batch_shape)),
                            *(len(batch_shape) + position for position in inverse))


def checked_activation_rows(factors: structured_jacobian.CompiledSlotFactors,
                            weight: torch.Tensor, activation: torch.Tensor) -> torch.Tensor:
    '''The activation rows, after testing that the slot output arranged by
    `slot_output_rows` equals the activation rows times the weight matrix.'''
    rows = structured_jacobian.activation_rows(activation, factors.site)
    expected = rows @ weight.reshape(rows.shape[1], -1)
    arranged = slot_output_rows(factors.consumer_of(weight, activation), factors.site)
    mismatch = float((arranged - expected).abs().max()) if (
        arranged.shape == expected.shape) else float('inf')
    if mismatch > 1e-8 * (1.0 + float(expected.abs().max())):
        raise SlotLayoutError(
            f'slot {factors.site.slot_name!r}: arranged slot output differs from the '
            f'activation rows times the weight by {mismatch:.2e}, with shapes '
            f'{tuple(arranged.shape)} and {tuple(expected.shape)}')
    return rows


def downstream_on_row_space_columns(
        factors: structured_jacobian.CompiledSlotFactors, weights: Weights,
        inputs: ModelInputs, activation_rows: torch.Tensor,
        row_space: torch.Tensor) -> torch.Tensor:
    '''The rows of `M` for one input. A column is the change of the model output
    when the slot output changes by the activation rows times one column of the
    row space, placed at one output entry of the weight.'''
    ordered_weights = tuple(weights.values())
    weight = weights[factors.site.slot_name]
    activation = factors.activation_of(*inputs, *ordered_weights)
    slot_output = factors.consumer_of(weight, activation)
    _, downstream_derivative = torch.func.linearize(
        lambda changed: factors.downstream_of(*inputs, changed, *ordered_weights),
        slot_output)
    output_size = weight.numel() // row_space.shape[0]
    projected = activation_rows @ row_space
    rank = row_space.shape[1]
    unit_rows = torch.einsum('br,op->robp', projected,
                             torch.eye(output_size, dtype=projected.dtype))
    unit_changes = slot_output_from_rows(
        unit_rows.reshape(rank * output_size, *unit_rows.shape[2:]),
        slot_output.shape, factors.site)
    output_changes = [
        torch.func.vmap(downstream_derivative)(chunk).reshape(chunk.shape[0], -1)
        for chunk in unit_changes.split(DOWNSTREAM_COLUMN_CHUNK)]
    return torch.cat(output_changes, dim=0).T


def structured_change(factors: structured_jacobian.CompiledSlotFactors,
                      weights: Weights, inputs: Sequence[ModelInputs],
                      misses: Sequence[torch.Tensor]) -> torch.Tensor:
    site = factors.site
    weight = weights[site.slot_name]
    ordered_weights = tuple(weights.values())
    rows_per_input = [checked_activation_rows(
        factors, weight, factors.activation_of(*model_inputs, *ordered_weights))
        for model_inputs in inputs]
    stacked_activation = torch.cat(rows_per_input, dim=0)
    if site.downstream_is_identity:
        stacked_misses = torch.cat([slot_output_rows(miss, site) for miss in misses])
        return minimum_norm_solution(stacked_activation, stacked_misses).reshape(
            weight.shape)
    row_space = structured_jacobian.orthonormal_row_space(stacked_activation)
    downstream = torch.cat([
        downstream_on_row_space_columns(factors, weights, model_inputs, rows, row_space)
        for model_inputs, rows in zip(inputs, rows_per_input)], dim=0)
    coefficients = minimum_norm_solution(
        downstream, torch.cat([miss.reshape(-1) for miss in misses]).unsqueeze(1))
    return (row_space @ coefficients.reshape(row_space.shape[1], -1)).reshape(weight.shape)


def slot_function(model_of: CompiledModel, weights: Weights,
                  slot_names: Sequence[str],
                  inputs: ModelInputs) -> Callable[..., torch.Tensor]:
    def output_of(*slot_values: torch.Tensor) -> torch.Tensor:
        replaced = dict(zip(slot_names, slot_values))
        return model_of(*inputs, *(replaced.get(name, value)
                                   for name, value in weights.items()))
    return output_of


@dataclass(frozen=True)
class LinearisedModel:
    '''`apply` is `J`, from the flattened slot changes in slot order to the
    stacked flattened output changes, and `apply_transpose` is `Jᵀ`.'''
    apply: Callable[[torch.Tensor], torch.Tensor]
    apply_transpose: Callable[[torch.Tensor], torch.Tensor]
    slot_shapes: tuple[torch.Size, ...]


def split_flat_changes(flat_changes: torch.Tensor,
                       slot_shapes: Sequence[torch.Size]) -> tuple[torch.Tensor, ...]:
    pieces = flat_changes.split([shape.numel() for shape in slot_shapes])
    return tuple(piece.reshape(shape) for piece, shape in zip(pieces, slot_shapes))


def linearised_model(model_of: CompiledModel, weights: Weights,
                     slot_names: Sequence[str],
                     inputs: Sequence[ModelInputs]) -> LinearisedModel:
    slot_values = tuple(weights[name] for name in slot_names)
    slot_shapes = tuple(value.shape for value in slot_values)
    forward_derivatives = []
    reverse_derivatives = []
    output_shapes = []
    for model_inputs in inputs:
        output_of = slot_function(model_of, weights, slot_names, model_inputs)
        output, forward_derivative = torch.func.linearize(output_of, *slot_values)
        _, reverse_derivative = torch.func.vjp(output_of, *slot_values)
        forward_derivatives.append(forward_derivative)
        reverse_derivatives.append(reverse_derivative)
        output_shapes.append(output.shape)

    def apply(flat_changes: torch.Tensor) -> torch.Tensor:
        changes = split_flat_changes(flat_changes, slot_shapes)
        return torch.cat([derivative(*changes).reshape(-1)
                          for derivative in forward_derivatives])

    def apply_transpose(output_changes: torch.Tensor) -> torch.Tensor:
        pieces = output_changes.split([shape.numel() for shape in output_shapes])
        pulled = [derivative(piece.reshape(shape)) for derivative, piece, shape
                  in zip(reverse_derivatives, pieces, output_shapes)]
        return torch.cat([torch.stack(per_slot).sum(dim=0).reshape(-1)
                          for per_slot in zip(*pulled)])
    return LinearisedModel(apply=apply, apply_transpose=apply_transpose,
                           slot_shapes=slot_shapes)


def lsqr_minimum_norm(linear: LinearisedModel, right_side: torch.Tensor,
                      relative_tolerance: float,
                      iteration_limit: int) -> tuple[torch.Tensor, int]:
    '''LSQR of Paige and Saunders started at zero, which converges to the
    minimum-norm solution of `J Δ = b` when the system is consistent. It stops
    when its estimate of the residual norm falls below `relative_tolerance`
    times the norm of `b`.'''
    right_norm = float(right_side.norm())
    beta = right_norm
    left_vector = right_side / beta
    pulled = linear.apply_transpose(left_vector)
    alpha = float(pulled.norm())
    right_vector = pulled / alpha
    search = right_vector.clone()
    solution = torch.zeros_like(right_vector)
    residual_estimate = beta
    rotated_diagonal = alpha
    for iteration in range(1, iteration_limit + 1):
        pushed = linear.apply(right_vector) - alpha * left_vector
        beta = float(pushed.norm())
        left_vector = pushed / beta
        pulled = linear.apply_transpose(left_vector) - beta * right_vector
        alpha = float(pulled.norm())
        right_vector = pulled / alpha
        diagonal = (rotated_diagonal ** 2 + beta ** 2) ** 0.5
        cosine, sine = rotated_diagonal / diagonal, beta / diagonal
        off_diagonal = sine * alpha
        rotated_diagonal = -cosine * alpha
        step = cosine * residual_estimate
        residual_estimate = sine * residual_estimate
        solution = solution + (step / diagonal) * search
        search = right_vector - (off_diagonal / diagonal) * search
        if abs(residual_estimate) <= relative_tolerance * right_norm:
            return solution, iteration
    raise MatrixFreeConvergenceError(
        f'estimated relative residual {abs(residual_estimate) / right_norm:.2e} '
        f'after {iteration_limit} iterations, above {relative_tolerance:.1e}')


def matrix_free_changes(model_of: CompiledModel, weights: Weights,
                        slot_names: Sequence[str], inputs: Sequence[ModelInputs],
                        misses: Sequence[torch.Tensor],
                        relative_tolerance: float = MATRIX_FREE_RELATIVE_TOLERANCE,
                        iteration_limit: int = MATRIX_FREE_ITERATION_LIMIT
                        ) -> LinearisedSolve:
    linear = linearised_model(model_of, weights, slot_names, inputs)
    solution, iterations = lsqr_minimum_norm(
        linear, torch.cat([miss.reshape(-1) for miss in misses]),
        relative_tolerance, iteration_limit)
    return LinearisedSolve(changes=dict(zip(slot_names, split_flat_changes(
        solution, linear.slot_shapes))),
                           iterations=iterations)


def explicit_jacobian_bytes(output_count: int, parameter_count: int) -> int:
    return 8 * output_count * parameter_count


def explicit_changes(model_of: CompiledModel, weights: Weights,
                     slot_names: Sequence[str], inputs: Sequence[ModelInputs],
                     misses: Sequence[torch.Tensor]) -> LinearisedSolve:
    slot_values = tuple(weights[name] for name in slot_names)
    output_functions = [slot_function(model_of, weights, slot_names, model_inputs)
                        for model_inputs in inputs]

    def stacked_outputs(*values: torch.Tensor) -> torch.Tensor:
        return torch.cat([output_of(*values).reshape(-1)
                          for output_of in output_functions])
    blocks = torch.autograd.functional.jacobian(stacked_outputs, slot_values,
                                                vectorize=True)
    jacobian = torch.cat([block.reshape(block.shape[0], -1) for block in blocks], dim=1)
    solution = minimum_norm_solution(
        jacobian, torch.cat([miss.reshape(-1) for miss in misses]).unsqueeze(1)).squeeze(1)
    pieces = solution.split([value.numel() for value in slot_values])
    return LinearisedSolve(
        changes={name: piece.reshape(value.shape)
                 for name, piece, value in zip(slot_names, pieces, slot_values)},
        iterations=0)


def linearised_change(solver: EditSolver,
                      factors: structured_jacobian.CompiledSlotFactors,
                      weights: Weights, inputs: Sequence[ModelInputs],
                      misses: Sequence[torch.Tensor],
                      matrix_free_iteration_limit: int = MATRIX_FREE_ITERATION_LIMIT
                      ) -> LinearisedSolve:
    '''The minimum-norm change of the slot of `factors` that removes the misses
    of the model linearised at `weights`.'''
    slot_names = (factors.site.slot_name,)
    match solver:
        case EditSolver.STRUCTURED:
            return LinearisedSolve(
                changes={factors.site.slot_name: structured_change(
                    factors, weights, inputs, misses)},
                iterations=0)
        case EditSolver.MATRIX_FREE:
            return matrix_free_changes(
                factors.model_of, weights, slot_names, inputs, misses,
                iteration_limit=matrix_free_iteration_limit)
        case EditSolver.EXPLICIT:
            return explicit_changes(factors.model_of, weights, slot_names, inputs, misses)


def affine_edit(solver: EditSolver, factors: structured_jacobian.CompiledSlotFactors,
                problem: ConstrainedEditProblem,
                matrix_free_iteration_limit: int = MATRIX_FREE_ITERATION_LIMIT
                ) -> LinearisedSolve:
    return linearised_change(
        solver, factors, problem.weights, problem.constrained_inputs,
        constraint_misses(factors.model_of, problem, problem.weights),
        matrix_free_iteration_limit)


def slot_output_signs(factors: structured_jacobian.CompiledSlotFactors,
                      weights: Weights, inputs: Sequence[ModelInputs]) -> torch.Tensor:
    ordered_weights = tuple(weights.values())
    weight = weights[factors.site.slot_name]
    return torch.cat([torch.sign(factors.consumer_of(
        weight, factors.activation_of(*model_inputs, *ordered_weights))).reshape(-1)
        for model_inputs in inputs])


def gauss_newton_edit(solver: EditSolver,
                      factors: structured_jacobian.CompiledSlotFactors,
                      problem: ConstrainedEditProblem, edit_tolerance: float,
                      iteration_limit: int,
                      matrix_free_iteration_limit: int = MATRIX_FREE_ITERATION_LIMIT
                      ) -> GaussNewtonEdit:
    '''Gauss-Newton steps `Δ ← Δ + J⁺ r`, each from the model linearised at the
    current weights, until every constraint misses by less than
    `edit_tolerance` or the limit is reached. The sign changes of the slot output
    count the hidden units after a ReLU that switch between iterations.'''
    slot_name = factors.site.slot_name
    change = torch.zeros_like(problem.weights[slot_name])
    signs = slot_output_signs(factors, problem.weights, problem.constrained_inputs)
    history: list[GaussNewtonIteration] = []
    for _ in range(iteration_limit):
        current = with_changes(problem.weights, {slot_name: change})
        step = linearised_change(solver, factors, current, problem.constrained_inputs,
                                 constraint_misses(factors.model_of, problem, current),
                                 matrix_free_iteration_limit)
        change = change + step.changes[slot_name]
        updated = with_changes(problem.weights, {slot_name: change})
        updated_signs = slot_output_signs(factors, updated, problem.constrained_inputs)
        residuals = constraint_residuals(factors.model_of, problem, updated)
        history.append(GaussNewtonIteration(
            residuals=residuals, inner_iterations=step.iterations,
            slot_output_sign_changes=int((updated_signs != signs).sum())))
        signs = updated_signs
        if max(residuals.edit_residual, residuals.protected_drift) < edit_tolerance:
            break
    return GaussNewtonEdit(change=change, iterations=tuple(history))
