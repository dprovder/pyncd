# Claude Opus 5.5, effort 10.
'''Choosing, from the slot classification, which slots an edit changes and how.

An edit names edit inputs with the outputs wanted there, and protected inputs
whose outputs must stay as they are. The closed-form null-space edit of
`weight_space.algebra.null_space_edit` is exact on an affine slot whose `Linear`
writes the model output, but only when the keys at the edit inputs keep
independent components after the span of the protected keys is removed.
`affine_feasibility` tests that condition from the keys and reports the ranks
when it fails.

`plan_edit` reads the classification of `affine_slots.classify_slots_at_output`
and the site of each slot from `structured_jacobian.find_slot_site`. When the
closed form is feasible at the affine slot writing the output, the plan is that
one step. Otherwise the plan first changes an upstream slot with an iterative
solver whose steps are projected into the null space of the protected outputs,
and then applies a closed-form correction at the affine slot. The upstream slot
is the one whose projected linearisation leaves the smallest edit residual.
`weight_space.algebra.solver_execution` carries a plan out.

The note is `obsidian/06-practice/research/weight-space-programming.md`, and the
experiment is `obsidian/00-meta/logs/2026-12-02 Composing Edit Solvers.md`.
'''
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import Enum

import torch

import data_structure.Category as cat
import para.processing.show_grabbed_parameters as show_grabbed_parameters
import weight_space.algebra.affine_slots as affine_slots
import weight_space.algebra.structured_jacobian as structured_jacobian

FEASIBILITY_RELATIVE_TOLERANCE = 1e-6
GAUSS_NEWTON_ENTRY_LIMIT = 1_000_000

type ModelInputs = tuple[torch.Tensor, ...]
type SlotWeights = dict[str, torch.Tensor]


class EditSolver(Enum):
    CLOSED_FORM_NULL_SPACE = 'closed-form null-space edit'
    PROJECTED_GAUSS_NEWTON = 'projected Gauss-Newton'
    PROJECTED_GRADIENT = 'projected gradient descent'


class Feasibility(Enum):
    FEASIBLE = 'feasible'
    INFEASIBLE = 'infeasible'


class NullSpaceKind(Enum):
    '''`FREE_INPUT_DIRECTIONS` holds the edits orthogonal to every protected
    activation of the slot, which keep the protected outputs to every order.
    `FIRST_ORDER` is the whole null space of the protected Jacobian, which is
    computed again at every iteration.'''
    FREE_INPUT_DIRECTIONS = 'free input directions'
    FIRST_ORDER = 'first-order null space'


class SlotRowLayoutError(ValueError):
    pass


class NoAffineOutputSlot(ValueError):
    pass


class NoUpstreamSlot(ValueError):
    '''The closed form at the output slot is infeasible and the model has no
    other slot for an iterative step to change.'''


@dataclass
class EvaluationCounter:
    '''Forward or backward passes of one example through the model.'''
    example_passes: int = 0


@dataclass(frozen=True)
class EditRequest:
    edit_inputs: tuple[ModelInputs, ...]
    edit_targets: tuple[torch.Tensor, ...]
    protected_inputs: tuple[ModelInputs, ...]


@dataclass(frozen=True)
class ParametrisedModel:
    '''A grabbed model with its slots classified at the output and the factors
    of every slot compiled. `factors` is keyed by slot name in slot order.'''
    flat: structured_jacobian.FlatParametrisedModel
    classifications: dict[str, affine_slots.SlotClassification]
    factors: dict[str, structured_jacobian.CompiledSlotFactors]
    counter: EvaluationCounter = field(default_factory=EvaluationCounter)

    def slot_names(self) -> tuple[str, ...]:
        return self.flat.slot_names()

    def output_at(self, model_inputs: ModelInputs, weights: SlotWeights) -> torch.Tensor:
        self.counter.example_passes += examples_in(model_inputs)
        any_factors = next(iter(self.factors.values()))
        return any_factors.model_of(*model_inputs, *weights.values())

    def outputs_at(self, inputs: Sequence[ModelInputs],
                   weights: SlotWeights) -> torch.Tensor:
        return torch.cat([self.output_at(model_inputs, weights).reshape(-1)
                          for model_inputs in inputs])

    def affine_output_slot(self) -> str | None:
        '''The affine slot whose `Linear` writes the model output.'''
        for name in self.slot_names():
            if (self.classifications[name] is affine_slots.SlotClassification.AFFINE
                    and self.factors[name].site.downstream_is_identity):
                return name
        return None


@dataclass(frozen=True)
class FeasibilityReport:
    '''The keys of `slot_name` at the edit and protected inputs. The edit keys
    projected off the protected span have `projected_rank` independent rows of
    `edit_key_count`, and the smallest singular value of the projection divided
    by the largest of the edit keys is `relative_smallest_projected_value`.'''
    slot_name: str
    feasibility: Feasibility
    edit_key_count: int
    key_size: int
    protected_key_rank: int
    joint_key_rank: int
    projected_rank: int
    relative_smallest_projected_value: float

    def reason(self) -> str:
        numbers = (f'{self.edit_key_count} edit keys of size {self.key_size}, protected '
                   f'keys of rank {self.protected_key_rank}, edit and protected keys '
                   f'together of rank {self.joint_key_rank}, projected edit keys of '
                   f'rank {self.projected_rank} with relative smallest singular value '
                   f'{self.relative_smallest_projected_value:.1e}')
        if self.feasibility is Feasibility.FEASIBLE:
            return f'{numbers}, so the projected Gram matrix is invertible'
        return (f'{numbers}, so {self.edit_key_count - self.projected_rank} edit keys '
                f'lie in the span of the protected keys and the projected Gram matrix '
                f'is singular')


@dataclass(frozen=True)
class PlanStep:
    slot_names: tuple[str, ...]
    solver: EditSolver
    reason: str
    null_space_kind: NullSpaceKind | None = None


@dataclass(frozen=True)
class EditPlan:
    steps: tuple[PlanStep, ...]
    feasibility: FeasibilityReport | None

    def describe(self) -> str:
        return '; '.join(f'{index + 1}. {step.solver.value} on '
                         f'{", ".join(step.slot_names)}'
                         + (f' in the {step.null_space_kind.value}'
                            if step.null_space_kind else '')
                         for index, step in enumerate(self.steps))


@dataclass(frozen=True)
class UpstreamCandidate:
    slot_name: str
    null_space_kind: NullSpaceKind
    null_dimension: int
    relative_linearised_residual: float


def examples_in(model_inputs: ModelInputs) -> int:
    return model_inputs[0].shape[0] if model_inputs[0].dim() > 1 else 1


def compile_parametrised_model(model: cat.Morphism,
                               sizes: dict[str, int]) -> ParametrisedModel:
    flat = structured_jacobian.flatten_parametrised_model(model)
    return ParametrisedModel(
        flat=flat,
        classifications=affine_slots.classify_slots_at_output(
            show_grabbed_parameters.grab_parameters(model)),
        factors={name: structured_jacobian.compile_slot_factors(flat, name, sizes)
                 for name in flat.slot_names()})


def slot_keys(model: ParametrisedModel, slot_name: str,
              inputs: Sequence[ModelInputs], weights: SlotWeights) -> torch.Tensor:
    factors = model.factors[slot_name]
    model.counter.example_passes += sum(examples_in(model_inputs) for model_inputs in inputs)
    return torch.cat([structured_jacobian.activation_rows(
        factors.activation_of(*model_inputs, *weights.values()), factors.site)
        for model_inputs in inputs], dim=0)



def slot_output_rows(output: torch.Tensor, keys: torch.Tensor) -> torch.Tensor:
    '''The output of a slot writing the model output, one row per key. The
    broadcast positions of the output come first, in the order of the key rows.'''
    return output.reshape(keys.shape[0], -1)


def check_row_layout(model: ParametrisedModel, slot_name: str,
                     model_inputs: ModelInputs, weights: SlotWeights) -> None:
    keys = slot_keys(model, slot_name, (model_inputs,), weights)
    rows = slot_output_rows(model.output_at(model_inputs, weights), keys)
    from_keys = keys @ weights[slot_name].reshape(keys.shape[1], -1)
    mismatch = float((rows - from_keys).abs().max())
    if mismatch > 1e-8 * (1 + float(rows.abs().max())):
        raise SlotRowLayoutError(
            f'output rows of slot {slot_name!r} differ from keys times weight by '
            f'{mismatch:.1e}')


def matrix_rank(matrix: torch.Tensor) -> int:
    if matrix.numel() == 0:
        return 0
    return structured_jacobian.orthonormal_row_space(matrix).shape[1]


def affine_feasibility(model: ParametrisedModel, slot_name: str, request: EditRequest,
                       weights: SlotWeights) -> FeasibilityReport:
    edit_keys = slot_keys(model, slot_name, request.edit_inputs, weights)
    protected_keys = slot_keys(model, slot_name, request.protected_inputs, weights)
    protected_basis = structured_jacobian.orthonormal_row_space(protected_keys)
    projected = edit_keys - edit_keys @ protected_basis @ protected_basis.T
    projected_values = torch.linalg.svdvals(projected)
    edit_scale = float(torch.linalg.svdvals(edit_keys).max())
    relative_smallest = float(projected_values.min()) / edit_scale
    projected_rank = int((projected_values
                          > FEASIBILITY_RELATIVE_TOLERANCE * edit_scale).sum())
    is_feasible = (projected_rank == edit_keys.shape[0]
                   and relative_smallest > FEASIBILITY_RELATIVE_TOLERANCE)
    return FeasibilityReport(
        slot_name=slot_name,
        feasibility=Feasibility.FEASIBLE if is_feasible else Feasibility.INFEASIBLE,
        edit_key_count=edit_keys.shape[0],
        key_size=edit_keys.shape[1],
        protected_key_rank=protected_basis.shape[1],
        joint_key_rank=matrix_rank(torch.cat([protected_keys, edit_keys])),
        projected_rank=projected_rank,
        relative_smallest_projected_value=relative_smallest)


def free_input_basis(model: ParametrisedModel, slot_name: str,
                     protected_inputs: Sequence[ModelInputs],
                     weights: SlotWeights) -> torch.Tensor:
    '''Orthonormal columns spanning the edits of the slot, flattened, whose input
    side is orthogonal to every protected activation.'''
    protected_keys = slot_keys(model, slot_name, protected_inputs, weights)
    free_directions = structured_jacobian.orthonormal_null_space(protected_keys)
    output_size = weights[slot_name].numel() // protected_keys.shape[1]
    return torch.kron(free_directions, torch.eye(output_size, dtype=free_directions.dtype))


def first_order_null_basis(model: ParametrisedModel, slot_name: str,
                           protected_inputs: Sequence[ModelInputs],
                           weights: SlotWeights) -> torch.Tensor:
    null_space = structured_jacobian.protected_null_space(
        structured_jacobian.factored_jacobian(
            model.factors[slot_name], protected_inputs, weights))
    return structured_jacobian.orthonormal_row_space(null_space.as_matrix().T)


def null_basis(model: ParametrisedModel, slot_name: str, kind: NullSpaceKind,
               protected_inputs: Sequence[ModelInputs],
               weights: SlotWeights) -> torch.Tensor:
    if kind is NullSpaceKind.FREE_INPUT_DIRECTIONS:
        return free_input_basis(model, slot_name, protected_inputs, weights)
    return first_order_null_basis(model, slot_name, protected_inputs, weights)


def edit_residual(model: ParametrisedModel, request: EditRequest,
                  weights: SlotWeights) -> torch.Tensor:
    return torch.cat([target.reshape(-1) for target in request.edit_targets]) \
        - model.outputs_at(request.edit_inputs, weights)


def edit_jacobian(model: ParametrisedModel, slot_name: str, request: EditRequest,
                  weights: SlotWeights) -> torch.Tensor:
    '''The Jacobian of the stacked edit outputs with respect to the slot,
    flattened, one row per output entry.'''
    def edit_outputs(slot_weight: torch.Tensor) -> torch.Tensor:
        return model.outputs_at(request.edit_inputs, weights | {slot_name: slot_weight})
    jacobian = torch.autograd.functional.jacobian(edit_outputs, weights[slot_name],
                                                  vectorize=True)
    model.counter.example_passes += jacobian.shape[0] * len(request.edit_inputs)
    return jacobian.reshape(jacobian.shape[0], -1)


def relative_projected_residual(jacobian: torch.Tensor, basis: torch.Tensor,
                                residual: torch.Tensor) -> float:
    if basis.shape[1] == 0:
        return 1.0
    projected = jacobian @ basis
    coefficients = torch.linalg.lstsq(projected, residual.unsqueeze(1)).solution
    remaining = residual - (projected @ coefficients).squeeze(1)
    return float(remaining.norm() / residual.norm())


def upstream_candidate(model: ParametrisedModel, slot_name: str, request: EditRequest,
                       weights: SlotWeights) -> UpstreamCandidate:
    kind = NullSpaceKind.FREE_INPUT_DIRECTIONS
    basis = free_input_basis(model, slot_name, request.protected_inputs, weights)
    if basis.shape[1] == 0:
        kind = NullSpaceKind.FIRST_ORDER
        basis = first_order_null_basis(model, slot_name, request.protected_inputs, weights)
    return UpstreamCandidate(
        slot_name=slot_name,
        null_space_kind=kind,
        null_dimension=basis.shape[1],
        relative_linearised_residual=relative_projected_residual(
            edit_jacobian(model, slot_name, request, weights), basis,
            edit_residual(model, request, weights)))


def iterative_solver_for(candidate: UpstreamCandidate, edit_entries: int,
                         gauss_newton_entry_limit: int) -> EditSolver:
    if candidate.null_dimension * edit_entries <= gauss_newton_entry_limit:
        return EditSolver.PROJECTED_GAUSS_NEWTON
    return EditSolver.PROJECTED_GRADIENT


def iterative_step(candidate: UpstreamCandidate, solver: EditSolver,
                   others: Sequence[UpstreamCandidate]) -> PlanStep:
    compared = ', '.join(f'{other.slot_name} {other.relative_linearised_residual:.2f}'
                         for other in others)
    return PlanStep(
        slot_names=(candidate.slot_name,),
        solver=solver,
        null_space_kind=candidate.null_space_kind,
        reason=(f'the {candidate.null_space_kind.value} of {candidate.slot_name} have '
                f'dimension {candidate.null_dimension}, and the projected linearisation '
                f'leaves a relative edit residual of '
                f'{candidate.relative_linearised_residual:.2e}, the smallest among the '
                f'upstream slots ({compared})'))


def plan_edit(model: ParametrisedModel, request: EditRequest, weights: SlotWeights,
              gauss_newton_entry_limit: int = GAUSS_NEWTON_ENTRY_LIMIT) -> EditPlan:
    output_slot = model.affine_output_slot()
    if output_slot is None:
        raise NoAffineOutputSlot(
            f'none of the slots {model.slot_names()} is affine and writes the output')
    check_row_layout(model, output_slot, request.edit_inputs[0], weights)
    feasibility = affine_feasibility(model, output_slot, request, weights)
    closed_form = PlanStep(slot_names=(output_slot,),
                           solver=EditSolver.CLOSED_FORM_NULL_SPACE,
                           reason=f'{output_slot} is affine and writes the output; '
                                  f'{feasibility.reason()}')
    if feasibility.feasibility is Feasibility.FEASIBLE:
        return EditPlan(steps=(closed_form,), feasibility=feasibility)
    candidates = sorted(
        (upstream_candidate(model, name, request, weights)
         for name in model.slot_names() if name != output_slot),
        key=lambda candidate: candidate.relative_linearised_residual)
    if not candidates:
        raise NoUpstreamSlot(
            f'the closed form at {output_slot} is infeasible with '
            f'{feasibility.reason()}, and {output_slot} is the only slot of the model')
    chosen = candidates[0]
    edit_entries = sum(target.numel() for target in request.edit_targets)
    correction = PlanStep(
        slot_names=(output_slot,), solver=EditSolver.CLOSED_FORM_NULL_SPACE,
        reason=(f'a correction at {output_slot} removes the protected drift left by the '
                f'iterative step exactly and the part of the edit residual outside the '
                f'protected key span; {feasibility.reason()}'))
    return EditPlan(
        steps=(iterative_step(
            chosen, iterative_solver_for(chosen, edit_entries, gauss_newton_entry_limit),
            candidates), correction),
        feasibility=feasibility)
