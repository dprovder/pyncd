# Claude Opus 5.5, effort 10.
'''Editing the feed-forward `c_proj` of a GPT-2 block upstream of `lm_head`, with every protected sentence kept, and planning that two-slot edit.

`solver_plan.plan_edit` forms the Jacobian of the edit outputs with respect to the
whole upstream weight, and it spans the free input directions with a Kronecker
product. For the `c_proj` of GPT-2 small the weight has 3072 by 768 entries, so
the Kronecker product alone would have about two million columns of 2.4 million
entries. This module computes the same projected Gauss–Newton step in a factored
form that never builds either matrix.

The upstream slot is a `c_proj` of weight `W`, read as a matrix from the 3072
GELU activations of a position, its keys, to the 768 entries of the residual
stream. An edit of `W` is kept orthogonal to every protected key, so the `c_proj`
output at every protected position is the same as before. The protected sentences
and the edit prompts are separate sequences, so the layers after `c_proj` read the
same values at every protected position, attention included, and every protected
logit is kept to every order.

Let `U` hold the keys of every position of every edit prompt, one row per
position, and let `Ũ` be those keys with their components in the span of the
protected keys removed. Every allowed edit that changes the edit outputs is
`ΔW = Ũᵀ G` for a matrix `G` of one row per edit position. Its change of the
`c_proj` output at the edit positions is `U ΔW = Ũ Ũᵀ G`, and its squared norm
is the trace of `Gᵀ Ũ Ũᵀ G`. The Gauss–Newton step that removes the linearised
residual `r` of the watched logits with the least `‖ΔW‖` is `G = Jᵀ y`, where
`J` is the Jacobian of the watched logits with respect to the `c_proj` output at
the edit positions, `A = J (Ũ Ũᵀ ⊗ I) Jᵀ`, and `y = (A + μ I)⁻¹ r`. This is the
step `solver_execution.gauss_newton_direction` takes in the basis of the free
input directions, written in the dual form, with `A` of one row and column per
watched logit.

The Gauss–Newton step fits a watched set of logits at the last position of each
edit prompt, meaning the target token and the tokens the unedited model ranks
highest there. A fit of all 50257 logits is not reachable from a change of 768
numbers through the final layer normalisation and `lm_head`, and
`full_vocabulary_linearised_residual` measures how much of it is.

`plan_two_slot_edit` keeps the closed form at `lm_head` alone when it is
feasible and its projected edit keys are well conditioned. Otherwise it chooses
the upstream candidate whose linearised step leaves the smallest residual, and
among equal residuals the smallest predicted `‖ΔW‖`, and follows it by the
closed-form correction at `lm_head` of `solver_execution.closed_form_correction`.
The correction fits either the whole target logits or, from
`watched_correction_targets`, the logits after the upstream step with only the
watched entries replaced. It falls back to the closed form alone when no upstream candidate can change the
edit outputs and the closed form is feasible, and raises `solver_plan.NoUpstreamSlot`
when neither can.

The log is `obsidian/00-meta/logs/2026-12-02 Two-Layer Edits of GPT-2.md`.
'''
import contextlib
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass

import torch
import transformers

import weight_space.algebra.pretrained_edits as pretrained_edits
import weight_space.algebra.solver_execution as solver_execution
import weight_space.algebra.solver_plan as solver_plan
import weight_space.algebra.structured_jacobian as structured_jacobian

WELL_CONDITIONED_RELATIVE_VALUE = 1e-2
UNCHANGED_RELATIVE_RESIDUAL = 1.0 - 1e-6
EQUAL_RESIDUAL_TOLERANCE = 1e-6
OUTPUT_SLOT_NAME = 'lm_head'

type ParameterOf = Callable[[transformers.GPT2LMHeadModel], torch.nn.Parameter]


@dataclass(frozen=True)
class WatchedEdit:
    '''An edit prompt, the vocabulary entries of its last-position logits fitted
    by the upstream step, and the values wanted there.'''
    prompt: torch.Tensor
    watched_tokens: torch.Tensor
    watched_targets: torch.Tensor


@dataclass(frozen=True)
class UpstreamProblem:
    '''The keys of the `c_proj` of `layer` at every position of every edit
    prompt, and the same keys with their components in the span of the
    protected keys removed, both in float64.'''
    layer: int
    edits: tuple[WatchedEdit, ...]
    edit_keys: torch.Tensor
    projected_edit_keys: torch.Tensor
    positions_per_edit: tuple[int, ...]
    protected_key_rank: int

    def slot_name(self) -> str:
        return contraction_slot_name(self.layer)

    def key_gram(self) -> torch.Tensor:
        return self.projected_edit_keys @ self.projected_edit_keys.T

    def edit_position_slices(self) -> tuple[slice, ...]:
        starts = [0]
        for count in self.positions_per_edit:
            starts.append(starts[-1] + count)
        return tuple(slice(start, end) for start, end in zip(starts, starts[1:]))

    def free_dimension(self, output_width: int) -> int:
        return (self.edit_keys.shape[1] - self.protected_key_rank) * output_width


@dataclass(frozen=True)
class GaussNewtonSettings:
    iteration_limit: int
    residual_tolerance: float
    damping: float = solver_execution.GAUSS_NEWTON_DAMPING
    halving_limit: int = solver_execution.HALVING_LIMIT


@dataclass(frozen=True)
class UpstreamEditOutcome:
    '''`weight_change` is `ΔW` of the `c_proj`, `[3072, 768]` for GPT-2 small,
    and `residual_norms` the norm of the watched residual before each
    iteration and after the last.'''
    weight_change: torch.Tensor
    iterations: int
    residual_norms: tuple[float, ...]
    seconds: float


@dataclass(frozen=True)
class FactoredUpstreamCandidate:
    slot_name: str
    layer: int
    null_dimension: int
    relative_linearised_residual: float
    predicted_change_norm: float

    def ordering_key(self) -> tuple[float, float]:
        residual = (0.0 if self.relative_linearised_residual < EQUAL_RESIDUAL_TOLERANCE
                    else self.relative_linearised_residual)
        return residual, self.predicted_change_norm


def contraction_slot_name(layer: int) -> str:
    return f'h.{layer}.mlp.c_proj'


def contraction_parameter_of(layer: int) -> ParameterOf:
    return lambda model: model.transformer.h[layer].mlp.c_proj.weight


def unembedding_parameter_of(model: transformers.GPT2LMHeadModel) -> torch.nn.Parameter:
    return model.lm_head.weight


def watched_edit(model: transformers.GPT2LMHeadModel, prompt: torch.Tensor,
                 target_logits: torch.Tensor, competitor_count: int) -> WatchedEdit:
    '''The target token, which is the largest entry of `target_logits`, and the
    `competitor_count` tokens the unedited model ranks highest at the last
    position of `prompt`.'''
    target_token = int(target_logits.argmax())
    ranked = pretrained_edits.logits_of(model, prompt)[-1].argsort(descending=True)
    competitors = ranked[ranked != target_token][:competitor_count]
    watched = torch.cat([torch.tensor([target_token]), competitors])
    return WatchedEdit(prompt=prompt, watched_tokens=watched,
                       watched_targets=target_logits[watched].double())


def projected_off_span(keys: torch.Tensor, protected_basis: torch.Tensor) -> torch.Tensor:
    return keys - keys @ protected_basis @ protected_basis.T


def fraction_outside_span(keys: torch.Tensor, protected_basis: torch.Tensor) -> torch.Tensor:
    '''The norm of each key row outside the protected span divided by its norm.'''
    return projected_off_span(keys, protected_basis).norm(dim=1) / keys.norm(dim=1)


def upstream_problem(model: transformers.GPT2LMHeadModel, layer: int,
                     edits: Sequence[WatchedEdit],
                     protected_keys: torch.Tensor) -> UpstreamProblem:
    per_edit = [pretrained_edits.contraction_keys(model, layer, edit.prompt).double()
                for edit in edits]
    edit_keys = torch.cat(per_edit)
    protected_basis = structured_jacobian.orthonormal_row_space(protected_keys)
    return UpstreamProblem(
        layer=layer, edits=tuple(edits), edit_keys=edit_keys,
        projected_edit_keys=projected_off_span(edit_keys, protected_basis),
        positions_per_edit=tuple(keys.shape[0] for keys in per_edit),
        protected_key_rank=protected_basis.shape[1])


@contextlib.contextmanager
def contraction_output_changed(model: transformers.GPT2LMHeadModel, layer: int,
                               change: torch.Tensor) -> Iterator[None]:
    '''Inside the block, `change`, one row per position of the sequence read, is
    added to the output of the `c_proj` of `layer`.'''
    handle = model.transformer.h[layer].mlp.c_proj.register_forward_hook(
        lambda module, inputs, output: output + change.to(output.dtype).unsqueeze(0))
    try:
        yield
    finally:
        handle.remove()


@contextlib.contextmanager
def parameters_frozen(model: transformers.GPT2LMHeadModel) -> Iterator[None]:
    '''No gradient is accumulated into the parameters inside the block.'''
    previous = [parameter.requires_grad for parameter in model.parameters()]
    model.requires_grad_(False)
    try:
        yield
    finally:
        for parameter, required in zip(model.parameters(), previous):
            parameter.requires_grad_(required)


def watched_logits(model: transformers.GPT2LMHeadModel, layer: int, edit: WatchedEdit,
                   change: torch.Tensor) -> torch.Tensor:
    with contraction_output_changed(model, layer, change):
        logits = model(edit.prompt.unsqueeze(0)).logits[0, -1]
    return logits[edit.watched_tokens].double()


def output_changes(problem: UpstreamProblem,
                   coefficients: torch.Tensor) -> tuple[torch.Tensor, ...]:
    '''`U ΔW = Ũ Ũᵀ G`, cut into the positions of each edit prompt.'''
    changes = problem.key_gram() @ coefficients
    return tuple(changes[positions] for positions in problem.edit_position_slices())


def watched_residual(model: transformers.GPT2LMHeadModel, problem: UpstreamProblem,
                     coefficients: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        return torch.cat([edit.watched_targets - watched_logits(model, problem.layer,
                                                                edit, change)
                          for edit, change in zip(problem.edits,
                                                  output_changes(problem, coefficients))])


def watched_jacobian(model: transformers.GPT2LMHeadModel, problem: UpstreamProblem,
                     coefficients: torch.Tensor) -> torch.Tensor:
    '''The Jacobian of the watched logits of every edit with respect to the
    `c_proj` output at every edit position, `[rows, positions, width]`. It is
    zero between one prompt's logits and another prompt's positions.'''
    changes = output_changes(problem, coefficients)
    width = coefficients.shape[1]
    rows = sum(len(edit.watched_tokens) for edit in problem.edits)
    jacobian = torch.zeros(rows, problem.edit_keys.shape[0], width, dtype=torch.float64)
    row = 0
    with parameters_frozen(model):
        for edit, change, positions in zip(problem.edits, changes,
                                           problem.edit_position_slices()):
            block = torch.autograd.functional.jacobian(
                lambda varied: watched_logits(model, problem.layer, edit, varied),
                change.to(model.dtype))
            jacobian[row:row + block.shape[0], positions] = block.double()
            row += block.shape[0]
    return jacobian


def dual_normal_matrix(jacobian: torch.Tensor, key_gram: torch.Tensor) -> torch.Tensor:
    '''`A = J (Ũ Ũᵀ ⊗ I) Jᵀ`.'''
    return torch.einsum('rpw,pq,sqw->rs', jacobian, key_gram, jacobian)


def damped_dual_solution(normal: torch.Tensor, residual: torch.Tensor,
                         damping: float) -> torch.Tensor:
    scale = damping * float(normal.diagonal().max())
    return torch.linalg.solve(
        normal + scale * torch.eye(normal.shape[0], dtype=normal.dtype), residual)


def gauss_newton_coefficients(jacobian: torch.Tensor, key_gram: torch.Tensor,
                              residual: torch.Tensor, damping: float) -> torch.Tensor:
    dual = damped_dual_solution(dual_normal_matrix(jacobian, key_gram), residual, damping)
    return torch.einsum('rpw,r->pw', jacobian, dual)


def linearised_candidate(model: transformers.GPT2LMHeadModel,
                         problem: UpstreamProblem) -> FactoredUpstreamCandidate:
    '''The residual left by the first undamped linearised step, relative to the
    residual before it, and the `‖ΔW‖` of that step, `sqrt(yᵀ A y)`.'''
    width = model.config.n_embd
    coefficients = torch.zeros(problem.edit_keys.shape[0], width, dtype=torch.float64)
    residual = watched_residual(model, problem, coefficients)
    normal = dual_normal_matrix(watched_jacobian(model, problem, coefficients),
                                problem.key_gram())
    dual = torch.linalg.pinv(normal, rtol=solver_execution.PSEUDO_INVERSE_RELATIVE_TOLERANCE,
                             hermitian=True) @ residual
    return FactoredUpstreamCandidate(
        slot_name=problem.slot_name(), layer=problem.layer,
        null_dimension=problem.free_dimension(width),
        relative_linearised_residual=float((residual - normal @ dual).norm()
                                           / residual.norm()),
        predicted_change_norm=float(dual @ normal @ dual) ** 0.5)


def halved_until_decrease(model: transformers.GPT2LMHeadModel, problem: UpstreamProblem,
                          coefficients: torch.Tensor, step: torch.Tensor,
                          current_norm: float, halving_limit: int
                          ) -> tuple[torch.Tensor, float] | None:
    for halving in range(halving_limit):
        trial = coefficients + step / 2 ** halving
        trial_norm = float(watched_residual(model, problem, trial).norm())
        if trial_norm < current_norm:
            return trial, trial_norm
    return None


def gauss_newton_upstream_edit(model: transformers.GPT2LMHeadModel,
                               problem: UpstreamProblem,
                               settings: GaussNewtonSettings) -> UpstreamEditOutcome:
    start = time.perf_counter()
    key_gram = problem.key_gram()
    coefficients = torch.zeros(problem.edit_keys.shape[0], model.config.n_embd,
                               dtype=torch.float64)
    norms = [float(watched_residual(model, problem, coefficients).norm())]
    iterations = 0
    while iterations < settings.iteration_limit and norms[-1] > settings.residual_tolerance:
        residual = watched_residual(model, problem, coefficients)
        step = gauss_newton_coefficients(watched_jacobian(model, problem, coefficients),
                                         key_gram, residual, settings.damping)
        improved = halved_until_decrease(model, problem, coefficients, step, norms[-1],
                                         settings.halving_limit)
        if improved is None:
            break
        coefficients, improved_norm = improved
        norms.append(improved_norm)
        iterations += 1
    return UpstreamEditOutcome(
        weight_change=problem.projected_edit_keys.T @ coefficients,
        iterations=iterations, residual_norms=tuple(norms),
        seconds=time.perf_counter() - start)


def full_vocabulary_linearised_residual(model: transformers.GPT2LMHeadModel,
                                        prompt: torch.Tensor,
                                        target_logits: torch.Tensor) -> float:
    '''The relative residual of all last-position logits of `prompt` left by
    the best change of the residual stream entering `ln_f` there, to first
    order. The Jacobian is `lm_head` times the Jacobian of `ln_f`, in float64.'''
    stream = stream_entering_final_norm(model, prompt)
    final_norm = model.transformer.ln_f
    unembedding = model.lm_head.weight.detach().double()

    def normalised(entering: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.layer_norm(
            entering, entering.shape, final_norm.weight.detach().double(),
            final_norm.bias.detach().double(), final_norm.eps)
    norm_jacobian = torch.autograd.functional.jacobian(normalised, stream)
    jacobian = unembedding @ norm_jacobian
    residual = target_logits.double() - unembedding @ normalised(stream)
    solution = torch.linalg.lstsq(jacobian, residual.unsqueeze(1)).solution
    return float((residual - (jacobian @ solution).squeeze(1)).norm() / residual.norm())


def stream_entering_final_norm(model: transformers.GPT2LMHeadModel,
                                             prompt: torch.Tensor) -> torch.Tensor:
    return pretrained_edits.captured_input_of(model, model.transformer.ln_f,
                                              prompt)[-1].double()


def plan_two_slot_edit(output_feasibility: solver_plan.FeasibilityReport,
                       candidates: Sequence[FactoredUpstreamCandidate],
                       well_conditioned_value: float = WELL_CONDITIONED_RELATIVE_VALUE
                       ) -> solver_plan.EditPlan:
    closed_form_alone = solver_plan.PlanStep(
        slot_names=(output_feasibility.slot_name,),
        solver=solver_plan.EditSolver.CLOSED_FORM_NULL_SPACE,
        reason=f'{output_feasibility.slot_name} is affine and writes the output; '
               f'{output_feasibility.reason()}')
    is_feasible = output_feasibility.feasibility is solver_plan.Feasibility.FEASIBLE
    if (is_feasible and output_feasibility.relative_smallest_projected_value
            >= well_conditioned_value):
        return solver_plan.EditPlan(steps=(closed_form_alone,),
                                    feasibility=output_feasibility)
    usable = sorted((candidate for candidate in candidates
                     if candidate.null_dimension > 0
                     and candidate.relative_linearised_residual < UNCHANGED_RELATIVE_RESIDUAL),
                    key=FactoredUpstreamCandidate.ordering_key)
    compared = ', '.join(f'{candidate.slot_name} residual '
                         f'{candidate.relative_linearised_residual:.1e} '
                         f'‖ΔW‖ {candidate.predicted_change_norm:.2f}'
                         for candidate in candidates)
    if not usable:
        if is_feasible:
            return solver_plan.EditPlan(steps=(closed_form_alone,),
                                        feasibility=output_feasibility)
        raise solver_plan.NoUpstreamSlot(
            f'the closed form at {output_feasibility.slot_name} is infeasible with '
            f'{output_feasibility.reason()}, and no upstream candidate changes the edit '
            f'outputs ({compared or "no candidates"})')
    chosen = usable[0]
    upstream = solver_plan.PlanStep(
        slot_names=(chosen.slot_name,), solver=solver_plan.EditSolver.PROJECTED_GAUSS_NEWTON,
        null_space_kind=solver_plan.NullSpaceKind.FREE_INPUT_DIRECTIONS,
        reason=(f'the closed form at {output_feasibility.slot_name} is '
                f'{"poorly conditioned" if is_feasible else "infeasible"}; the free input '
                f'directions of {chosen.slot_name} have dimension {chosen.null_dimension} '
                f'and its linearised step has the smallest residual and then the '
                f'smallest ‖ΔW‖ ({compared})'))
    correction = solver_plan.PlanStep(
        slot_names=(output_feasibility.slot_name,),
        solver=solver_plan.EditSolver.CLOSED_FORM_NULL_SPACE,
        reason=(f'a correction at {output_feasibility.slot_name} removes the part of the '
                f'edit residual outside the protected key span'))
    return solver_plan.EditPlan(steps=(upstream, correction),
                                feasibility=output_feasibility)


def unembedding_correction(model: transformers.GPT2LMHeadModel,
                           slot_model: solver_plan.ParametrisedModel,
                           unembedding: solver_plan.SlotWeights,
                           edit_prompts: Sequence[torch.Tensor],
                           edit_targets: tuple[torch.Tensor, ...],
                           protected_keys: torch.Tensor) -> torch.Tensor:
    '''The change of `lm_head`, in the order of the slot, from the closed-form
    correction of `solver_execution` at the keys `model` produces now. The
    protected keys are the ones read before the upstream step, which that step
    leaves unchanged, so the protected part of the correction is zero.'''
    slot = slot_model.slot_names()[0]
    request = solver_plan.EditRequest(
        edit_inputs=tuple((pretrained_edits.unembedding_keys(model, prompt)[-1:].double(),)
                          for prompt in edit_prompts),
        edit_targets=edit_targets, protected_inputs=((protected_keys,),))
    corrected = solver_execution.closed_form_correction(
        slot_model, slot, request, slot_model.outputs_at(request.protected_inputs, unembedding),
        unembedding)
    return corrected[slot] - unembedding[slot]


def watched_correction_targets(model: transformers.GPT2LMHeadModel,
                               edits: Sequence[WatchedEdit]) -> tuple[torch.Tensor, ...]:
    '''The last-position logits `model` gives each edit prompt now, with the
    watched entries set to their targets, one row per edit.'''
    def target_of(edit: WatchedEdit) -> torch.Tensor:
        logits = pretrained_edits.logits_of(model, edit.prompt)[-1].double()
        logits[edit.watched_tokens] = edit.watched_targets
        return logits.unsqueeze(0)
    return tuple(target_of(edit) for edit in edits)


@contextlib.contextmanager
def holding_changes(model: transformers.GPT2LMHeadModel,
                    changes: Sequence[tuple[ParameterOf, torch.Tensor]]) -> Iterator[None]:
    '''Inside the block each parameter holds its value plus its change, the
    change written in the layout the parameter is stored in.'''
    with contextlib.ExitStack() as stack:
        for parameter_of, change in changes:
            parameter = parameter_of(model)
            stack.enter_context(pretrained_edits.holding(
                parameter, parameter.detach().double() + change))
        yield


def float64_protected_logit_drift(model: transformers.GPT2LMHeadModel,
                                  changes: Sequence[tuple[ParameterOf, torch.Tensor]],
                                  sequences: Sequence[torch.Tensor]) -> float:
    '''The largest change of a logit of `sequences` from a float64 forward pass.
    The model is converted to float64 in place and back after, which loses
    nothing, because every float32 value is a float64 value.'''
    original_dtype = model.dtype
    model.double()
    try:
        reference = [pretrained_edits.logits_of(model, sequence) for sequence in sequences]
        with holding_changes(model, changes):
            return max(float((pretrained_edits.logits_of(model, sequence) - logits)
                             .abs().max())
                       for sequence, logits in zip(sequences, reference))
    finally:
        model.to(original_dtype)
