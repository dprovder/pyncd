# Claude Opus 5.5, effort 10.
'''Fine-tuning a GPT-2 until an edit specification is met, with the losses, the stopping rule and the constraints of the tuned baselines.

An edit is met when the target token leads every other token by `margin` logits
at the last position of its prompt, to within `tolerance`. The edit loss is
either the hinge `max(0, margin - (z_target - max_other z))` summed over the edit
prompts, or the negative log-likelihood of the target, which is the loss of FT
and FT-L in Meng et al. 2022. Protection is the Kullback-Leibler divergence of
the edited next-token distribution from the unedited one, averaged over every
protected position. It is computed one batch of protected sequences at a time,
with a backward pass per batch, so that only one batch of logits is held.

`trained_until_specification` runs Adam and stops at the first step at which
the specification holds, or, under `StoppingRule.SPECIFICATION_MET_AND_PROTECTED`,
at the first step at which it holds and the protected divergence is below a
tolerance. The penalty on the divergence follows a `PenaltySchedule`, which is
constant for the penalised baselines and grows geometrically for the schedule.

The slot-restricted baselines train changes of the `c_proj` of one block and of
`lm_head` without changing the model. `cached_suffix_inputs` reads, from the
unedited model, the keys of that `c_proj` and the residual stream leaving its
block. A change `ΔW` of the `c_proj` changes that stream by `keys ΔW`, and
`suffix_logits` runs the later blocks, `ln_f` and `lm_head` from there.

The log is `obsidian/00-meta/logs/2026-12-02 Tuned Fine-Tuning Baselines for GPT-2 Edits.md`.
'''

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import Enum

import torch
import transformers

import weight_space.algebra.pretrained_edits as pretrained_edits


class EditLoss(Enum):
    MARGIN_HINGE = 'margin hinge'
    TARGET_NEGATIVE_LOG_LIKELIHOOD = 'negative log-likelihood of the target'


class StoppingRule(Enum):
    SPECIFICATION_MET = 'specification met'
    SPECIFICATION_MET_AND_PROTECTED = (
        'specification met and protected divergence below tolerance'
    )


@dataclass(frozen=True)
class EditSpecification:
    margin: float
    tolerance: float

    def is_met(self, margins: torch.Tensor) -> bool:
        return bool((margins >= self.margin - self.tolerance).all())


def target_margins(last_logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    '''`z_target - max_other z` for each row of `last_logits`, `[edits, vocabulary]`.'''
    rows = torch.arange(len(targets))
    others = last_logits.index_put(
        (rows, targets), torch.tensor(-math.inf, dtype=last_logits.dtype)
    )
    return last_logits[rows, targets] - others.max(dim=-1).values


def edit_loss(
    last_logits: torch.Tensor,
    targets: torch.Tensor,
    specification: EditSpecification,
    loss: EditLoss,
) -> torch.Tensor:
    match loss:
        case EditLoss.MARGIN_HINGE:
            return torch.relu(
                specification.margin - target_margins(last_logits, targets)
            ).sum()
        case EditLoss.TARGET_NEGATIVE_LOG_LIKELIHOOD:
            rows = torch.arange(len(targets))
            return -last_logits.log_softmax(-1)[rows, targets].sum()


@dataclass(frozen=True)
class PenaltySchedule:
    '''The penalty `initial * growth ** (step // interval)`.'''

    initial: float
    growth: float
    interval: int

    def at(self, step: int) -> float:
        return self.initial * self.growth ** (step // self.interval)


def constant_penalty(value: float) -> PenaltySchedule:
    return PenaltySchedule(initial=value, growth=1.0, interval=1)


@dataclass(frozen=True)
class ProtectedPass:
    '''The protected sequences in batches: `batch_logits(index)` gives the
    logits of batch `index` under the current parameters, and `references[index]`
    the unedited logits of the same batch.'''

    batch_logits: Callable[[int], torch.Tensor]
    references: tuple[torch.Tensor, ...]
    position_count: int

    def mean_divergence(self) -> float:
        with torch.no_grad():
            return (
                sum(
                    float(
                        pretrained_edits.next_token_divergence(
                            reference, self.batch_logits(index)
                        ).sum()
                    )
                    for index, reference in enumerate(self.references)
                )
                / self.position_count
            )

    def mean_divergence_with_backward(self, penalty: float) -> float:
        '''The mean divergence over every protected position, with `penalty`
        times it accumulated into the gradients one batch at a time.'''
        total = 0.0
        for index, reference in enumerate(self.references):
            divergence = (
                pretrained_edits.next_token_divergence(
                    reference, self.batch_logits(index)
                ).sum()
                / self.position_count
            )
            (penalty * divergence).backward()
            total += float(divergence.detach())
        return total


@dataclass(frozen=True)
class TrainingSettings:
    '''The learning rate is multiplied by `learning_rate_decay` every
    `penalty.interval` steps, so that a penalty schedule can shrink the steps
    as it grows the penalty. Adam moves each entry by about the learning rate
    whatever the scale of the loss, so a fixed learning rate leaves the protected
    divergence at a level set by the learning rate.'''

    learning_rate: float
    learning_rate_decay: float
    step_limit: int
    penalty: PenaltySchedule
    edit_loss: EditLoss
    stopping_rule: StoppingRule
    protected_tolerance: float


@dataclass(frozen=True)
class TrainingRun:
    '''`steps` Adam steps were taken. `smallest_margins[s]` is the smallest edit
    margin before step `s`. `final_protected_divergence` is NaN when no protected
    pass ran. `retained_step` is the step whose parameters were put back at the
    end, under `StoppingRule.SPECIFICATION_MET_AND_PROTECTED`, when the run
    reached its step limit.'''

    steps: int
    steps_to_specification: int | None
    specification_met: bool
    final_margins: tuple[float, ...]
    final_protected_divergence: float
    smallest_margins: tuple[float, ...]
    retained_step: int | None
    seconds: float


@dataclass(frozen=True)
class RetainedIterate:
    step: int
    margins: torch.Tensor
    divergence: float
    values: tuple[torch.Tensor, ...]


def better_retained(
    current: RetainedIterate | None,
    step: int,
    margins: torch.Tensor,
    divergence: float,
    trainable: Sequence[torch.Tensor],
) -> RetainedIterate:
    '''The iterate with the smaller protected divergence of `current` and the
    parameters as they are at `step`.'''
    if current is not None and current.divergence <= divergence:
        return current
    return RetainedIterate(
        step=step,
        margins=margins,
        divergence=divergence,
        values=tuple(tensor.detach().clone() for tensor in trainable),
    )


def trained_until_specification(
    trainable: Sequence[torch.Tensor],
    edit_last_logits: Callable[[], torch.Tensor],
    targets: torch.Tensor,
    specification: EditSpecification,
    protected: ProtectedPass | None,
    after_step: Callable[[], None],
    settings: TrainingSettings,
) -> TrainingRun:
    '''Adam on `trainable` against the edit loss plus the scheduled penalty
    times the protected divergence. `after_step` runs after every Adam step, for
    a projection or a clamp. With `protected` absent no divergence is computed,
    and the stopping rule must then be `SPECIFICATION_MET`. Under
    `SPECIFICATION_MET_AND_PROTECTED` a run that reaches its step limit ends
    with the parameters of the step that met the specification with the
    smallest protected divergence, where there is one.'''
    start = time.perf_counter()
    optimiser = torch.optim.Adam(trainable, lr=settings.learning_rate)
    decay = torch.optim.lr_scheduler.StepLR(
        optimiser,
        step_size=settings.penalty.interval,
        gamma=settings.learning_rate_decay,
    )
    is_retaining = (
        settings.stopping_rule is StoppingRule.SPECIFICATION_MET_AND_PROTECTED
    )
    smallest: list[float] = []
    first_met: int | None = None
    retained: RetainedIterate | None = None
    divergence = math.nan
    for step in range(settings.step_limit + 1):
        optimiser.zero_grad()
        last_logits = edit_last_logits()
        margins = target_margins(last_logits.detach(), targets)
        smallest.append(float(margins.min()))
        is_met = specification.is_met(margins)
        first_met = step if is_met and first_met is None else first_met
        if is_met and not is_retaining:
            break
        is_last = step == settings.step_limit
        if not is_last:
            edit_loss(
                last_logits, targets, specification, settings.edit_loss
            ).backward()
        if protected is not None:
            divergence = (
                protected.mean_divergence()
                if is_last
                else protected.mean_divergence_with_backward(settings.penalty.at(step))
            )
        if is_met and is_retaining and divergence <= settings.protected_tolerance:
            retained = None
            break
        if is_met and is_retaining:
            retained = better_retained(retained, step, margins, divergence, trainable)
        if is_last:
            break
        optimiser.step()
        decay.step()
        after_step()
    if retained is not None:
        with torch.no_grad():
            for tensor, value in zip(trainable, retained.values):
                tensor.copy_(value)
        margins, divergence = retained.margins, retained.divergence
    return TrainingRun(
        steps=step,
        steps_to_specification=first_met,
        specification_met=specification.is_met(margins),
        final_margins=tuple(float(margin) for margin in margins),
        final_protected_divergence=divergence,
        smallest_margins=tuple(smallest),
        retained_step=None if retained is None else retained.step,
        seconds=time.perf_counter() - start,
    )


def removed_protected_component_of_contraction(
    change: torch.Tensor, basis: torch.Tensor
) -> torch.Tensor:
    '''`change`, `[input, output]`, with its rows in the span of the orthonormal
    columns of `basis`, `[input, rank]`, removed, so that `keys change` is zero
    at every key in that span.'''
    return change - basis @ (basis.T @ change)


def orthonormal_complement(basis: torch.Tensor) -> torch.Tensor:
    '''Orthonormal columns spanning the complement of the span of the
    orthonormal columns of `basis`, `[input, input - rank]`.'''
    values, vectors = torch.linalg.eigh(
        torch.eye(basis.shape[0], dtype=basis.dtype) - basis @ basis.T
    )
    return vectors[:, values > 0.5]


def kept_in_complement_of_unembedding(
    change: torch.Tensor, complement: torch.Tensor
) -> torch.Tensor:
    '''A change of `lm_head` stored as `[vocabulary, input]` with its component
    on the protected keys removed, written through the complement of their
    span, which has 60 columns for GPT-2 small with 100 protected sentences
    where the span has 708.'''
    return (change @ complement) @ complement.T


def length_batches(
    sequences: pretrained_edits.TokenSequences, largest_batch: int
) -> tuple[torch.Tensor, ...]:
    '''The sequences stacked into batches of one length each, ordered by length,
    with at most `largest_batch` sequences per batch, so that no batch holds
    padding.'''
    by_length: dict[int, list[torch.Tensor]] = {}
    for sequence in sequences:
        by_length.setdefault(len(sequence), []).append(sequence)
    return tuple(
        torch.stack(group[first : first + largest_batch])
        for length, group in sorted(by_length.items())
        for first in range(0, len(group), largest_batch)
    )


@dataclass(frozen=True)
class CachedSuffixInputs:
    '''For one batch of equal-length sequences, the keys of the `c_proj` of
    `layer`, `[batch, length, 3072]`, and the residual stream leaving block
    `layer`, `[batch, length, 768]`, both read from the unedited model.'''

    layer: int
    keys: torch.Tensor
    stream: torch.Tensor


def block_output_tensor(
    output: torch.Tensor | tuple[torch.Tensor, ...],
) -> torch.Tensor:
    return output if isinstance(output, torch.Tensor) else output[0]


def cached_suffix_inputs(
    model: transformers.GPT2LMHeadModel, layer: int, batch: torch.Tensor
) -> CachedSuffixInputs:
    captured: dict[str, torch.Tensor] = {}
    block = model.transformer.h[layer]
    handles = (
        block.mlp.c_proj.register_forward_hook(
            lambda module, inputs, output: captured.update(keys=inputs[0].detach())
        ),
        block.register_forward_hook(
            lambda module, inputs, output: captured.update(
                stream=block_output_tensor(output).detach()
            )
        ),
    )
    with torch.no_grad():
        model(batch)
    for handle in handles:
        handle.remove()
    return CachedSuffixInputs(
        layer=layer, keys=captured['keys'], stream=captured['stream']
    )


def suffix_logits(
    model: transformers.GPT2LMHeadModel,
    inputs: CachedSuffixInputs,
    contraction_change: torch.Tensor,
    unembedding_change: torch.Tensor | None,
) -> torch.Tensor:
    '''The logits with `contraction_change` added to the `c_proj` of
    `inputs.layer` and `unembedding_change`, stored as `[vocabulary, input]`,
    added to `lm_head` where it is given.'''
    stream = inputs.stream + inputs.keys @ contraction_change
    for block in model.transformer.h[inputs.layer + 1 :]:
        stream = block_output_tensor(block(stream))
    normalised = model.transformer.ln_f(stream)
    unembedding = model.lm_head.weight
    if unembedding_change is not None:
        unembedding = unembedding + unembedding_change
    return normalised @ unembedding.T


class ProtectedConstraint(Enum):
    '''The equality constraints of the augmented Lagrangian, one per entry. The
    weighted change of the log-probabilities is `√(p / n) (log q − log p)` at every
    protected position and token, with `p` the unedited and `q` the edited
    distribution and `n` the number of positions, so that its squared norm is
    twice the mean divergence to second order. The divergence at each position,
    divided by `n`, is the other choice.'''

    WEIGHTED_LOG_PROBABILITY_CHANGE = 'weighted change of every protected log-probability'
    POSITION_DIVERGENCE = 'divergence at every protected position'


def protected_constraint_values(
    reference: torch.Tensor,
    edited: torch.Tensor,
    constraint: ProtectedConstraint,
    position_count: int,
) -> torch.Tensor:
    match constraint:
        case ProtectedConstraint.WEIGHTED_LOG_PROBABILITY_CHANGE:
            reference_log = reference.log_softmax(-1)
            return (reference_log.exp() / position_count).sqrt() * (
                edited.log_softmax(-1) - reference_log
            )
        case ProtectedConstraint.POSITION_DIVERGENCE:
            return (
                pretrained_edits.next_token_divergence(reference, edited) / position_count
            )


@dataclass(frozen=True)
class AugmentedLagrangianSettings:
    '''The multipliers are updated by `μ ← μ + ρ h` after every `inner_steps` Adam
    steps, and `ρ` grows by `penalty_growth` when the norm of `h` has not fallen
    below `required_decrease` times its norm at the previous update.'''

    learning_rate: float
    inner_steps: int
    step_limit: int
    initial_penalty: float
    penalty_growth: float
    required_decrease: float
    constraint: ProtectedConstraint
    protected_tolerance: float


@dataclass(frozen=True)
class AugmentedLagrangianRun:
    training: TrainingRun
    final_penalty: float
    multiplier_updates: int
    constraint_norms: tuple[float, ...]


def trained_by_augmented_lagrangian(
    trainable: Sequence[torch.Tensor],
    edit_last_logits: Callable[[], torch.Tensor],
    targets: torch.Tensor,
    specification: EditSpecification,
    protected: ProtectedPass,
    after_step: Callable[[], None],
    settings: AugmentedLagrangianSettings,
) -> AugmentedLagrangianRun:
    '''Adam on the hinge edit loss plus `Σ μ h + ρ/2 ‖h‖²` over the protected
    constraints `h = 0`, stopping when the specification holds and the protected
    mean divergence is below `protected_tolerance`. A run reaching its step limit
    ends with the parameters of the step that met the specification with the
    smallest protected divergence, where there is one.'''
    start = time.perf_counter()
    optimiser = torch.optim.Adam(trainable, lr=settings.learning_rate)
    multipliers: list[torch.Tensor | None] = [None] * len(protected.references)
    penalty = settings.initial_penalty
    previous_norm = math.inf
    norms: list[float] = []
    updates = 0
    smallest: list[float] = []
    first_met: int | None = None
    retained: RetainedIterate | None = None
    divergence = math.nan
    reached_tolerance = False
    for step in range(settings.step_limit + 1):
        optimiser.zero_grad()
        last_logits = edit_last_logits()
        margins = target_margins(last_logits.detach(), targets)
        smallest.append(float(margins.min()))
        is_met = specification.is_met(margins)
        first_met = step if is_met and first_met is None else first_met
        is_last = step == settings.step_limit
        is_update = (step + 1) % settings.inner_steps == 0
        if not is_last:
            edit_loss(last_logits, targets, specification, EditLoss.MARGIN_HINGE).backward()
        divergence = 0.0
        squared_norm = 0.0
        for index, reference in enumerate(protected.references):
            edited = protected.batch_logits(index)
            values = protected_constraint_values(
                reference, edited, settings.constraint, protected.position_count
            )
            if multipliers[index] is None:
                multipliers[index] = torch.zeros_like(values.detach())
            if not is_last:
                (
                    (multipliers[index] * values).sum() + 0.5 * penalty * values.pow(2).sum()
                ).backward()
            with torch.no_grad():
                divergence += float(
                    pretrained_edits.next_token_divergence(reference, edited.detach()).sum()
                )
                squared_norm += float(values.detach().pow(2).sum())
                if is_update:
                    multipliers[index].add_(penalty * values.detach())
        divergence /= protected.position_count
        if is_met and divergence <= settings.protected_tolerance:
            reached_tolerance = True
            retained = None
            break
        if is_met:
            retained = better_retained(retained, step, margins, divergence, trainable)
        if is_update:
            norm = math.sqrt(squared_norm)
            norms.append(norm)
            updates += 1
            if norm > settings.required_decrease * previous_norm:
                penalty *= settings.penalty_growth
            previous_norm = norm
        if is_last:
            break
        optimiser.step()
        after_step()
    if retained is not None:
        with torch.no_grad():
            for tensor, value in zip(trainable, retained.values):
                tensor.copy_(value)
        margins, divergence = retained.margins, retained.divergence
    return AugmentedLagrangianRun(
        training=TrainingRun(
            steps=step,
            steps_to_specification=first_met,
            specification_met=specification.is_met(margins),
            final_margins=tuple(float(margin) for margin in margins),
            final_protected_divergence=divergence,
            smallest_margins=tuple(smallest),
            retained_step=None if retained is None or reached_tolerance else retained.step,
            seconds=time.perf_counter() - start,
        ),
        final_penalty=penalty,
        multiplier_updates=updates,
        constraint_norms=tuple(norms),
    )
