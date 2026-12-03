# Claude Opus 5.5, effort 10.
'''Checking the losses, the stopping rule and the constraints of `weight_space.algebra.tuned_finetuning` on a small random GPT-2.

    python weight_space/validate_tuned_baselines.py

The model is a `transformers.GPT2LMHeadModel` in float64 with two layers, two
heads, a width of 32 and a vocabulary of 100, with every parameter drawn at
random and `lm_head` untied from the token embedding. Each edit asks that the
token the unedited model ranks second at the last position of a prompt lead
every other token by `MARGIN`. The validator checks the margin, the hinge, the
negative log-likelihood and the batched divergence against direct
computations, and checks that the forward pass from the cached stream equals
the whole model. It checks that projected-gradient training meets the
specification while every protected logit stays the same to
`PROTECTED_DRIFT_TOLERANCE`, that a run stops at the first step at which the
specification holds, that FT-L keeps every weight change inside its bound, and
that the increasing penalty stops only once the protected divergence is below
its tolerance. `weight_space/experiment_gpt2_tuned_baselines.py` runs the same
methods on the released GPT-2 small.

The folder of this file is taken off the import path, because its `algebra`
folder would otherwise hide the package's top-level `algebra`.
'''

import pathlib
import sys
from collections.abc import Callable
from enum import Enum

FEATURE_FOLDER = pathlib.Path(__file__).resolve().parent
sys.path = [
    str(FEATURE_FOLDER.parent),
    *(
        entry
        for entry in sys.path
        if pathlib.Path(entry or '.').resolve() != FEATURE_FOLDER
    ),
]

import torch  # noqa: E402
import transformers  # noqa: E402

import weight_space.algebra.factored_upstream_edit as factored_upstream_edit  # noqa: E402
import weight_space.algebra.pretrained_edits as pretrained_edits  # noqa: E402
import weight_space.algebra.structured_jacobian as structured_jacobian  # noqa: E402
import weight_space.algebra.tuned_finetuning as tuned_finetuning  # noqa: E402

SEQUENCE_LENGTHS = (5, 6)
VOCABULARY = 100
PARAMETER_SCALE = 0.3
MARGIN = 0.5
TOLERANCE = 1e-2
EDIT_COUNT = 2
PROTECTED_SEQUENCES = 3
BATCH_LIMIT = 2
STEP_LIMIT = 300
LEARNING_RATE = 1e-2
FT_L_BOUND = 5e-3
SCHEDULE = tuned_finetuning.PenaltySchedule(initial=1.0, growth=10.0, interval=10)
SCHEDULE_LEARNING_RATE_DECAY = 0.5
LOOSE_PROTECTED_TOLERANCE = 1.0
SCHEDULE_STEP_LIMIT = 60
PROTECTED_DRIFT_TOLERANCE = 1e-10
ARITHMETIC_TOLERANCE = 1e-10
SPECIFICATION = tuned_finetuning.EditSpecification(margin=MARGIN, tolerance=TOLERANCE)


class TrainedSlots(Enum):
    CONTRACTION = 'c_proj'
    CONTRACTION_AND_UNEMBEDDING = 'c_proj and lm_head'


def report(label: str, holds: bool, detail: str) -> dict[str, bool]:
    print(f'  {label:66} {"ok" if holds else "FAIL"}  {detail}')
    return {label: holds}


def random_untied_gpt2() -> transformers.GPT2LMHeadModel:
    config = transformers.GPT2Config(
        n_layer=2,
        n_head=2,
        n_embd=32,
        vocab_size=VOCABULARY,
        n_positions=64,
        activation_function='gelu_new',
        bos_token_id=0,
        eos_token_id=0,
    )
    model = transformers.GPT2LMHeadModel(config).eval().double()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(torch.randn_like(parameter) * PARAMETER_SCALE)
    pretrained_edits.untie_in_place(model)
    model.double().requires_grad_(False)
    return model


def random_sequences(count: int) -> tuple[torch.Tensor, ...]:
    return tuple(
        torch.randint(0, VOCABULARY, (SEQUENCE_LENGTHS[index % 2],))
        for index in range(count)
    )


def second_ranked_targets(
    model: transformers.GPT2LMHeadModel, prompts: tuple[torch.Tensor, ...]
) -> torch.Tensor:
    return torch.stack(
        [
            pretrained_edits.logits_of(model, prompt)[-1].argsort(descending=True)[1]
            for prompt in prompts
        ]
    )


def check_edit_losses() -> dict[str, bool]:
    logits = torch.randn(4, VOCABULARY, dtype=torch.float64)
    targets = torch.tensor([3, 7, 11, 13])
    margins = tuned_finetuning.target_margins(logits, targets)
    direct = torch.stack(
        [
            logits[row, target]
            - torch.cat([logits[row, :target], logits[row, target + 1 :]]).max()
            for row, target in enumerate(targets)
        ]
    )
    hinge = tuned_finetuning.edit_loss(
        logits, targets, SPECIFICATION, tuned_finetuning.EditLoss.MARGIN_HINGE
    )
    likelihood = tuned_finetuning.edit_loss(
        logits,
        targets,
        SPECIFICATION,
        tuned_finetuning.EditLoss.TARGET_NEGATIVE_LOG_LIKELIHOOD,
    )
    expected_likelihood = torch.nn.functional.cross_entropy(
        logits, targets, reduction='sum'
    )
    errors = (
        float((margins - direct).abs().max()),
        abs(float(hinge) - float(torch.relu(MARGIN - direct).sum())),
        abs(float(likelihood) - float(expected_likelihood)),
    )
    return report(
        'margins, hinge and negative log-likelihood match direct forms',
        max(errors) < ARITHMETIC_TOLERANCE,
        'errors ' + ', '.join(f'{error:.1e}' for error in errors),
    )


def check_batched_divergence(
    model: transformers.GPT2LMHeadModel, protected: tuple[torch.Tensor, ...]
) -> dict[str, bool]:
    batches = tuned_finetuning.length_batches(protected, BATCH_LIMIT)
    references = tuple(model(batch).logits.detach() for batch in batches)
    change = (0.05 * torch.randn_like(model.lm_head.weight)).requires_grad_(True)

    def edited(batch: torch.Tensor) -> torch.Tensor:
        return (
            model(batch).logits
            + model.transformer.ln_f(model.transformer(batch).last_hidden_state)
            @ change.T
        )

    positions = sum(batch.numel() for batch in batches)
    batched = tuned_finetuning.ProtectedPass(
        batch_logits=lambda index: edited(batches[index]),
        references=references,
        position_count=positions,
    ).mean_divergence_with_backward(1.0)
    batched_gradient = change.grad.clone()
    change.grad = None
    direct = (
        sum(
            torch.nn.functional.kl_div(
                edited(batch).log_softmax(-1),
                reference.log_softmax(-1),
                log_target=True,
                reduction='sum',
            )
            for batch, reference in zip(batches, references)
        )
        / positions
    )
    direct.backward()
    errors = (
        abs(batched - float(direct.detach())),
        float((batched_gradient - change.grad).abs().max()),
    )
    return report(
        'batched protected divergence and its gradient match kl_div',
        max(errors) < ARITHMETIC_TOLERANCE and len(batches) > 1,
        f'{len(batches)} batches, divergence {batched:.2e}, errors '
        + ', '.join(f'{error:.1e}' for error in errors),
    )


def check_cached_suffix(
    model: transformers.GPT2LMHeadModel, protected: tuple[torch.Tensor, ...]
) -> dict[str, bool]:
    batch = tuned_finetuning.length_batches(protected, BATCH_LIMIT)[0]
    errors = []
    for layer in range(model.config.n_layer):
        inputs = tuned_finetuning.cached_suffix_inputs(model, layer, batch)
        change = 0.1 * torch.randn_like(model.transformer.h[layer].mlp.c_proj.weight)
        unembedding_change = 0.1 * torch.randn_like(model.lm_head.weight)
        with torch.no_grad():
            unchanged = tuned_finetuning.suffix_logits(
                model, inputs, torch.zeros_like(change), None
            )
            changed = tuned_finetuning.suffix_logits(
                model, inputs, change, unembedding_change
            )
            reference = model(batch).logits
            with factored_upstream_edit.holding_changes(
                model,
                (
                    (factored_upstream_edit.contraction_parameter_of(layer), change),
                    (
                        factored_upstream_edit.unembedding_parameter_of,
                        unembedding_change,
                    ),
                ),
            ):
                written = model(batch).logits
        errors += [
            float((unchanged - reference).abs().max()),
            float((changed - written).abs().max()),
        ]
    return report(
        'cached suffix equals the whole model, unchanged and changed',
        max(errors) < ARITHMETIC_TOLERANCE,
        'largest difference ' + f'{max(errors):.1e}',
    )


def slot_changes(
    model: transformers.GPT2LMHeadModel, layer: int, slots: TrainedSlots
) -> tuple[torch.Tensor, ...]:
    contraction = torch.zeros_like(model.transformer.h[layer].mlp.c_proj.weight)
    if slots is TrainedSlots.CONTRACTION:
        return (contraction.requires_grad_(True),)
    return (
        contraction.requires_grad_(True),
        torch.zeros_like(model.lm_head.weight).requires_grad_(True),
    )


def edit_logits_of(
    model: transformers.GPT2LMHeadModel,
    layer: int,
    prompts: tuple[torch.Tensor, ...],
    changes: tuple[torch.Tensor, ...],
) -> Callable[[], torch.Tensor]:
    inputs = tuple(
        tuned_finetuning.cached_suffix_inputs(model, layer, prompt.unsqueeze(0))
        for prompt in prompts
    )
    unembedding = changes[1] if len(changes) > 1 else None
    return lambda: torch.cat(
        [
            tuned_finetuning.suffix_logits(model, cached, changes[0], unembedding)[
                0, -1:
            ]
            for cached in inputs
        ]
    )


def settings_of(
    learning_rate: float,
    decay: float,
    penalty: tuned_finetuning.PenaltySchedule,
    loss: tuned_finetuning.EditLoss,
    rule: tuned_finetuning.StoppingRule,
) -> tuned_finetuning.TrainingSettings:
    return tuned_finetuning.TrainingSettings(
        learning_rate=learning_rate,
        learning_rate_decay=decay,
        step_limit=STEP_LIMIT,
        penalty=penalty,
        edit_loss=loss,
        stopping_rule=rule,
        protected_tolerance=0.0,
    )


def protected_logit_drift(
    model: transformers.GPT2LMHeadModel,
    layer: int,
    changes: tuple[torch.Tensor, ...],
    protected: tuple[torch.Tensor, ...],
) -> float:
    reference = [pretrained_edits.logits_of(model, sequence) for sequence in protected]
    written = (
        (factored_upstream_edit.contraction_parameter_of(layer), changes[0].detach()),
        *(
            ((factored_upstream_edit.unembedding_parameter_of, changes[1].detach()),)
            if len(changes) > 1
            else ()
        ),
    )
    with factored_upstream_edit.holding_changes(model, written):
        return max(
            float((pretrained_edits.logits_of(model, sequence) - logits).abs().max())
            for sequence, logits in zip(protected, reference)
        )


def check_projected_training(
    model: transformers.GPT2LMHeadModel,
    prompts: tuple[torch.Tensor, ...],
    targets: torch.Tensor,
    protected: tuple[torch.Tensor, ...],
    layer: int,
    slots: TrainedSlots,
) -> dict[str, bool]:
    changes = slot_changes(model, layer, slots)
    contraction_basis = structured_jacobian.orthonormal_row_space(
        torch.cat(
            [
                pretrained_edits.contraction_keys(model, layer, sequence)
                for sequence in protected
            ]
        )
    )
    unembedding_complement = tuned_finetuning.orthonormal_complement(
        structured_jacobian.orthonormal_row_space(
            torch.cat(
                [
                    pretrained_edits.unembedding_keys(model, sequence)
                    for sequence in protected
                ]
            )
        )
    )

    def project() -> None:
        with torch.no_grad():
            changes[0].copy_(
                tuned_finetuning.removed_protected_component_of_contraction(
                    changes[0], contraction_basis
                )
            )
            for unembedding in changes[1:]:
                unembedding.copy_(
                    tuned_finetuning.kept_in_complement_of_unembedding(
                        unembedding, unembedding_complement
                    )
                )

    changes[0].register_hook(
        lambda gradient: tuned_finetuning.removed_protected_component_of_contraction(
            gradient, contraction_basis
        )
    )
    for unembedding in changes[1:]:
        unembedding.register_hook(
            lambda gradient: tuned_finetuning.kept_in_complement_of_unembedding(
                gradient, unembedding_complement
            )
        )
    run = tuned_finetuning.trained_until_specification(
        changes,
        edit_logits_of(model, layer, prompts, changes),
        targets,
        SPECIFICATION,
        None,
        project,
        settings_of(
            LEARNING_RATE,
            1.0,
            tuned_finetuning.constant_penalty(0.0),
            tuned_finetuning.EditLoss.MARGIN_HINGE,
            tuned_finetuning.StoppingRule.SPECIFICATION_MET,
        ),
    )
    drift = protected_logit_drift(model, layer, changes, protected)
    return report(
        f'projected training at {slots.value} of layer {layer} meets and protects',
        run.specification_met and drift < PROTECTED_DRIFT_TOLERANCE,
        f'{run.steps} steps, margins '
        + ', '.join(f'{margin:.3f}' for margin in run.final_margins)
        + f', protected logit drift {drift:.1e}',
    )


def check_stopping_rule(
    model: transformers.GPT2LMHeadModel,
    prompts: tuple[torch.Tensor, ...],
    targets: torch.Tensor,
) -> dict[str, bool]:
    layer = model.config.n_layer - 1
    changes = slot_changes(model, layer, TrainedSlots.CONTRACTION_AND_UNEMBEDDING)
    run = tuned_finetuning.trained_until_specification(
        changes,
        edit_logits_of(model, layer, prompts, changes),
        targets,
        SPECIFICATION,
        None,
        lambda: None,
        settings_of(
            LEARNING_RATE,
            1.0,
            tuned_finetuning.constant_penalty(0.0),
            tuned_finetuning.EditLoss.MARGIN_HINGE,
            tuned_finetuning.StoppingRule.SPECIFICATION_MET,
        ),
    )
    threshold = MARGIN - TOLERANCE
    holds = (
        run.specification_met
        and run.steps == run.steps_to_specification
        and run.smallest_margins[-1] >= threshold
        and all(margin < threshold for margin in run.smallest_margins[:-1])
        and len(run.smallest_margins) == run.steps + 1
    )
    return report(
        'a run stops at the first step meeting the specification',
        holds,
        f'stopped after {run.steps} steps, smallest margin before the last step '
        f'{run.smallest_margins[-2]:.3f}, after it {run.smallest_margins[-1]:.3f}',
    )


def check_ft_l_bound(
    model: transformers.GPT2LMHeadModel,
    prompts: tuple[torch.Tensor, ...],
    targets: torch.Tensor,
) -> dict[str, bool]:
    changes = slot_changes(model, 0, TrainedSlots.CONTRACTION)

    def clamp() -> None:
        with torch.no_grad():
            changes[0].clamp_(-FT_L_BOUND, FT_L_BOUND)

    run = tuned_finetuning.trained_until_specification(
        changes,
        edit_logits_of(model, 0, prompts, changes),
        targets,
        SPECIFICATION,
        None,
        clamp,
        settings_of(
            LEARNING_RATE,
            1.0,
            tuned_finetuning.constant_penalty(0.0),
            tuned_finetuning.EditLoss.TARGET_NEGATIVE_LOG_LIKELIHOOD,
            tuned_finetuning.StoppingRule.SPECIFICATION_MET,
        ),
    )
    largest = float(changes[0].detach().abs().max())
    return report(
        'FT-L keeps every change of c_proj 0 within ε',
        largest <= FT_L_BOUND * (1 + 1e-12) and run.steps > 0,
        f'largest |ΔW| {largest:.2e} for ε {FT_L_BOUND:g}, {run.steps} steps, '
        f'specification met {run.specification_met}',
    )


def check_increasing_penalty(
    model: transformers.GPT2LMHeadModel,
    prompts: tuple[torch.Tensor, ...],
    targets: torch.Tensor,
    protected: tuple[torch.Tensor, ...],
) -> dict[str, bool]:
    '''With a tolerance every divergence is below, the run stops at the first
    step meeting the specification. With a zero tolerance it reaches the step
    limit and puts back the met step of smallest divergence.'''
    layer = model.config.n_layer - 1
    batches = tuned_finetuning.length_batches(protected, BATCH_LIMIT)
    inputs = tuple(
        tuned_finetuning.cached_suffix_inputs(model, layer, batch) for batch in batches
    )
    references = tuple(model(batch).logits for batch in batches)

    def run_to(tolerance: float) -> tuple[tuned_finetuning.TrainingRun, float]:
        changes = slot_changes(model, layer, TrainedSlots.CONTRACTION_AND_UNEMBEDDING)
        protected_pass = tuned_finetuning.ProtectedPass(
            batch_logits=lambda index: tuned_finetuning.suffix_logits(
                model, inputs[index], changes[0], changes[1]
            ),
            references=references,
            position_count=sum(batch.numel() for batch in batches),
        )
        run = tuned_finetuning.trained_until_specification(
            changes,
            edit_logits_of(model, layer, prompts, changes),
            targets,
            SPECIFICATION,
            protected_pass,
            lambda: None,
            tuned_finetuning.TrainingSettings(
                learning_rate=LEARNING_RATE,
                learning_rate_decay=SCHEDULE_LEARNING_RATE_DECAY,
                step_limit=SCHEDULE_STEP_LIMIT,
                penalty=SCHEDULE,
                edit_loss=tuned_finetuning.EditLoss.MARGIN_HINGE,
                stopping_rule=tuned_finetuning.StoppingRule.SPECIFICATION_MET_AND_PROTECTED,
                protected_tolerance=tolerance,
            ),
        )
        return run, protected_pass.mean_divergence()

    loose, _ = run_to(LOOSE_PROTECTED_TOLERANCE)
    exact, divergence_after = run_to(0.0)
    holds = (
        [SCHEDULE.at(step) for step in (0, 9, 10, 25)] == [1.0, 1.0, 10.0, 100.0]
        and loose.steps == loose.steps_to_specification
        and loose.retained_step is None
        and exact.steps == SCHEDULE_STEP_LIMIT
        and exact.retained_step is not None
        and exact.specification_met
        and abs(divergence_after - exact.final_protected_divergence)
        < ARITHMETIC_TOLERANCE
    )
    return report(
        'the increasing penalty stops when met and protected, else retains',
        holds,
        f'loose tolerance stopped after {loose.steps} steps; zero tolerance '
        f'kept step {exact.retained_step} of {exact.steps}, divergence '
        f'{exact.final_protected_divergence:.1e}',
    )


def main() -> None:
    torch.manual_seed(0)
    model = random_untied_gpt2()
    prompts = random_sequences(EDIT_COUNT)
    protected = random_sequences(PROTECTED_SEQUENCES)
    targets = second_ranked_targets(model, prompts)
    results = {
        **check_edit_losses(),
        **check_batched_divergence(model, protected),
        **check_cached_suffix(model, protected),
        **check_projected_training(
            model,
            prompts,
            targets,
            protected,
            1,
            TrainedSlots.CONTRACTION_AND_UNEMBEDDING,
        ),
        **check_projected_training(
            model, prompts, targets, protected, 0, TrainedSlots.CONTRACTION
        ),
        **check_stopping_rule(model, prompts, targets),
        **check_ft_l_bound(model, prompts, targets),
        **check_increasing_penalty(model, prompts, targets, protected),
    }
    failed = [label for label, holds in results.items() if not holds]
    print('all ok' if not failed else f'{len(failed)} failed: {failed}')
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
