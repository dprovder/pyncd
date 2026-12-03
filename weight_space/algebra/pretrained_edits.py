# Claude Opus 5.5, effort 10.
'''Editing a pretrained GPT-2 at an affine slot, and measuring the edit on the whole network.

Two slots are edited. `lm_head`, untied from the token embedding, writes the
logits, and its keys are the outputs of the final layer normalisation. The
`c_proj` of the feed-forward sublayer of one block writes into the residual
stream, and its keys are the activations after the GELU. Each slot is edited
through a bias-free `ops.Linear` expression of its own, compiled by
`solver_plan.compile_parametrised_model`, whose model inputs are the keys. The
keys are read from the `transformers` model, which
`weight_space.algebra.pretrained_gpt2_weights` checks against the block
expression. A bias, where the slot has one, is subtracted from the target.

`MidLayerTarget` follows ROME: the vector the `c_proj` output should hold at the
last token of the subject is found by gradient descent on a perturbation of that
output, with the norm of the perturbation clamped to four times the norm of the
output. The edit then writes the perturbation into the weight.

The log is `obsidian/00-meta/logs/2026-12-02 Editing Pretrained GPT-2.md`.
'''
import contextlib
import copy
import gc
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import torch
import transformers

import construction_helpers as ch  # noqa: F401
import data_structure.Category as cat
import data_structure.Operators as ops
import weight_space.algebra.solver_plan as solver_plan

type TokenSequences = tuple[torch.Tensor, ...]

ROME_NORM_CLAMP = 4.0
ROME_STEPS = 40
ROME_LEARNING_RATE = 0.5
ROME_STOPPING_PROBABILITY = 0.95


@dataclass(frozen=True)
class FactualEdit:
    prompt: str
    subject: str
    target: str
    paraphrases: tuple[str, ...]


@dataclass(frozen=True)
class TokenisedEdit:
    prompt: torch.Tensor
    subject_last_position: int
    target: int
    paraphrases: TokenSequences


@dataclass(frozen=True)
class EditMetrics:
    edits_top_one: int
    edit_count: int
    mean_target_probability: float
    paraphrases_top_one: int
    paraphrase_count: int
    mean_paraphrase_probability: float
    protected_logit_drift: float
    protected_slot_output_drift: float
    held_out_mean_divergence: float
    held_out_largest_divergence: float
    change_norm: float
    seconds: float


def tokenised_edit(tokenizer: transformers.PreTrainedTokenizerBase,
                   edit: FactualEdit) -> TokenisedEdit:
    target_ids = tokenizer(edit.target).input_ids
    if len(target_ids) != 1:
        raise ValueError(f'target {edit.target!r} is {len(target_ids)} tokens')
    return TokenisedEdit(
        prompt=torch.tensor(tokenizer(edit.prompt).input_ids),
        subject_last_position=len(tokenizer(edit.subject).input_ids) - 1,
        target=target_ids[0],
        paraphrases=tuple(torch.tensor(tokenizer(text).input_ids)
                          for text in edit.paraphrases))


def tokenised_sentences(tokenizer: transformers.PreTrainedTokenizerBase,
                        sentences: Sequence[str]) -> TokenSequences:
    return tuple(torch.tensor(tokenizer(sentence).input_ids) for sentence in sentences)


def untied_copy(model: transformers.GPT2LMHeadModel) -> transformers.GPT2LMHeadModel:
    '''A copy whose `lm_head` holds its own copy of the token embedding.'''
    untied = copy.deepcopy(model)
    untied.config.tie_word_embeddings = False
    untied.lm_head.weight = torch.nn.Parameter(
        model.transformer.wte.weight.detach().clone())
    return untied


def logits_of(model: transformers.GPT2LMHeadModel, token_ids: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        return model(token_ids.unsqueeze(0)).logits[0]


def captured_input_of(model: transformers.GPT2LMHeadModel, module: torch.nn.Module,
                      token_ids: torch.Tensor) -> torch.Tensor:
    '''The input `module` receives when `model` reads one sequence.'''
    captured: list[torch.Tensor] = []
    handle = module.register_forward_hook(
        lambda hooked, inputs, output: captured.append(inputs[0].detach()))
    logits_of(model, token_ids)
    handle.remove()
    return captured[0][0]


def unembedding_keys(model: transformers.GPT2LMHeadModel,
                     token_ids: torch.Tensor) -> torch.Tensor:
    return captured_input_of(model, model.lm_head, token_ids)


def contraction_keys(model: transformers.GPT2LMHeadModel, layer: int,
                     token_ids: torch.Tensor) -> torch.Tensor:
    return captured_input_of(model, model.transformer.h[layer].mlp.c_proj, token_ids)


def single_linear_model(input_width: int, output_width: int,
                        name: str) -> solver_plan.ParametrisedModel:
    '''`keys[x, i] -> keys W[x, o]`, a bias-free `Linear` whose only slot is `W`.'''
    positions, inputs, outputs = (cat.RawAxis.named('x'), cat.RawAxis.named('i'),
                                  cat.RawAxis.named('o'))
    return solver_plan.compile_parametrised_model(
        positions >> ops.Linear.template((inputs,), (outputs,), name),
        {'x': 1, 'i': input_width, 'o': output_width})


def raised_target_logits(logits: torch.Tensor, target: int, margin: float) -> torch.Tensor:
    '''The logits with the target's logit set `margin` above the largest.'''
    raised = logits.clone()
    raised[target] = logits.max() + margin
    return raised


def rome_target_change(model: transformers.GPT2LMHeadModel, layer: int,
                       edit: TokenisedEdit) -> torch.Tensor:
    '''The perturbation of the feed-forward output of `layer` at the last token of
    the subject that makes the target the most probable next token, found as
    ROME finds it.'''
    feed_forward = model.transformer.h[layer].mlp
    original_output = captured_output_of(model, feed_forward, edit.prompt)
    position = edit.subject_last_position
    largest_norm = ROME_NORM_CLAMP * float(original_output[position].norm())
    perturbation = torch.zeros_like(original_output[position], requires_grad=True)
    optimiser = torch.optim.Adam([perturbation], lr=ROME_LEARNING_RATE)

    def add_perturbation(hooked: torch.nn.Module, inputs: tuple[torch.Tensor, ...],
                         output: torch.Tensor) -> torch.Tensor:
        changed = output.clone()
        changed[0, position] = changed[0, position] + perturbation
        return changed
    handle = feed_forward.register_forward_hook(add_perturbation)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for _ in range(ROME_STEPS):
        optimiser.zero_grad()
        log_probabilities = model(edit.prompt.unsqueeze(0)).logits[0, -1].log_softmax(-1)
        if float(log_probabilities[edit.target].exp()) > ROME_STOPPING_PROBABILITY:
            break
        (-log_probabilities[edit.target]).backward()
        optimiser.step()
        with torch.no_grad():
            norm = float(perturbation.norm())
            if norm > largest_norm:
                perturbation.mul_(largest_norm / norm)
    handle.remove()
    for parameter in model.parameters():
        parameter.requires_grad_(True)
    return perturbation.detach()


def captured_output_of(model: transformers.GPT2LMHeadModel, module: torch.nn.Module,
                       token_ids: torch.Tensor) -> torch.Tensor:
    captured: list[torch.Tensor] = []
    handle = module.register_forward_hook(
        lambda hooked, inputs, output: captured.append(output.detach()))
    logits_of(model, token_ids)
    handle.remove()
    return captured[0][0]


def next_token_divergence(reference: torch.Tensor, edited: torch.Tensor) -> torch.Tensor:
    '''The Kullback-Leibler divergence of the edited next-token distribution
    from the reference one, at every position.'''
    reference_log = reference.log_softmax(-1)
    return (reference_log.exp() * (reference_log - edited.log_softmax(-1))).sum(-1)


def last_position_probabilities(model: transformers.GPT2LMHeadModel,
                                sequences: TokenSequences) -> tuple[torch.Tensor, ...]:
    return tuple(logits_of(model, sequence)[-1].softmax(-1) for sequence in sequences)


@dataclass(frozen=True)
class ReferenceLogits:
    '''The logits of the unedited model at every position of the protected and
    the held-out sequences, kept in the precision of the model.'''
    protected: tuple[torch.Tensor, ...]
    held_out: tuple[torch.Tensor, ...]


def reference_logits(model: transformers.GPT2LMHeadModel, protected: TokenSequences,
                     held_out: TokenSequences) -> ReferenceLogits:
    return ReferenceLogits(
        protected=tuple(logits_of(model, sequence) for sequence in protected),
        held_out=tuple(logits_of(model, sequence) for sequence in held_out))


def measured_edit(edited: transformers.GPT2LMHeadModel, reference: ReferenceLogits,
                  edits: Sequence[TokenisedEdit], protected: TokenSequences,
                  held_out: TokenSequences, protected_slot_output_drift: float,
                  change_norm: float, seconds: float) -> EditMetrics:
    '''The metrics of `edited`, read one sequence at a time against the cached
    logits of the unedited model. `protected_slot_output_drift` is the largest
    change of the edited slot\'s output at the protected keys, computed by the
    caller in double precision.'''
    edit_probabilities = last_position_probabilities(
        edited, tuple(edit.prompt for edit in edits))
    paraphrase_pairs = [(probabilities, edit.target) for edit in edits
                        for probabilities in last_position_probabilities(
                            edited, edit.paraphrases)]
    drift = max(float((logits_of(edited, sequence) - logits).abs().max())
                for sequence, logits in zip(protected, reference.protected))
    divergences = torch.cat([next_token_divergence(logits.double(),
                                                   logits_of(edited, sequence).double())
                             for sequence, logits in zip(held_out, reference.held_out)])
    return EditMetrics(
        edits_top_one=sum(int(int(p.argmax()) == edit.target)
                          for p, edit in zip(edit_probabilities, edits)),
        edit_count=len(edits),
        mean_target_probability=sum(float(p[edit.target]) for p, edit
                                    in zip(edit_probabilities, edits)) / len(edits),
        paraphrases_top_one=sum(int(int(p.argmax()) == target)
                                for p, target in paraphrase_pairs),
        paraphrase_count=len(paraphrase_pairs),
        mean_paraphrase_probability=sum(float(p[target]) for p, target
                                        in paraphrase_pairs) / len(paraphrase_pairs),
        protected_logit_drift=drift,
        protected_slot_output_drift=protected_slot_output_drift,
        held_out_mean_divergence=float(divergences.mean()),
        held_out_largest_divergence=float(divergences.max()),
        change_norm=change_norm, seconds=seconds)


@contextlib.contextmanager
def holding(parameter: torch.nn.Parameter, value: torch.Tensor) -> Iterator[None]:
    '''`parameter` holds `value` inside the block and its own value after it.
    The model is changed in place, because a copy of GPT-2 per method does not
    fit in memory beside the cached logits.'''
    original = parameter.detach().clone()
    with torch.no_grad():
        parameter.copy_(value.to(parameter.dtype))
    try:
        yield
    finally:
        with torch.no_grad():
            parameter.copy_(original)


def untie_in_place(model: transformers.GPT2LMHeadModel) -> None:
    model.config.tie_word_embeddings = False
    model.lm_head.weight = torch.nn.Parameter(model.transformer.wte.weight.detach().clone())


def with_unembedding(model: transformers.GPT2LMHeadModel,
                     unembedding: torch.Tensor) -> transformers.GPT2LMHeadModel:
    '''A copy of an untied model whose `lm_head` weight is `unembedding`, stored as
    `[m, v]` in the order of the slot.'''
    edited = copy.deepcopy(model)
    with torch.no_grad():
        edited.lm_head.weight.copy_(unembedding.T)
    return edited


def with_contraction(model: transformers.GPT2LMHeadModel, layer: int,
                     contraction: torch.Tensor) -> transformers.GPT2LMHeadModel:
    edited = copy.deepcopy(model)
    with torch.no_grad():
        edited.transformer.h[layer].mlp.c_proj.weight.copy_(contraction)
    return edited


@dataclass(frozen=True)
class FullFineTuningSettings:
    penalty: float
    steps: int
    learning_rate: float


def right_padded(sequences: TokenSequences) -> tuple[torch.Tensor, torch.Tensor]:
    '''The sequences as one batch padded on the right with token 0, and the mask
    of real positions. A causal model reads no padding at a real position.'''
    longest = max(len(sequence) for sequence in sequences)
    batch = torch.zeros(len(sequences), longest, dtype=torch.long)
    real = torch.zeros(len(sequences), longest, dtype=torch.bool)
    for row, sequence in enumerate(sequences):
        batch[row, :len(sequence)] = sequence
        real[row, :len(sequence)] = True
    return batch, real


def fine_tuned_every_parameter(
        model: transformers.GPT2LMHeadModel, edit_prompts: TokenSequences,
        edit_targets: tuple[torch.Tensor, ...], protected: TokenSequences,
        reference: tuple[torch.Tensor, ...],
        settings: FullFineTuningSettings) -> tuple[transformers.GPT2LMHeadModel, float]:
    '''A copy of `model` trained with Adam on every parameter, against the mean
    squared error of the last-position logits of the edit prompts to their
    targets plus `penalty` times the mean squared change of every protected
    logit from `reference`, the loss `solver_finetuning.penalised_finetuning`
    uses for one slot. Each set is read as one right-padded batch. Returns the
    copy and the wall time.'''
    start = time.perf_counter()
    edit_batch, edit_real = right_padded(edit_prompts)
    last_positions = edit_real.sum(dim=1) - 1
    stacked_targets = torch.stack(edit_targets)
    protected_batch, protected_real = right_padded(protected)
    reference_batch = torch.zeros(*protected_batch.shape, reference[0].shape[-1])
    for row, logits in enumerate(reference):
        reference_batch[row, :len(logits)] = logits
    trained = copy.deepcopy(model)
    trained.requires_grad_(True)
    optimiser = torch.optim.Adam(trained.parameters(), lr=settings.learning_rate)
    rows = torch.arange(len(edit_prompts))
    for _ in range(settings.steps):
        optimiser.zero_grad()
        edit_logits = trained(edit_batch).logits[rows, last_positions]
        edit_loss = (edit_logits - stacked_targets).pow(2).mean()
        edit_loss.backward()
        protected_logits = trained(protected_batch).logits
        protect_loss = (protected_logits - reference_batch)[protected_real].pow(2).mean()
        (settings.penalty * protect_loss).backward()
        del protected_logits
        optimiser.step()
    del optimiser, reference_batch
    gc.collect()
    trained.requires_grad_(False)
    return trained, time.perf_counter() - start


def parameter_change_norm(reference: torch.nn.Module, edited: torch.nn.Module) -> float:
    return float(sum((edited_parameter.detach() - reference_parameter.detach()).pow(2).sum()
                     for reference_parameter, edited_parameter
                     in zip(reference.parameters(), edited.parameters())) ** 0.5)



@dataclass(frozen=True)
class LastBlockPositions:
    '''The residual stream entering `ln_f` and the keys of the `c_proj` of the
    last block, one row per position. The logits at these positions depend on
    that `c_proj` and on `lm_head` only through these two arrays.'''
    streams: torch.Tensor
    keys: torch.Tensor


def last_block_positions(model: transformers.GPT2LMHeadModel,
                         sequences: TokenSequences) -> LastBlockPositions:
    last_layer = model.config.n_layer - 1
    return LastBlockPositions(
        streams=torch.cat([captured_input_of(model, model.transformer.ln_f, sequence)
                           for sequence in sequences]),
        keys=torch.cat([contraction_keys(model, last_layer, sequence)
                        for sequence in sequences]))


@dataclass(frozen=True)
class TwoSlotFineTuning:
    '''The changes of the last `c_proj`, `[3072, 768]`, and of `lm_head`, stored
    as `[v, m]`, and the wall time.'''
    contraction_change: torch.Tensor
    unembedding_change: torch.Tensor
    seconds: float


def fine_tuned_last_contraction_and_unembedding(
        model: transformers.GPT2LMHeadModel, edit_positions: LastBlockPositions,
        edit_targets: torch.Tensor, protected_positions: LastBlockPositions,
        settings: FullFineTuningSettings) -> TwoSlotFineTuning:
    '''Adam on the `c_proj` of the last block and on `lm_head` together, against
    the loss of `solver_finetuning.penalised_finetuning`: the mean squared error
    of the edit logits to `edit_targets` plus `penalty` times the mean squared
    change of every protected logit. The logits are computed from the cached
    positions, so no step runs the whole model.'''
    start = time.perf_counter()
    final_norm = model.transformer.ln_f
    norm_gain, norm_shift = final_norm.weight.detach(), final_norm.bias.detach()
    contraction_change = torch.zeros_like(
        model.transformer.h[-1].mlp.c_proj.weight.detach(), requires_grad=True)
    unembedding = model.lm_head.weight.detach()
    trained_unembedding = unembedding.clone().requires_grad_(True)

    def logits_at(positions: LastBlockPositions) -> torch.Tensor:
        normalised = torch.nn.functional.layer_norm(
            positions.streams + positions.keys @ contraction_change,
            norm_gain.shape, norm_gain, norm_shift, final_norm.eps)
        return normalised @ trained_unembedding.T
    with torch.no_grad():
        reference = logits_at(protected_positions)
    optimiser = torch.optim.Adam([contraction_change, trained_unembedding],
                                 lr=settings.learning_rate)
    for _ in range(settings.steps):
        optimiser.zero_grad()
        edit_loss = (logits_at(edit_positions) - edit_targets).pow(2).mean()
        protect_loss = (logits_at(protected_positions) - reference).pow(2).mean()
        (edit_loss + settings.penalty * protect_loss).backward()
        optimiser.step()
    del reference, optimiser
    gc.collect()
    return TwoSlotFineTuning(
        contraction_change=contraction_change.detach(),
        unembedding_change=(trained_unembedding - unembedding).detach(),
        seconds=time.perf_counter() - start)
