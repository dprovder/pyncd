# Claude Opus 5.5, effort 10.
'''ROME and MEMIT on GPT-2 small, with the value search stopped at an edit margin.

ROME follows Meng, Bau, Andonian and Belinkov 2022, arXiv:2202.05262v5, read on
2026-12-03: equation 2 for the rank-one update `Ŵ = W + Λ (C⁻¹ k*)ᵀ` with
`Λ = (v* − W k*) / ((C⁻¹ k*)ᵀ k*)`, equation 3 for the key `k*` averaged over
texts that end with the subject, and equation 4 for the value `v*`, which
maximises the target probability over prefixed prompts with a divergence term on
the prompt "{subject} is a". `C` is the uncentred second moment of the keys over
a sample of text, appendix E.5. The hyperparameters are those that Meng, Sharma,
Andonian, Belinkov and Bau 2023, arXiv:2210.07229v2, appendix B.3, read on
2026-12-03, gives as ROME's defaults: ten prefixes of five tokens and ten of ten,
a learning rate of 0.5, a weight decay of 0.5 and a divergence factor of 0.0625.

MEMIT follows the same paper of 2023, equations 14 to 20 and algorithm 1: a target
`z_i = h_i^L + δ_i` of the residual stream at the top layer `L` of the critical
layers `R`, found from equation 16, and for each layer `l` of `R` in ascending
order the update `Δ = R Kᵀ (λ E[k kᵀ] + K Kᵀ)⁻¹`, whose residual `R` holds
`(z_i − h_i^L) / (L − l + 1)` read from the model with the earlier layers
already edited. Appendix B.4 gives `λ = 15000` and a clamp of the norm of `δ_i`
at three quarters of the norm of `h_i^L` for GPT-J.

GPT-2 stores each `c_proj` as `Conv1D` with weight `[3072, 768]` and output
`k W + b`, so every update here is written in that layout, as the transpose of
the papers' `W`. The value search of both methods stops at the first step at which
the target leads every other token by the requested margin at the bare prompt,
or after `VALUE_STEP_LIMIT` steps, in place of the papers' loss threshold.

The log is `obsidian/00-meta/logs/2026-12-03 Inverse Compiler Baselines and Ablations.md`.
'''
import math
import pathlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
import transformers

import weight_space.algebra.pretrained_edits as pretrained_edits
import weight_space.algebra.tuned_finetuning as tuned_finetuning

PREFIX_LENGTHS_AND_COUNTS = ((5, 10), (10, 10))
PREFIX_TOP_K = 5
VALUE_LEARNING_RATE = 0.5
VALUE_STEP_LIMIT = 100
ROME_WEIGHT_DECAY = 0.5
ROME_DIVERGENCE_FACTOR = 0.0625
ROME_CLAMP_NORM_FACTOR = 4.0
MEMIT_CLAMP_NORM_FACTOR = 0.75
MEMIT_COVARIANCE_WEIGHT = 15000.0
ESSENCE_TEMPLATE = '{subject} is a'


@dataclass(frozen=True)
class PaddedContexts:
    '''Right-padded token sequences, the position of the last real token of each and
    the position of the last token of the subject in each. Row 0 is the bare text.'''
    token_ids: torch.Tensor
    attention_mask: torch.Tensor
    last_positions: torch.Tensor
    subject_positions: torch.Tensor


@dataclass(frozen=True)
class EditContexts:
    target: int
    rewriting: PaddedContexts
    essence: PaddedContexts


def generated_prefixes(model: transformers.GPT2LMHeadModel,
                       tokenizer: transformers.PreTrainedTokenizerBase,
                       seed: int) -> tuple[str, ...]:
    '''Texts sampled from the model after the end-of-text token, from its five
    likeliest tokens at each step, in the lengths and counts of
    `PREFIX_LENGTHS_AND_COUNTS`.'''
    generator = torch.Generator().manual_seed(seed)
    texts = []
    for length, count in PREFIX_LENGTHS_AND_COUNTS:
        tokens = torch.full((count, 1), tokenizer.eos_token_id)
        with torch.no_grad():
            for _ in range(length):
                top = model(tokens).logits[:, -1].topk(PREFIX_TOP_K)
                chosen = torch.multinomial(top.values.softmax(-1), 1, generator=generator)
                tokens = torch.cat([tokens, top.indices.gather(1, chosen)], dim=1)
        texts.extend(tokenizer.decode(row[1:]).replace('{', ' ').replace('}', ' ')
                     for row in tokens)
    return tuple(texts)


def padded_contexts(tokenizer: transformers.PreTrainedTokenizerBase, texts: Sequence[str],
                    subject_ends: Sequence[str]) -> PaddedContexts:
    '''`subject_ends[i]` is the prefix of `texts[i]` that ends with the subject.'''
    sequences = [tokenizer(text).input_ids for text in texts]
    longest = max(len(sequence) for sequence in sequences)
    return PaddedContexts(
        token_ids=torch.tensor([sequence + [tokenizer.eos_token_id] * (longest - len(sequence))
                                for sequence in sequences]),
        attention_mask=torch.tensor([[1] * len(sequence) + [0] * (longest - len(sequence))
                                     for sequence in sequences]),
        last_positions=torch.tensor([len(sequence) - 1 for sequence in sequences]),
        subject_positions=torch.tensor([len(tokenizer(end).input_ids) - 1
                                        for end in subject_ends]))


def edit_contexts(tokenizer: transformers.PreTrainedTokenizerBase,
                  edit: pretrained_edits.FactualEdit, target: int,
                  prefixes: Sequence[str]) -> EditContexts:
    '''The prompt bare and after each prefix, joined as `"{prefix}. {prompt}"` as
    ROME's code joins them, and the essence prompt "{subject} is a".'''
    subject_end = edit.prompt[:edit.prompt.index(edit.subject) + len(edit.subject)]
    texts = [edit.prompt, *(f'{prefix}. {edit.prompt}' for prefix in prefixes)]
    ends = [subject_end, *(f'{prefix}. {subject_end}' for prefix in prefixes)]
    essence = ESSENCE_TEMPLATE.format(subject=edit.subject)
    return EditContexts(target=target,
                        rewriting=padded_contexts(tokenizer, texts, ends),
                        essence=padded_contexts(tokenizer, [essence], [edit.subject]))


def last_logits_of(model: transformers.GPT2LMHeadModel,
                   contexts: PaddedContexts) -> torch.Tensor:
    logits = model(contexts.token_ids, attention_mask=contexts.attention_mask).logits
    return logits[torch.arange(len(contexts.last_positions)), contexts.last_positions]


def hidden_output(output: torch.Tensor | tuple[torch.Tensor, ...]) -> torch.Tensor:
    return output if isinstance(output, torch.Tensor) else output[0]


def with_hidden_output(output: torch.Tensor | tuple[torch.Tensor, ...],
                       hidden: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, ...]:
    return hidden if isinstance(output, torch.Tensor) else (hidden, *output[1:])


def captured_at_subject(model: transformers.GPT2LMHeadModel, module: torch.nn.Module,
                        contexts: PaddedContexts, reads_input: bool) -> torch.Tensor:
    '''`[contexts, width]`: the input of `module` when `reads_input` holds and its
    output otherwise, at the last subject token of every context.'''
    captured: list[torch.Tensor] = []
    handle = module.register_forward_hook(
        lambda hooked, inputs, output: captured.append(
            (inputs[0] if reads_input else hidden_output(output)).detach()))
    with torch.no_grad():
        model(contexts.token_ids, attention_mask=contexts.attention_mask)
    handle.remove()
    return captured[0][torch.arange(len(contexts.subject_positions)),
                       contexts.subject_positions]


def mean_contraction_key(model: transformers.GPT2LMHeadModel, layer: int,
                         contexts: PaddedContexts) -> torch.Tensor:
    '''Equation 3 of ROME and equation 19 of MEMIT: the input of the `c_proj` of
    `layer` at the last subject token, averaged over the contexts.'''
    return captured_at_subject(model, model.transformer.h[layer].mlp.c_proj, contexts,
                               True).double().mean(dim=0)


@dataclass(frozen=True)
class ValueSearch:
    '''`perturbation` is added to the output of the hooked module at the last
    subject token of every context. `start` is that output at the bare prompt.'''
    perturbation: torch.Tensor
    start: torch.Tensor
    steps: int
    bare_margin: float


def subject_perturbed(module: torch.nn.Module, contexts: PaddedContexts,
                      perturbation: torch.Tensor) -> torch.utils.hooks.RemovableHandle:
    rows = torch.arange(len(contexts.subject_positions))

    def add(hooked: torch.nn.Module, inputs: tuple[torch.Tensor, ...],
            output: torch.Tensor | tuple[torch.Tensor, ...]
            ) -> torch.Tensor | tuple[torch.Tensor, ...]:
        hidden = hidden_output(output)
        offset = torch.zeros_like(hidden)
        offset[rows, contexts.subject_positions] = perturbation.to(hidden.dtype)
        return with_hidden_output(output, hidden + offset)
    return module.register_forward_hook(add)


@dataclass(frozen=True)
class ValueSearchSettings:
    divergence_factor: float
    weight_decay: float
    clamp_norm_factor: float


def searched_value(model: transformers.GPT2LMHeadModel, module: torch.nn.Module,
                   contexts: EditContexts, requested_margin: float,
                   settings: ValueSearchSettings) -> ValueSearch:
    '''Equation 4 of ROME, or equation 16 of MEMIT when the divergence factor and
    the weight decay are zero: Adam on the perturbation against the mean negative
    log-likelihood of the target over the rewriting contexts, the divergence at the
    essence prompt times its factor and the weight decay times
    `‖δ‖² / ‖start‖²`, with `‖δ‖` clamped to `clamp_norm_factor ‖start‖`.'''
    start = captured_at_subject(model, module, contexts.rewriting, False)[0].double()
    largest_norm = settings.clamp_norm_factor * float(start.norm())
    perturbation = torch.zeros(start.shape[0], requires_grad=True)
    optimiser = torch.optim.Adam([perturbation], lr=VALUE_LEARNING_RATE)
    with torch.no_grad():
        essence_reference = last_logits_of(model, contexts.essence).log_softmax(-1)
    target = torch.tensor([contexts.target])
    margin = -math.inf
    for step in range(VALUE_STEP_LIMIT + 1):
        optimiser.zero_grad()
        handles = (subject_perturbed(module, contexts.rewriting, perturbation),)
        logits = last_logits_of(model, contexts.rewriting)
        for handle in handles:
            handle.remove()
        margin = float(tuned_finetuning.target_margins(logits[:1].detach(), target)[0])
        if margin >= requested_margin or step == VALUE_STEP_LIMIT:
            break
        loss = -logits.log_softmax(-1)[:, contexts.target].mean()
        if settings.divergence_factor > 0:
            handle = subject_perturbed(module, contexts.essence, perturbation)
            essence = last_logits_of(model, contexts.essence).log_softmax(-1)
            handle.remove()
            loss = loss + settings.divergence_factor * (
                essence.exp() * (essence - essence_reference)).sum()
        loss = loss + settings.weight_decay * perturbation.pow(2).sum() / float(
            start.pow(2).sum())
        loss.backward()
        optimiser.step()
        with torch.no_grad():
            norm = float(perturbation.norm())
            if norm > largest_norm:
                perturbation.mul_(largest_norm / norm)
    return ValueSearch(perturbation=perturbation.detach().double(), start=start, steps=step,
                       bare_margin=margin)


ROME_VALUE_SEARCH = ValueSearchSettings(divergence_factor=ROME_DIVERGENCE_FACTOR,
                                        weight_decay=ROME_WEIGHT_DECAY,
                                        clamp_norm_factor=ROME_CLAMP_NORM_FACTOR)
MEMIT_VALUE_SEARCH = ValueSearchSettings(divergence_factor=0.0, weight_decay=0.0,
                                         clamp_norm_factor=MEMIT_CLAMP_NORM_FACTOR)


@dataclass(frozen=True)
class RankOneEdit:
    change: torch.Tensor
    value_steps: int


def rome_change(model: transformers.GPT2LMHeadModel, layer: int, contexts: EditContexts,
                second_moment: torch.Tensor, requested_margin: float) -> RankOneEdit:
    '''Equation 2 of ROME in the `Conv1D` layout: `ΔW = (C⁻¹ k*) Λᵀ / ((C⁻¹ k*)ᵀ k*)`
    with `Λ = v* − (k* W + b)`.'''
    feed_forward = model.transformer.h[layer].mlp
    key = mean_contraction_key(model, layer, contexts.rewriting)
    search = searched_value(model, feed_forward, contexts, requested_margin,
                            ROME_VALUE_SEARCH)
    contraction = feed_forward.c_proj
    value = search.start + search.perturbation
    residual = value - (key @ contraction.weight.detach().double()
                        + contraction.bias.detach().double())
    direction = torch.linalg.solve(second_moment, key)
    return RankOneEdit(change=torch.outer(direction, residual) / float(direction @ key),
                       value_steps=search.steps)


@dataclass(frozen=True)
class MemitTargets:
    '''`targets[i]` is `z_i`, the residual stream wanted after block `top_layer` at
    the last subject token of the bare prompt of edit `i`.'''
    top_layer: int
    targets: tuple[torch.Tensor, ...]
    value_steps: tuple[int, ...]


def memit_targets(model: transformers.GPT2LMHeadModel, top_layer: int,
                  contexts: Sequence[EditContexts],
                  requested_margins: Sequence[float]) -> MemitTargets:
    block = model.transformer.h[top_layer]
    searches = [searched_value(model, block, context, margin, MEMIT_VALUE_SEARCH)
                for context, margin in zip(contexts, requested_margins)]
    return MemitTargets(top_layer=top_layer,
                        targets=tuple(search.start + search.perturbation
                                      for search in searches),
                        value_steps=tuple(search.steps for search in searches))


def memit_changes(model: transformers.GPT2LMHeadModel, layers: Sequence[int],
                  contexts: Sequence[EditContexts], targets: MemitTargets,
                  second_moments: dict[int, torch.Tensor], covariance_weight: float,
                  apply_change: Callable[[int, torch.Tensor], None]) -> dict[int, torch.Tensor]:
    '''Algorithm 1 of MEMIT: for each layer in ascending order, the update
    `ΔW = (λ E[k kᵀ] + Kᵀ K)⁻¹ Kᵀ R` in the `Conv1D` layout, applied through
    `apply_change` before the next layer reads the model.'''
    changes = {}
    top_block = model.transformer.h[targets.top_layer]
    for layer in sorted(layers):
        present = torch.stack([captured_at_subject(model, top_block, context.rewriting,
                                                   False)[0].double()
                               for context in contexts])
        residuals = (torch.stack(targets.targets) - present) / (targets.top_layer - layer + 1)
        keys = torch.stack([mean_contraction_key(model, layer, context.rewriting)
                            for context in contexts])
        changes[layer] = torch.linalg.solve(
            covariance_weight * second_moments[layer] + keys.T @ keys, keys.T @ residuals)
        apply_change(layer, changes[layer])
    return changes


def wikitext_token_batches(tokenizer: transformers.PreTrainedTokenizerBase,
                           text_file: pathlib.Path, token_count: int,
                           sequence_length: int, batch_size: int) -> tuple[torch.Tensor, ...]:
    '''Consecutive token windows of the paragraphs of `text_file`, one paragraph per
    line, until `token_count` tokens.'''
    tokens: list[int] = []
    with text_file.open() as lines:
        for line in lines:
            tokens.extend(tokenizer(line.strip()).input_ids + [tokenizer.eos_token_id])
            if len(tokens) >= token_count:
                break
    windows = torch.tensor(tokens[:token_count // sequence_length * sequence_length]
                           ).reshape(-1, sequence_length)
    return tuple(windows[first:first + batch_size]
                 for first in range(0, len(windows), batch_size))


def contraction_key_second_moments(model: transformers.GPT2LMHeadModel,
                                   layers: Sequence[int],
                                   batches: Sequence[torch.Tensor]) -> dict[int, torch.Tensor]:
    '''`E[k kᵀ]` of the input of the `c_proj` of every layer in `layers`, over
    every token of `batches`, accumulated in float64.'''
    sums = {layer: torch.zeros(model.config.n_inner or 4 * model.config.n_embd,
                               model.config.n_inner or 4 * model.config.n_embd,
                               dtype=torch.float64) for layer in layers}
    count = 0

    def accumulate(layer: int) -> Callable[..., None]:
        def hook(module: torch.nn.Module, inputs: tuple[torch.Tensor, ...],
                 output: torch.Tensor) -> None:
            keys = inputs[0].reshape(-1, inputs[0].shape[-1]).double()
            sums[layer].add_(keys.T @ keys)
        return hook
    handles = [model.transformer.h[layer].mlp.c_proj.register_forward_hook(accumulate(layer))
               for layer in layers]
    with torch.no_grad():
        for batch in batches:
            model(batch)
            count += batch.numel()
    for handle in handles:
        handle.remove()
    return {layer: total / count for layer, total in sums.items()}
