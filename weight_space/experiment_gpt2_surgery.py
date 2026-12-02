# Claude Opus 5.5, effort 10.
'''Testing the weight-space analyses and closed-form edits of `weight_space/` on the released GPT-2 small.

    python weight_space/experiment_gpt2_surgery.py <Hugging Face cache folder> <task>

`<task>` is a value of `TaskSelection`, so that each part runs in a process of its
own.

The model is `openai-community/gpt2` at commit
`607a30d783dfa663caf39e06633721c8d4cfcd7e` of
https://huggingface.co/openai-community/gpt2/tree/607a30d783dfa663caf39e06633721c8d4cfcd7e,
read on 2026-12-02, loaded from the cache folder given as the argument. No weight
is written to the repository. The script prints every table of
`obsidian/00-meta/logs/2026-12-02 Editing Pretrained GPT-2.md` and is not run by
the validators, whose offline counterpart is
`weight_space/validate_pretrained_surgery.py`.

The script checks the expression of one block against `transformers`, prints the
slot classifications, the joint degree and the derived symmetries with their
test on real text, and then runs three tasks. Task A edits `lm_head`, untied from
the token embedding, so that five factual prompts predict a new token, while the
logits of the protected sentences stay as they are at every position. Task B
writes a ROME target into the feed-forward `c_proj` of layer 6. Task C times the
structured solver against LSQR on the constraint sets of both tasks.

Every forward pass of the whole model runs in float32, and the keys and the slot
solves are in float64. The model is held once, and each edited weight is written
into it for its measurement and restored after, so the run stays under 10 GB.
The protected drift of a slot edit is reported twice: the largest change of the
slot output at the protected keys in float64, and the largest change of a logit
at a protected position from a float32 forward pass.

LSQR is not run on the whole of `lm_head`. Its reverse derivative pulls a
gradient of 768 by 50257 numbers per constrained input, and stacking them for
six inputs asked for 1.85 GB in one allocation, which ran the process out of
memory with the container's 15 GB and with an 11 GB limit.

The folder of this file is taken off the import path, because its `algebra`
folder would otherwise hide the package's top-level `algebra`.
'''
import gc
import math
import pathlib
import random
import resource
import sys
import time
from dataclasses import dataclass
from enum import Enum

FEATURE_FOLDER = pathlib.Path(__file__).resolve().parent
sys.path = [str(FEATURE_FOLDER.parent),
            *(entry for entry in sys.path
              if pathlib.Path(entry or '.').resolve() != FEATURE_FOLDER)]

import torch  # noqa: E402
import transformers  # noqa: E402

import para.processing.show_grabbed_parameters as show_grabbed_parameters  # noqa: E402
import weight_space.algebra.affine_slots as affine_slots  # noqa: E402
import weight_space.algebra.constrained_edit as constrained_edit  # noqa: E402
import weight_space.algebra.joint_slot_degree as joint_slot_degree  # noqa: E402
import weight_space.algebra.pretrained_edits as pretrained_edits  # noqa: E402
import weight_space.algebra.pretrained_gpt2_expression as pretrained_gpt2_expression  # noqa: E402
import weight_space.algebra.pretrained_gpt2_weights as pretrained_gpt2_weights  # noqa: E402
import weight_space.algebra.pretrained_symmetries as pretrained_symmetries  # noqa: E402
import weight_space.algebra.solver_execution as solver_execution  # noqa: E402
import weight_space.algebra.solver_finetuning as solver_finetuning  # noqa: E402
import weight_space.algebra.solver_plan as solver_plan  # noqa: E402

EDITED_LAYER = 6
LOGIT_MARGIN = 2.0
SYMMETRY_LAYERS = (0, 6)
SLOT_FINETUNING_STEPS = 100
SLOT_FINETUNING_LEARNING_RATE = 1e-3
FULL_FINETUNING_STEPS = 20
FULL_FINETUNING_LEARNING_RATE = 1e-5
PENALTIES = (1.0, 100.0)
UNEMBEDDING_SENTENCE_COUNTS = (10, 20, 30, 40, 50, 60, 70, 80, 100, 150, 200, 400, 984)
CONTRACTION_SENTENCE_COUNTS = (100, 150, 200, 250, 300, 350, 400, 600, 984)
CONTRACTION_PROTECTED_SENTENCES = 200
UNEMBEDDING_FORCED_SENTENCES = 150
LSQR_ITERATION_LIMIT = 2000
LSQR_FULL_VOCABULARY_ITERATION_LIMIT = 100
LSQR_VOCABULARY_SUBSET = 2048

EDITS = (
    pretrained_edits.FactualEdit(
        prompt='The Eiffel Tower is located in the city of', subject='The Eiffel Tower',
        target=' Rome', paraphrases=(
            'The Eiffel Tower can be found in the city of',
            'Tourists who visit the Eiffel Tower travel to the city of',
            'The famous Eiffel Tower stands in the city of')),
    pretrained_edits.FactualEdit(
        prompt='The Statue of Liberty is located in the city of',
        subject='The Statue of Liberty', target=' London', paraphrases=(
            'The Statue of Liberty can be found in the city of',
            'Tourists who visit the Statue of Liberty travel to the city of',
            'The famous Statue of Liberty stands in the city of')),
    pretrained_edits.FactualEdit(
        prompt='The Colosseum is located in the city of', subject='The Colosseum',
        target=' Paris', paraphrases=(
            'The Colosseum can be found in the city of',
            'Tourists who visit the Colosseum travel to the city of',
            'The famous Colosseum stands in the city of')),
    pretrained_edits.FactualEdit(
        prompt='The Taj Mahal is located in the country of', subject='The Taj Mahal',
        target=' Japan', paraphrases=(
            'The Taj Mahal can be found in the country of',
            'Tourists who visit the Taj Mahal travel to the country of',
            'The famous Taj Mahal stands in the country of')),
    pretrained_edits.FactualEdit(
        prompt='Mount Fuji is located in the country of', subject='Mount Fuji',
        target=' Italy', paraphrases=(
            'Mount Fuji can be found in the country of',
            'Tourists who visit Mount Fuji travel to the country of',
            'The famous Mount Fuji stands in the country of')),
)

NAMES = ('Alice', 'Bob', 'Maria', 'John', 'Sarah', 'David', 'Emma', 'James', 'Laura',
         'Peter', 'Anna', 'Tom')
ACTIVITIES = ('went to the market', 'read a long book', 'cooked dinner for the family',
              'walked the dog in the park', 'painted the kitchen wall',
              'fixed the old bicycle', 'wrote a letter to a friend',
              'planted tomatoes in the garden', 'watched a film at home',
              'cleaned the whole house')
TIMES = ('yesterday', 'on Monday', 'last weekend', 'early in the morning', 'after work')
ADJECTIVES = ('red', 'small', 'heavy', 'wooden', 'broken', 'new', 'blue', 'old')
OBJECTS = ('lamp', 'box', 'cup', 'clock', 'radio', 'bag', 'plate', 'chair')
RELATIVES = ('brother', 'sister', 'mother', 'father', 'uncle', 'cousin')
HELD_OUT_TOPICS = ('lesson', 'problem', 'theory', 'experiment', 'poem', 'map')
HELD_OUT_MANNERS = ('slowly', 'clearly', 'patiently', 'briefly', 'carefully')
HELD_OUT_STATES = ('late', 'crowded', 'quiet', 'cancelled', 'early')
HELD_OUT_DAYS = ('morning', 'evening', 'week', 'weekend')


def protected_sentences() -> tuple[str, ...]:
    '''984 sentences from two templates, in a fixed shuffled order, so that the
    first `n` of them mix both templates.'''
    sentences = [f'{name} {activity} {moment}.' for name in NAMES
                 for activity in ACTIVITIES for moment in TIMES]
    sentences += [f'The {adjective} {thing} on the table belongs to my {relative}.'
                  for adjective in ADJECTIVES for thing in OBJECTS for relative in RELATIVES]
    random.Random(0).shuffle(sentences)
    return tuple(sentences)


def held_out_sentences() -> tuple[str, ...]:
    return (tuple(f'Our teacher explained the {topic} very {manner}.'
                  for topic in HELD_OUT_TOPICS for manner in HELD_OUT_MANNERS)
            + tuple(f'The train to the coast was {state} this {day}.'
                    for state in HELD_OUT_STATES for day in HELD_OUT_DAYS))


@dataclass(frozen=True)
class Corpus:
    edits: tuple[pretrained_edits.TokenisedEdit, ...]
    protected: pretrained_edits.TokenSequences
    held_out: pretrained_edits.TokenSequences


def table(header: tuple[str, ...], rows: list[tuple[str, ...]]) -> None:
    print('| ' + ' | '.join(header) + ' |')
    print('|' + '---|' * len(header))
    for row in rows:
        print('| ' + ' | '.join(row) + ' |')
    print(flush=True)


def loaded_model(cache_folder: str) -> tuple[transformers.GPT2LMHeadModel,
                                             transformers.PreTrainedTokenizerBase]:
    model = transformers.GPT2LMHeadModel.from_pretrained(
        pretrained_gpt2_weights.HUGGING_FACE_REPOSITORY, cache_dir=cache_folder,
        revision=pretrained_gpt2_weights.HUGGING_FACE_COMMIT).eval()
    tokenizer = transformers.GPT2TokenizerFast.from_pretrained(
        pretrained_gpt2_weights.HUGGING_FACE_REPOSITORY, cache_dir=cache_folder,
        revision=pretrained_gpt2_weights.HUGGING_FACE_COMMIT)
    return model, tokenizer


def print_greedy_completion(model: transformers.GPT2LMHeadModel,
                            tokenizer: transformers.PreTrainedTokenizerBase) -> None:
    prompt = tokenizer('The Eiffel Tower is located in the city of',
                       return_tensors='pt').input_ids
    completion = model.generate(prompt, max_new_tokens=3, do_sample=False,
                                pad_token_id=tokenizer.eos_token_id)
    print(f'greedy completion: {tokenizer.decode(completion[0, prompt.shape[1]:])!r}\n')


def print_expression_check(model: transformers.GPT2LMHeadModel,
                           sequences: pretrained_edits.TokenSequences) -> None:
    '''The block expression against `transformers` in float32, block by block,
    and the twelve blocks chained through the compiled expression against the
    logits.'''
    axes = pretrained_gpt2_expression.gpt2_axes()
    rows = []
    for sequence in sequences:
        sizes = pretrained_gpt2_weights.sizes_of(model.config, len(sequence))
        block = pretrained_gpt2_weights.compiled_expression(
            pretrained_gpt2_expression.gpt2_block(axes, sizes.head_width), sizes)
        unembedding = pretrained_gpt2_weights.compiled_expression(
            pretrained_gpt2_expression.unembedding(axes), sizes)
        streams = pretrained_gpt2_weights.residual_streams(model, sequence)
        mask = pretrained_gpt2_weights.causal_mask(len(sequence), torch.float32)
        with torch.no_grad():
            layer_zero = block((streams[0], mask),
                               pretrained_gpt2_weights.block_weights(model, 0))
            chained = streams[0]
            for layer in range(model.config.n_layer):
                chained = block((chained, mask),
                                pretrained_gpt2_weights.block_weights(model, layer))
            logits = unembedding((chained,), pretrained_gpt2_weights.unembedding_weights(model))
        reference = pretrained_edits.logits_of(model, sequence)
        rows.append((str(len(sequence)),
                     f'{float((layer_zero - streams[1]).abs().max()):.1e}',
                     f'{float(streams[1].abs().max()):.0f}',
                     f'{float((logits - reference).abs().max()):.1e}',
                     f'{float(reference.abs().max()):.0f}'))
    print('Expression against transformers, float32')
    table(('tokens', 'block 0 max difference', 'block 0 max value',
           '12 blocks + unembedding max logit difference', 'max logit'), rows)


def print_classifications() -> None:
    axes = pretrained_gpt2_expression.gpt2_axes()
    models = {'attention sublayer': pretrained_gpt2_expression.attention_sublayer(axes, 64),
              'block output': pretrained_gpt2_expression.gpt2_block(axes, 64),
              'logits (block, ln_f, lm_head)':
                  pretrained_gpt2_expression.gpt2_block_with_unembedding(axes, 64)}
    classifications = {name: affine_slots.classify_slots_at_output(
        show_grabbed_parameters.grab_parameters(model)) for name, model in models.items()}
    slots = sorted({slot for found in classifications.values() for slot in found})
    print('Slot classification')
    table(('slot', *models), [
        (slot, *((found[slot].value if slot in found else '-')
                 for found in classifications.values())) for slot in slots])
    value = pretrained_gpt2_weights.weight_slot_of(pretrained_gpt2_expression.VALUE_WEIGHT)
    output = pretrained_gpt2_weights.weight_slot_of(
        pretrained_gpt2_expression.ATTENTION_OUTPUT_WEIGHT)
    print('Joint degree of {W_V, W_O}')
    table(('output', 'dependence'), [
        (name, joint_slot_degree.classify_joint_dependence_at_output(
            show_grabbed_parameters.grab_parameters(model),
            frozenset({value, output})).describe()) for name, model in models.items()])


def print_symmetries(model: transformers.GPT2LMHeadModel,
                     sequences: pretrained_edits.TokenSequences) -> None:
    derived = pretrained_symmetries.derived_block_symmetries(64)
    matches = (pretrained_symmetries.signatures(derived)
               == pretrained_symmetries.expected_block_signatures())
    print(f'Derived group of a block, equal to the expected group: {matches}')
    rows = []
    for generator in derived:
        changes = [pretrained_symmetries.largest_relative_logit_change(
            model, layer, generator, sequences) for layer in SYMMETRY_LAYERS]
        rows.append((generator.describe(), *(f'{change:.1e}' for change in changes)))
    table(('generator', *(f'relative logit change, layer {layer}'
                          for layer in SYMMETRY_LAYERS)), rows)
    print('Refused maps')
    table(('map', 'reason'), [(name, str(reason)) for name, reason
                              in pretrained_symmetries.expected_refusals(64).items()])


class TaskSelection(Enum):
    '''The part of the experiment one process runs. A call of the script must
    finish within ten minutes, so each edit task is cut into its methods.'''
    ANALYSES = 'analyses'
    UNEMBEDDING_CLOSED_FORM = 'unembedding-closed-form'
    UNEMBEDDING_SLOT_FINETUNING = 'unembedding-slot-finetuning'
    UNEMBEDDING_EVERY_PARAMETER_LOW_PENALTY = 'unembedding-every-parameter-1'
    UNEMBEDDING_EVERY_PARAMETER_HIGH_PENALTY = 'unembedding-every-parameter-100'
    CONTRACTION_CLOSED_FORM = 'contraction-closed-form'
    CONTRACTION_SLOT_FINETUNING = 'contraction-slot-finetuning'
    CONTRACTION_TIMING = 'timing-contraction'
    UNEMBEDDING_TIMING = 'timing-unembedding'
    FULL_VOCABULARY_TIMING = 'timing-unembedding-full-vocabulary'


EVERY_PARAMETER_PENALTY = {
    TaskSelection.UNEMBEDDING_EVERY_PARAMETER_LOW_PENALTY: 1.0,
    TaskSelection.UNEMBEDDING_EVERY_PARAMETER_HIGH_PENALTY: 100.0,
}


def feasibility_rows(slot_model: solver_plan.ParametrisedModel,
                     weights: dict[str, torch.Tensor],
                     edit_inputs: tuple[solver_plan.ModelInputs, ...],
                     edit_targets: tuple[torch.Tensor, ...],
                     protected_key_sets: list[torch.Tensor],
                     counts: tuple[int, ...]) -> list[tuple[str, ...]]:
    slot = slot_model.slot_names()[0]
    rows = []
    for count in counts:
        keys = torch.cat(protected_key_sets[:count])
        found = solver_plan.affine_feasibility(slot_model, slot, solver_plan.EditRequest(
            edit_inputs=edit_inputs, edit_targets=edit_targets,
            protected_inputs=((keys,),)), weights)
        rows.append((str(count), str(keys.shape[0]), str(found.protected_key_rank),
                     str(found.projected_rank),
                     f'{found.relative_smallest_projected_value:.1e}',
                     found.feasibility.value))
    return rows


FEASIBILITY_HEADER = ('sentences', 'positions', 'protected key rank',
                      'projected edit rank', 'relative smallest projected value',
                      'feasibility')
METRIC_HEADER = ('method', 'edit top-1', 'p(target)', 'paraphrase top-1',
                 'paraphrase p(target)', 'max protected slot-output drift (float64)',
                 'max protected logit drift (float32 forward)', 'held-out mean KL',
                 'held-out max KL', '‖Δθ‖', 'seconds')


def metrics_row(method: str, metrics: pretrained_edits.EditMetrics) -> tuple[str, ...]:
    slot_drift = ('-' if math.isnan(metrics.protected_slot_output_drift)
                  else f'{metrics.protected_slot_output_drift:.1e}')
    return (method, f'{metrics.edits_top_one}/{metrics.edit_count}',
            f'{metrics.mean_target_probability:.3f}',
            f'{metrics.paraphrases_top_one}/{metrics.paraphrase_count}',
            f'{metrics.mean_paraphrase_probability:.3f}', slot_drift,
            f'{metrics.protected_logit_drift:.1e}',
            f'{metrics.held_out_mean_divergence:.1e}',
            f'{metrics.held_out_largest_divergence:.1e}',
            f'{metrics.change_norm:.3f}', f'{metrics.seconds:.2f}')


@dataclass(frozen=True)
class SlotTask:
    slot_model: solver_plan.ParametrisedModel
    weights: dict[str, torch.Tensor]
    request: solver_plan.EditRequest
    key_sets: tuple[torch.Tensor, ...]

    def slot(self) -> str:
        return self.slot_model.slot_names()[0]

    def with_protected_count(self, count: int) -> 'SlotTask':
        return SlotTask(
            slot_model=self.slot_model, weights=self.weights,
            request=solver_plan.EditRequest(
                edit_inputs=self.request.edit_inputs,
                edit_targets=self.request.edit_targets,
                protected_inputs=((torch.cat(self.key_sets[:count]),),)),
            key_sets=self.key_sets)

    def float32(self) -> 'SlotTask':
        def converted(inputs: tuple[solver_plan.ModelInputs, ...]
                      ) -> tuple[solver_plan.ModelInputs, ...]:
            return tuple(tuple(part.float() for part in model_inputs)
                         for model_inputs in inputs)
        return SlotTask(
            slot_model=self.slot_model,
            weights={name: value.float() for name, value in self.weights.items()},
            request=solver_plan.EditRequest(
                edit_inputs=converted(self.request.edit_inputs),
                edit_targets=tuple(target.float() for target in self.request.edit_targets),
                protected_inputs=converted(self.request.protected_inputs)),
            key_sets=self.key_sets)

    def slot_output_drift(self, edited_weight: torch.Tensor) -> float:
        keys = self.request.protected_inputs[0][0]
        return float((keys @ (edited_weight.double() - self.weights[self.slot()]))
                     .abs().max())


def unembedding_task(model: transformers.GPT2LMHeadModel, corpus: Corpus) -> SlotTask:
    '''The lm_head edit with no protected keys yet. `model` must be untied.'''
    slot_model = pretrained_edits.single_linear_model(
        model.config.n_embd, model.config.vocab_size, 'lm_head')
    slot = slot_model.slot_names()[0]
    edit_inputs = tuple((pretrained_edits.unembedding_keys(model, edit.prompt)[-1:].double(),)
                        for edit in corpus.edits)
    edit_targets = tuple(pretrained_edits.raised_target_logits(
        pretrained_edits.logits_of(model, edit.prompt)[-1].double(), edit.target,
        LOGIT_MARGIN).unsqueeze(0) for edit in corpus.edits)
    return SlotTask(
        slot_model=slot_model,
        weights={slot: model.lm_head.weight.detach().T.double()},
        request=solver_plan.EditRequest(edit_inputs=edit_inputs, edit_targets=edit_targets,
                                        protected_inputs=()),
        key_sets=tuple(pretrained_edits.unembedding_keys(model, sequence).double()
                       for sequence in corpus.protected))


def contraction_task(model: transformers.GPT2LMHeadModel, corpus: Corpus) -> SlotTask:
    '''The c_proj edit of layer `EDITED_LAYER` at the ROME targets, with no
    protected keys yet.'''
    contraction = model.transformer.h[EDITED_LAYER].mlp.c_proj
    slot_model = pretrained_edits.single_linear_model(
        contraction.weight.shape[0], contraction.weight.shape[1], 'c_proj')
    slot = slot_model.slot_names()[0]
    weights = {slot: contraction.weight.detach().double()}
    start = time.perf_counter()
    changes = [pretrained_edits.rome_target_change(model, EDITED_LAYER, edit).double()
               for edit in corpus.edits]
    print(f'ROME targets found in {time.perf_counter() - start:.1f} s, perturbation norms '
          + ', '.join(f'{float(change.norm()):.1f}' for change in changes) + '\n')
    edit_inputs = tuple((pretrained_edits.contraction_keys(model, EDITED_LAYER, edit.prompt)[
        edit.subject_last_position:edit.subject_last_position + 1].double(),)
        for edit in corpus.edits)
    return SlotTask(
        slot_model=slot_model, weights=weights,
        request=solver_plan.EditRequest(
            edit_inputs=edit_inputs,
            edit_targets=tuple(keys @ weights[slot] + change.unsqueeze(0)
                               for (keys,), change in zip(edit_inputs, changes)),
            protected_inputs=()),
        key_sets=tuple(pretrained_edits.contraction_keys(model, EDITED_LAYER, sequence)
                       .double() for sequence in corpus.protected))


def ladder(task: SlotTask, counts: tuple[int, ...]) -> list[tuple[str, ...]]:
    return feasibility_rows(task.slot_model, task.weights, task.request.edit_inputs,
                            task.request.edit_targets, list(task.key_sets), counts)


def closed_form_weight(task: SlotTask) -> tuple[torch.Tensor, float]:
    plan = solver_plan.plan_edit(task.slot_model, task.request, task.weights)
    outcome = solver_execution.execute_plan(task.slot_model, plan, task.request,
                                            task.weights)
    return outcome.weights[task.slot()], outcome.seconds


def forced_closed_form_weight(task: SlotTask) -> tuple[torch.Tensor, float]:
    '''The closed form applied where the feasibility test refuses it, which keeps
    the protected outputs and drops the edit directions inside the protected span.'''
    plan = solver_plan.EditPlan(steps=(solver_plan.PlanStep(
        slot_names=(task.slot(),), solver=solver_plan.EditSolver.CLOSED_FORM_NULL_SPACE,
        reason='closed form at an infeasible protected set'),), feasibility=None)
    outcome = solver_execution.execute_plan(task.slot_model, plan, task.request,
                                            task.weights)
    return outcome.weights[task.slot()], outcome.seconds


def fine_tuned_slot_weight(task: SlotTask, penalty: float,
                           steps: int) -> tuple[torch.Tensor, float]:
    single = task.float32()
    outcome = solver_finetuning.penalised_finetuning(
        single.slot_model, single.request, single.weights,
        solver_finetuning.FineTuningSettings(
            penalty=penalty, steps=steps, learning_rate=SLOT_FINETUNING_LEARNING_RATE))
    return outcome.weights[task.slot()].double(), outcome.seconds


def slot_metrics(model: transformers.GPT2LMHeadModel, parameter: torch.nn.Parameter,
                 stored_as_transpose: bool, task: SlotTask, edited_weight: torch.Tensor,
                 seconds: float, corpus: Corpus, protected: pretrained_edits.TokenSequences,
                 reference: pretrained_edits.ReferenceLogits) -> pretrained_edits.EditMetrics:
    stored = edited_weight.T if stored_as_transpose else edited_weight
    with pretrained_edits.holding(parameter, stored):
        metrics = pretrained_edits.measured_edit(
            model, reference, corpus.edits, protected, corpus.held_out,
            task.slot_output_drift(edited_weight),
            float((edited_weight - task.weights[task.slot()]).norm()), seconds)
    gc.collect()
    return metrics


def every_parameter_metrics(model: transformers.GPT2LMHeadModel, task: SlotTask,
                            corpus: Corpus, protected: pretrained_edits.TokenSequences,
                            reference: pretrained_edits.ReferenceLogits,
                            penalty: float) -> pretrained_edits.EditMetrics:
    tuned, seconds = pretrained_edits.fine_tuned_every_parameter(
        model, tuple(edit.prompt for edit in corpus.edits),
        tuple(target[0].float() for target in task.request.edit_targets), protected,
        reference.protected, pretrained_edits.FullFineTuningSettings(
            penalty=penalty, steps=FULL_FINETUNING_STEPS,
            learning_rate=FULL_FINETUNING_LEARNING_RATE))
    metrics = pretrained_edits.measured_edit(
        tuned, reference, corpus.edits, protected, corpus.held_out, float('nan'),
        pretrained_edits.parameter_change_norm(model, tuned), seconds)
    del tuned
    gc.collect()
    return metrics


def run_unembedding_edit(model: transformers.GPT2LMHeadModel, corpus: Corpus,
                         selection: TaskSelection) -> None:
    pretrained_edits.untie_in_place(model)
    task = unembedding_task(model, corpus)
    rows = ladder(task, UNEMBEDDING_SENTENCE_COUNTS)
    if selection is TaskSelection.UNEMBEDDING_CLOSED_FORM:
        print('Task A: feasibility of the closed form at lm_head by protected sentences')
        table(FEASIBILITY_HEADER, rows)
    count = max(int(row[0]) for row in rows
                if row[-1] == solver_plan.Feasibility.FEASIBLE.value)
    protected = corpus.protected[:count]
    feasible = task.with_protected_count(count)
    reference = pretrained_edits.reference_logits(model, protected, corpus.held_out)
    print(f'Task A: edits of lm_head protecting {count} sentences, '
          f'{feasible.request.protected_inputs[0][0].shape[0]} positions', flush=True)

    def measured(edited_weight: torch.Tensor, seconds: float) -> pretrained_edits.EditMetrics:
        return slot_metrics(model, model.lm_head.weight, True, feasible, edited_weight,
                            seconds, corpus, protected, reference)
    rows = []
    match selection:
        case TaskSelection.UNEMBEDDING_CLOSED_FORM:
            rows.append(metrics_row('closed form, null space',
                                    measured(*closed_form_weight(feasible))))
            rows.append(metrics_row(
                f'closed form forced at {UNEMBEDDING_FORCED_SENTENCES} sentences '
                f'(infeasible)', measured(*forced_closed_form_weight(
                    task.with_protected_count(UNEMBEDDING_FORCED_SENTENCES)))))
        case TaskSelection.UNEMBEDDING_SLOT_FINETUNING:
            for penalty in PENALTIES:
                rows.append(metrics_row(f'fine-tune lm_head, λ={penalty:g}', measured(
                    *fine_tuned_slot_weight(feasible, penalty, SLOT_FINETUNING_STEPS))))
        case _:
            penalty = EVERY_PARAMETER_PENALTY[selection]
            rows.append(metrics_row(f'fine-tune every parameter, λ={penalty:g}',
                                    every_parameter_metrics(model, feasible, corpus,
                                                            protected, reference, penalty)))
    table(METRIC_HEADER, rows)


def run_contraction_edit(model: transformers.GPT2LMHeadModel, corpus: Corpus,
                         selection: TaskSelection) -> None:
    task = contraction_task(model, corpus)
    if selection is TaskSelection.CONTRACTION_CLOSED_FORM:
        print(f'Task B: feasibility of the closed form at c_proj of layer {EDITED_LAYER}')
        table(FEASIBILITY_HEADER, ladder(task, CONTRACTION_SENTENCE_COUNTS))
    protected = corpus.protected[:CONTRACTION_PROTECTED_SENTENCES]
    feasible = task.with_protected_count(CONTRACTION_PROTECTED_SENTENCES)
    reference = pretrained_edits.reference_logits(model, protected, corpus.held_out)
    print(f'Task B: edits of c_proj protecting {CONTRACTION_PROTECTED_SENTENCES} sentences, '
          f'{feasible.request.protected_inputs[0][0].shape[0]} positions', flush=True)
    parameter = model.transformer.h[EDITED_LAYER].mlp.c_proj.weight

    def measured(edited_weight: torch.Tensor, seconds: float) -> pretrained_edits.EditMetrics:
        return slot_metrics(model, parameter, False, feasible, edited_weight, seconds,
                            corpus, protected, reference)
    rows = []
    if selection is TaskSelection.CONTRACTION_CLOSED_FORM:
        rows.append(metrics_row('closed form, null space',
                                measured(*closed_form_weight(feasible))))
        start = time.perf_counter()
        unprotected = constrained_edit.affine_edit(
            constrained_edit.EditSolver.STRUCTURED, task.slot_model.factors[task.slot()],
            constrained_edit.constrained_edit_problem(
                task.slot_model.factors[task.slot()].model_of, task.weights,
                task.request.edit_inputs, task.request.edit_targets, ()))
        rows.append(metrics_row('closed form, no protection', measured(
            task.weights[task.slot()] + unprotected.changes[task.slot()],
            time.perf_counter() - start)))
    else:
        for penalty in PENALTIES:
            rows.append(metrics_row(f'fine-tune c_proj, λ={penalty:g}', measured(
                *fine_tuned_slot_weight(feasible, penalty, 3 * SLOT_FINETUNING_STEPS))))
    table(METRIC_HEADER, rows)


def with_vocabulary_subset(task: SlotTask, vocabulary: torch.Tensor) -> SlotTask:
    slot_model = pretrained_edits.single_linear_model(
        task.weights[task.slot()].shape[0], len(vocabulary), 'lm_head')
    return SlotTask(
        slot_model=slot_model,
        weights={slot_model.slot_names()[0]: task.weights[task.slot()][:, vocabulary]},
        request=solver_plan.EditRequest(
            edit_inputs=task.request.edit_inputs,
            edit_targets=tuple(target[:, vocabulary] for target in task.request.edit_targets),
            protected_inputs=task.request.protected_inputs),
        key_sets=task.key_sets)


def timing_rows(name: str, task: SlotTask, iteration_limit: int,
                solvers: tuple[constrained_edit.EditSolver, ...] = (
                    constrained_edit.EditSolver.STRUCTURED,
                    constrained_edit.EditSolver.MATRIX_FREE)) -> list[tuple[str, ...]]:
    factors = task.slot_model.factors[task.slot()]
    problem = constrained_edit.constrained_edit_problem(
        factors.model_of, task.weights, task.request.edit_inputs, task.request.edit_targets,
        task.request.protected_inputs)
    rows = []
    for solver in solvers:
        start = time.perf_counter()
        try:
            solved = constrained_edit.affine_edit(
                solver, factors, problem, matrix_free_iteration_limit=iteration_limit)
        except constrained_edit.MatrixFreeConvergenceError as failure:
            rows.append((name, solver.value, f'{time.perf_counter() - start:.2f}', '-', '-',
                         f'not converged: {failure}'))
            continue
        seconds = time.perf_counter() - start
        residuals = constrained_edit.constraint_residuals(
            factors.model_of, problem,
            constrained_edit.with_changes(task.weights, solved.changes))
        rows.append((name, solver.value, f'{seconds:.2f}', f'{residuals.edit_residual:.1e}',
                     f'{residuals.protected_drift:.1e}', str(solved.iterations)))
        print(f'{name} {solver.value} done in {seconds:.1f} s, peak resident memory '
              f'{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20:.1f} GB',
              flush=True)
        gc.collect()
    return rows


def run_solver_timing(model: transformers.GPT2LMHeadModel, corpus: Corpus,
                      selection: TaskSelection) -> None:
    if selection is TaskSelection.CONTRACTION_TIMING:
        contraction = contraction_task(model, corpus).with_protected_count(
            CONTRACTION_PROTECTED_SENTENCES)
        print(f'Task C: structured solver against LSQR at c_proj protecting '
              f'{CONTRACTION_PROTECTED_SENTENCES} sentences')
        table(TIMING_HEADER, timing_rows('c_proj 3072→768', contraction,
                                         LSQR_ITERATION_LIMIT))
        return
    pretrained_edits.untie_in_place(model)
    unembedding = unembedding_task(model, corpus)
    feasible_count = max(int(row[0]) for row in ladder(unembedding,
                                                       UNEMBEDDING_SENTENCE_COUNTS)
                         if row[-1] == solver_plan.Feasibility.FEASIBLE.value)
    unembedding = unembedding.with_protected_count(feasible_count)
    targets = torch.tensor([edit.target for edit in corpus.edits])
    others = torch.randperm(model.config.vocab_size,
                            generator=torch.Generator().manual_seed(0))[
        :LSQR_VOCABULARY_SUBSET - len(corpus.edits)]
    vocabulary = torch.unique(torch.cat([targets, others]))
    print(f'Task C: structured solver against LSQR at lm_head protecting {feasible_count} '
          f'sentences')
    if selection is TaskSelection.FULL_VOCABULARY_TIMING:
        table(TIMING_HEADER, timing_rows('lm_head 768→50257', unembedding,
                                         LSQR_FULL_VOCABULARY_ITERATION_LIMIT,
                                         (constrained_edit.EditSolver.STRUCTURED,)))
        return
    table(TIMING_HEADER, timing_rows(f'lm_head 768→{len(vocabulary)}',
                                     with_vocabulary_subset(unembedding, vocabulary),
                                     LSQR_ITERATION_LIMIT))


TIMING_HEADER = ('slot', 'solver', 'seconds', 'edit residual', 'protected drift',
                 'LSQR iterations')


def main(cache_folder: str, selection: TaskSelection) -> None:
    torch.manual_seed(0)
    started = time.perf_counter()
    model, tokenizer = loaded_model(cache_folder)
    protected_texts = protected_sentences()
    corpus = Corpus(
        edits=tuple(pretrained_edits.tokenised_edit(tokenizer, edit) for edit in EDITS),
        protected=pretrained_edits.tokenised_sentences(tokenizer, protected_texts),
        held_out=pretrained_edits.tokenised_sentences(tokenizer, held_out_sentences()))
    match selection:
        case TaskSelection.ANALYSES:
            print_greedy_completion(model, tokenizer)
            check_sequences = pretrained_edits.tokenised_sentences(
                tokenizer, (EDITS[0].prompt, protected_texts[0], held_out_sentences()[0]))
            print_expression_check(model, check_sequences)
            print_classifications()
            print_symmetries(model, check_sequences)
            print('Unedited predictions: ' + ', '.join(
                repr(tokenizer.decode(int(probabilities.argmax())))
                for probabilities in pretrained_edits.last_position_probabilities(
                    model, tuple(edit.prompt for edit in corpus.edits))) + '\n')
        case (TaskSelection.CONTRACTION_CLOSED_FORM
              | TaskSelection.CONTRACTION_SLOT_FINETUNING):
            run_contraction_edit(model, corpus, selection)
        case (TaskSelection.CONTRACTION_TIMING | TaskSelection.UNEMBEDDING_TIMING
              | TaskSelection.FULL_VOCABULARY_TIMING):
            run_solver_timing(model, corpus, selection)
        case _:
            run_unembedding_edit(model, corpus, selection)
    peak_gigabytes = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20
    print(f'total {time.perf_counter() - started:.0f} s, peak resident memory '
          f'{peak_gigabytes:.1f} GB')


if __name__ == '__main__':
    main(sys.argv[1], TaskSelection(sys.argv[2]))
