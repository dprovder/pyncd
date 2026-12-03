# Claude Opus 5.5, effort 10.
'''Editing GPT-2 small at an upstream feed-forward `c_proj` and then at `lm_head`, where the closed form at `lm_head` alone is infeasible or poorly conditioned.

    python weight_space/experiment_gpt2_two_layer_edit.py <Hugging Face cache folder> <part> <sentences>

`<part>` is a value of `ExperimentPart`, and `<sentences>` is the number of
protected sentences, so that each part of each regime runs in a process of its
own. The model, the five factual edits, their paraphrases, the protected and
held-out sentences, the targets and the metric columns are those of Task A of
`weight_space/experiment_gpt2_surgery.py`, which this script imports. The log is
`obsidian/00-meta/logs/2026-12-02 Two-Layer Edits of GPT-2.md`, and the offline
counterpart run by the validators is `weight_space/validate_two_layer_edit.py`.

The upstream steps use `weight_space.algebra.factored_upstream_edit`. Each fits
the target logit and the `COMPETITOR_COUNT` logits the unedited model ranks
highest, at the last position of each edit prompt. The correction at `lm_head`
fits the whole target logits, as experiment 9 did.

Every forward pass of the whole model runs in float32, and the keys and the slot
solves are in float64. The protected drift is reported three times: the largest
change of each edited slot's output at its protected keys from before the edit,
in float64; the largest change of a protected logit from a float32 forward pass;
and the same from a float64 forward pass over the first
`FLOAT64_CHECK_SENTENCES` protected sentences, with the model converted to
float64 in place for that check.

The folder of this file is taken off the import path, because its `algebra`
folder would otherwise hide the package's top-level `algebra`.
'''
import gc
import math
import pathlib
import resource
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum

FEATURE_FOLDER = pathlib.Path(__file__).resolve().parent
sys.path = [str(FEATURE_FOLDER.parent),
            *(entry for entry in sys.path
              if pathlib.Path(entry or '.').resolve() != FEATURE_FOLDER)]

import torch  # noqa: E402
import transformers  # noqa: E402

import weight_space.algebra.factored_upstream_edit as factored_upstream_edit  # noqa: E402
import weight_space.algebra.pretrained_edits as pretrained_edits  # noqa: E402
import weight_space.algebra.solver_plan as solver_plan  # noqa: E402
import weight_space.algebra.structured_jacobian as structured_jacobian  # noqa: E402
import weight_space.experiment_gpt2_surgery as experiment_gpt2_surgery  # noqa: E402

LATE_LAYER = 11
MIDDLE_LAYER = 6
COMPETITOR_COUNT = 30
FLOAT64_CHECK_SENTENCES = 50
RANK_LADDER = (100, 102, 104, 106, 108, 110, 120, 150, 200)
FINE_TUNING_STEPS = 100
GAUSS_NEWTON = factored_upstream_edit.GaussNewtonSettings(
    iteration_limit=30, residual_tolerance=1e-3)
FLOAT64_GAUSS_NEWTON = factored_upstream_edit.GaussNewtonSettings(
    iteration_limit=30, residual_tolerance=1e-9)
SLOT_DRIFT_COLUMN = 5
CHANGE_NORM_COLUMN = 9
EXTRA_HEADER = ('max protected logit drift (float64 forward, first '
                f'{FLOAT64_CHECK_SENTENCES} sentences)', 'notes')

surgery = experiment_gpt2_surgery


class ExperimentPart(Enum):
    RANKS = 'ranks'
    PLANNER = 'planner'
    FINE_TUNING_LOW_PENALTY = 'finetune-1'
    FINE_TUNING_HIGH_PENALTY = 'finetune-100'
    ROME = 'rome'
    FLOAT64_EXACTNESS = 'float64-exactness'


class CorrectionTarget(Enum):
    WHOLE_TARGET = 'the whole target logits'
    WATCHED_ENTRIES = 'the watched logits'


def correction_targets(setting: 'Setting',
                       kind: CorrectionTarget) -> tuple[torch.Tensor, ...]:
    if kind is CorrectionTarget.WHOLE_TARGET:
        return setting.unembedding.request.edit_targets
    return factored_upstream_edit.watched_correction_targets(setting.model, setting.edits)


FINE_TUNING_PENALTY = {ExperimentPart.FINE_TUNING_LOW_PENALTY: 1.0,
                       ExperimentPart.FINE_TUNING_HIGH_PENALTY: 100.0}


@dataclass(frozen=True)
class SlotChange:
    '''A change of one slot, in the layout the parameter is stored in and in
    the order of the slot, `[input, output]`, with the keys of the slot at the
    protected positions before the edit.'''
    slot_name: str
    parameter_of: factored_upstream_edit.ParameterOf
    stored_change: torch.Tensor
    slot_order_change: torch.Tensor
    protected_keys: torch.Tensor

    def protected_output_drift(self) -> float:
        return float((self.protected_keys @ self.slot_order_change).abs().max())


@dataclass(frozen=True)
class Setting:
    model: transformers.GPT2LMHeadModel
    corpus: surgery.Corpus
    sentences: int
    unembedding: surgery.SlotTask
    edits: tuple[factored_upstream_edit.WatchedEdit, ...]
    protected: pretrained_edits.TokenSequences
    reference: pretrained_edits.ReferenceLogits

    def protected_unembedding_keys(self) -> torch.Tensor:
        return self.unembedding.request.protected_inputs[0][0]

    def edit_prompts(self) -> tuple[torch.Tensor, ...]:
        return tuple(edit.prompt for edit in self.corpus.edits)


def contraction_keys(model: transformers.GPT2LMHeadModel, layer: int,
                     sequences: pretrained_edits.TokenSequences) -> torch.Tensor:
    return torch.cat([pretrained_edits.contraction_keys(model, layer, sequence).double()
                      for sequence in sequences])


def loaded_setting(cache_folder: str, sentences: int, dtype: torch.dtype) -> Setting:
    model, tokenizer = surgery.loaded_model(cache_folder)
    pretrained_edits.untie_in_place(model)
    model.to(dtype)
    corpus = surgery.Corpus(
        edits=tuple(pretrained_edits.tokenised_edit(tokenizer, edit)
                    for edit in surgery.EDITS),
        protected=pretrained_edits.tokenised_sentences(tokenizer,
                                                       surgery.protected_sentences()),
        held_out=pretrained_edits.tokenised_sentences(tokenizer,
                                                      surgery.held_out_sentences()))
    unembedding = surgery.unembedding_task(model, corpus)
    return Setting(
        model=model, corpus=corpus, sentences=sentences,
        unembedding=unembedding.with_protected_count(sentences),
        edits=tuple(factored_upstream_edit.watched_edit(model, edit.prompt, target[0],
                                                        COMPETITOR_COUNT)
                    for edit, target in zip(corpus.edits,
                                            unembedding.request.edit_targets)),
        protected=corpus.protected[:sentences],
        reference=pretrained_edits.ReferenceLogits(protected=(), held_out=()))


def with_reference(setting: Setting) -> Setting:
    return Setting(
        model=setting.model, corpus=setting.corpus, sentences=setting.sentences,
        unembedding=setting.unembedding, edits=setting.edits, protected=setting.protected,
        reference=pretrained_edits.reference_logits(setting.model, setting.protected,
                                                    setting.corpus.held_out))


def upstream_problem(setting: Setting, layer: int) -> factored_upstream_edit.UpstreamProblem:
    return factored_upstream_edit.upstream_problem(
        setting.model, layer, setting.edits,
        contraction_keys(setting.model, layer, setting.protected))


def output_feasibility(setting: Setting) -> solver_plan.FeasibilityReport:
    return solver_plan.affine_feasibility(
        setting.unembedding.slot_model, setting.unembedding.slot(),
        setting.unembedding.request, setting.unembedding.weights)


def contraction_change(layer: int, weight_change: torch.Tensor,
                       protected_keys: torch.Tensor) -> SlotChange:
    return SlotChange(
        slot_name=factored_upstream_edit.contraction_slot_name(layer),
        parameter_of=factored_upstream_edit.contraction_parameter_of(layer),
        stored_change=weight_change, slot_order_change=weight_change,
        protected_keys=protected_keys)


def unembedding_change(setting: Setting, slot_order_change: torch.Tensor) -> SlotChange:
    return SlotChange(
        slot_name=factored_upstream_edit.OUTPUT_SLOT_NAME,
        parameter_of=factored_upstream_edit.unembedding_parameter_of,
        stored_change=slot_order_change.T, slot_order_change=slot_order_change,
        protected_keys=setting.protected_unembedding_keys())


def parameter_changes(changes: Sequence[SlotChange]
                      ) -> tuple[tuple[factored_upstream_edit.ParameterOf, torch.Tensor], ...]:
    return tuple((change.parameter_of, change.stored_change) for change in changes)


def method_row(setting: Setting, method: str, changes: Sequence[SlotChange],
               seconds: float, notes: str) -> tuple[str, ...]:
    total_norm = float(sum(float(change.slot_order_change.pow(2).sum())
                           for change in changes)) ** 0.5
    with factored_upstream_edit.holding_changes(setting.model, parameter_changes(changes)):
        metrics = pretrained_edits.measured_edit(
            setting.model, setting.reference, setting.corpus.edits, setting.protected,
            setting.corpus.held_out, math.nan, total_norm, seconds)
    float64_drift = factored_upstream_edit.float64_protected_logit_drift(
        setting.model, parameter_changes(changes),
        setting.protected[:FLOAT64_CHECK_SENTENCES])
    row = list(surgery.metrics_row(method, metrics))
    row[SLOT_DRIFT_COLUMN] = ' / '.join(
        f'{change.slot_name} {change.protected_output_drift():.1e}' for change in changes)
    row[CHANGE_NORM_COLUMN] = ' / '.join(
        f'{change.slot_name} {float(change.slot_order_change.norm()):.3f}'
        for change in changes)
    gc.collect()
    print(f'measured {method}, peak resident memory {peak_gigabytes():.1f} GB', flush=True)
    return (*row, f'{float64_drift:.1e}', notes)


def peak_gigabytes() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20


def print_table(rows: list[tuple[str, ...]]) -> None:
    surgery.table((*surgery.METRIC_HEADER, *EXTRA_HEADER), rows)


def residual_history(outcome: factored_upstream_edit.UpstreamEditOutcome) -> str:
    return (f'watched residual {outcome.residual_norms[0]:.2f} -> '
            f'{outcome.residual_norms[-1]:.1e} in {outcome.iterations} Gauss-Newton '
            f'iterations, {outcome.seconds:.1f} s')


def print_ranks(setting: Setting) -> None:
    print('Feasibility of the closed form at lm_head by protected sentences')
    surgery.table(surgery.FEASIBILITY_HEADER,
                  surgery.ladder(surgery.unembedding_task(setting.model, setting.corpus),
                                 RANK_LADDER))
    feasibility = output_feasibility(setting)
    print(f'{setting.sentences} protected sentences: {feasibility.reason()}\n')
    unembedding_basis = structured_jacobian.orthonormal_row_space(
        setting.protected_unembedding_keys())
    unembedding_edit_keys = torch.cat([keys for (keys,) in
                                       setting.unembedding.request.edit_inputs])
    problems = {layer: upstream_problem(setting, layer) for layer in (LATE_LAYER,
                                                                      MIDDLE_LAYER)}
    last_rows = {layer: torch.tensor([sum(problem.positions_per_edit[:index + 1]) - 1
                                      for index in range(len(setting.edits))])
                 for layer, problem in problems.items()}
    fractions = {'lm_head': factored_upstream_edit.fraction_outside_span(
        unembedding_edit_keys, unembedding_basis)}
    for layer, problem in problems.items():
        outside = (problem.projected_edit_keys.norm(dim=1)
                   / problem.edit_keys.norm(dim=1))
        fractions[f'c_proj {layer}, last position'] = outside[last_rows[layer]]
        fractions[f'c_proj {layer}, smallest over the prompt'] = torch.stack(
            [outside[positions].min() for positions in problem.edit_position_slices()])
    print(f'Fraction of each edit key outside the span of the protected keys, '
          f'{setting.sentences} sentences (protected key ranks: lm_head '
          f'{unembedding_basis.shape[1]}, '
          + ', '.join(f'c_proj {layer} {problem.protected_key_rank}'
                      for layer, problem in problems.items()) + ')')
    surgery.table(('keys', *(edit.target for edit in surgery.EDITS)),
                  [(name, *(f'{float(value):.3f}' for value in values))
                   for name, values in fractions.items()])
    if feasibility.feasibility is solver_plan.Feasibility.FEASIBLE:
        weight, _ = surgery.closed_form_weight(setting.unembedding)
        change = weight - setting.unembedding.weights[setting.unembedding.slot()]
        print(f'Closed form at lm_head alone: ‖ΔW‖ {float(change.norm()):.3f}, by target '
              'column ' + ', '.join(
                  f'{text.target!r} {float(change[:, edit.target].norm()):.3f}'
                  for text, edit in zip(surgery.EDITS, setting.corpus.edits)) + '\n')
    full_vocabulary_residuals = (
        factored_upstream_edit.full_vocabulary_linearised_residual(
            setting.model, edit.prompt, target[0])
        for edit, target in zip(setting.corpus.edits,
                                setting.unembedding.request.edit_targets))
    print('Relative residual of all 50257 last-position logits left by the best change '
          'of the residual stream entering ln_f, to first order: '
          + ', '.join(f'{residual:.3f}' for residual in full_vocabulary_residuals) + '\n')
    candidates = tuple(factored_upstream_edit.linearised_candidate(setting.model, problem)
                       for problem in problems.values())
    plan = factored_upstream_edit.plan_two_slot_edit(feasibility, candidates)
    print(f'Plan at {setting.sentences} sentences: {plan.describe()}')
    for step in plan.steps:
        print(f'  reason: {step.reason}')
    print()


def run_planner(setting: Setting) -> None:
    feasibility = output_feasibility(setting)
    print(f'Methods at {setting.sentences} protected sentences, '
          f'{setting.protected_unembedding_keys().shape[0]} positions; lm_head '
          f'{feasibility.feasibility.value}, relative smallest projected value '
          f'{feasibility.relative_smallest_projected_value:.1e}\n', flush=True)
    rows = []
    if feasibility.feasibility is solver_plan.Feasibility.FEASIBLE:
        weight, seconds = surgery.closed_form_weight(setting.unembedding)
        name = '(d) closed form at lm_head alone'
    else:
        weight, seconds = surgery.forced_closed_form_weight(setting.unembedding)
        name = '(d) closed form at lm_head alone, forced (infeasible)'
    rows.append(method_row(setting, name, (unembedding_change(
        setting, weight - setting.unembedding.weights[setting.unembedding.slot()]),),
        seconds, feasibility.reason()))
    for layer, labels in ((LATE_LAYER, ('(c)', '(a)')), (MIDDLE_LAYER, (None, '(b)'))):
        problem = upstream_problem(setting, layer)
        protected_keys = contraction_keys(setting.model, layer, setting.protected)
        upstream = factored_upstream_edit.gauss_newton_upstream_edit(
            setting.model, problem, GAUSS_NEWTON)
        upstream_change = contraction_change(layer, upstream.weight_change, protected_keys)
        print(f'{problem.slot_name()}: {residual_history(upstream)}', flush=True)
        if labels[0] is not None:
            rows.append(method_row(setting, f'{labels[0]} Gauss-Newton at c_proj {layer} '
                                   f'alone', (upstream_change,), upstream.seconds,
                                   residual_history(upstream)))
        for target_kind in CorrectionTarget:
            start = time.perf_counter()
            with factored_upstream_edit.holding_changes(
                    setting.model, parameter_changes((upstream_change,))):
                correction = factored_upstream_edit.unembedding_correction(
                    setting.model, setting.unembedding.slot_model,
                    setting.unembedding.weights, setting.edit_prompts(),
                    correction_targets(setting, target_kind),
                    setting.protected_unembedding_keys())
            correction_seconds = time.perf_counter() - start
            rows.append(method_row(
                setting, f'{labels[1]} planner: Gauss-Newton at c_proj {layer}, then '
                         f'lm_head fitting {target_kind.value}',
                (upstream_change, unembedding_change(setting, correction)),
                upstream.seconds + correction_seconds,
                f'{residual_history(upstream)}; correction {correction_seconds:.1f} s'))
        del problem, protected_keys
        gc.collect()
    print_table(rows)


def run_fine_tuning(setting: Setting, penalty: float) -> None:
    edit_positions = pretrained_edits.last_block_positions(setting.model,
                                                           setting.edit_prompts())
    last_rows = torch.cumsum(torch.tensor([len(prompt) for prompt
                                           in setting.edit_prompts()]), dim=0) - 1
    edit_positions = pretrained_edits.LastBlockPositions(
        streams=edit_positions.streams[last_rows], keys=edit_positions.keys[last_rows])
    protected_positions = pretrained_edits.last_block_positions(setting.model,
                                                                setting.protected)
    tuned = pretrained_edits.fine_tuned_last_contraction_and_unembedding(
        setting.model, edit_positions,
        torch.cat([target.float() for target in setting.unembedding.request.edit_targets]),
        protected_positions, pretrained_edits.FullFineTuningSettings(
            penalty=penalty, steps=FINE_TUNING_STEPS,
            learning_rate=surgery.SLOT_FINETUNING_LEARNING_RATE))
    del edit_positions, protected_positions
    gc.collect()
    print_table([method_row(
        setting, f'(e) fine-tune c_proj {LATE_LAYER} and lm_head, λ={penalty:g}',
        (contraction_change(LATE_LAYER, tuned.contraction_change.double(),
                            contraction_keys(setting.model, LATE_LAYER, setting.protected)),
         unembedding_change(setting, tuned.unembedding_change.T.double())),
        tuned.seconds, f'{FINE_TUNING_STEPS} Adam steps at learning rate '
                       f'{surgery.SLOT_FINETUNING_LEARNING_RATE:g}, float32')])


def run_rome(setting: Setting) -> None:
    task = surgery.contraction_task(setting.model, setting.corpus).with_protected_count(
        setting.sentences)
    weight, seconds = surgery.closed_form_weight(task)
    feasibility = solver_plan.affine_feasibility(task.slot_model, task.slot(),
                                                 task.request, task.weights)
    print_table([method_row(
        setting, f'(f) ROME-style closed form at c_proj {surgery.EDITED_LAYER}',
        (contraction_change(surgery.EDITED_LAYER, weight - task.weights[task.slot()],
                            task.request.protected_inputs[0][0]),),
        seconds, feasibility.reason())])


def run_float64_exactness(setting: Setting) -> None:
    '''The upstream steps with the keys read and the model run in float64, and
    the largest change of a logit over every protected sentence and every
    held-out sentence.'''
    rows = []
    for layer in (LATE_LAYER, MIDDLE_LAYER):
        problem = upstream_problem(setting, layer)
        upstream = factored_upstream_edit.gauss_newton_upstream_edit(
            setting.model, problem, FLOAT64_GAUSS_NEWTON)
        changes = ((factored_upstream_edit.contraction_parameter_of(layer),
                    upstream.weight_change),)
        protected_keys = contraction_keys(setting.model, layer, setting.protected)
        rows.append((
            problem.slot_name(), residual_history(upstream),
            f'{float((protected_keys @ upstream.weight_change).abs().max()):.1e}',
            f'{factored_upstream_edit.float64_protected_logit_drift(setting.model, changes, setting.protected):.1e}',
            f'{factored_upstream_edit.float64_protected_logit_drift(setting.model, changes, setting.corpus.held_out):.1e}',
            f'{float(upstream.weight_change.norm()):.3f}'))
        print(f'{problem.slot_name()} done, peak resident memory {peak_gigabytes():.1f} GB',
              flush=True)
    print(f'Upstream steps in a float64 model, {setting.sentences} protected sentences')
    surgery.table(('slot', 'Gauss-Newton', 'max protected slot-output drift',
                   f'max protected logit drift, all {setting.sentences} sentences',
                   'max held-out logit change', '‖ΔW‖'), rows)


def main(cache_folder: str, part: ExperimentPart, sentences: int) -> None:
    torch.manual_seed(0)
    started = time.perf_counter()
    dtype = (torch.float64 if part is ExperimentPart.FLOAT64_EXACTNESS
             else torch.float32)
    setting = loaded_setting(cache_folder, sentences, dtype)
    print(f'part {part.value}, {sentences} protected sentences\n', flush=True)
    match part:
        case ExperimentPart.RANKS:
            print_ranks(setting)
        case ExperimentPart.PLANNER:
            run_planner(with_reference(setting))
        case ExperimentPart.ROME:
            run_rome(with_reference(setting))
        case ExperimentPart.FLOAT64_EXACTNESS:
            run_float64_exactness(setting)
        case _:
            run_fine_tuning(with_reference(setting), FINE_TUNING_PENALTY[part])
    print(f'total {time.perf_counter() - started:.0f} s, peak resident memory '
          f'{peak_gigabytes():.1f} GB\n', flush=True)


if __name__ == '__main__':
    main(sys.argv[1], ExperimentPart(sys.argv[2]), int(sys.argv[3]))
