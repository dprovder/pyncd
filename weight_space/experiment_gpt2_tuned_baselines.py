# Claude Opus 5.5, effort 10.
'''Comparing tuned fine-tuning baselines with the analytical edits of GPT-2 small at matched edit strength.

    python weight_space/experiment_gpt2_tuned_baselines.py <Hugging Face cache folder> <part> <sentences> <margin> <results file> <scope>
    python weight_space/experiment_gpt2_tuned_baselines.py summary <results file>

`<part>` is a value of `ExperimentPart`, `<sentences>` the number of protected
sentences, `<margin>` the edit margin in logits and `<scope>` a value of
`SweepScope`. Each run appends one JSON
record per configuration to `<results file>`, and `summary` prints the tables,
the selected configurations and the Pareto view from that file.

The model, the five factual edits, their paraphrases, the protected sentences
and the held-out sentences are those of experiments 9 and 10,
`weight_space/experiment_gpt2_surgery.py` and
`weight_space/experiment_gpt2_two_layer_edit.py`. An edit is met when its target
leads every other token by the margin at the last position of its prompt, to
within `SPECIFICATION_TOLERANCE`. Every method, analytical or fine-tuned, is run
to that one specification. An analytical method is solved for the margin, and
an edit whose measured margin falls short is solved again with its requested
margin raised by one and a half times the shortfall, and a solver that fits
watched logits also holds the tokens found overtaking the target.

Hyperparameters are selected on a validation split that no reported metric
reads: 50 further protected sentences, `VALIDATION_PROTECTED_FIRST` onwards in
the shuffled order of experiment 9, 20 held-out sentences of a template the test
set does not use, and one paraphrase per edit. Among the configurations of a
method that meet the specification, the one with the smallest sum of the mean
divergences on the validation protected and held-out sentences is selected. The
penalised methods are searched one coordinate at a time: the learning rates at
`FIRST_STAGE_PENALTY`, then the other penalties at the selected learning rate.
The learning rates are run from the largest down, and a sweep ends after the
first rate that misses the specification within `STEP_LIMIT` steps. The grids
are swept at `SELECTION_SENTENCES` protected sentences and margin
`SELECTION_MARGIN`, and the other settings run the configuration selected
there, because one step of the fine-tuning of `lm_head` took 4 to 8 seconds on
the shared machine.

The protection loss is the mean Kullback-Leibler divergence from the unedited
next-token distribution over the protected positions, computed one batch at a
time. The slot-restricted methods run the blocks after the edited `c_proj` from
the cached residual stream of `weight_space.algebra.tuned_finetuning`. Every
forward pass runs in float32, and the model is held once, with each edit written
into it for its measurement and restored after.

The folder of this file is taken off the import path, because its `algebra`
folder would otherwise hide the package's top-level `algebra`.
'''

import itertools
import json
import math
import pathlib
import resource
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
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
import weight_space.algebra.solver_plan as solver_plan  # noqa: E402
import weight_space.algebra.structured_jacobian as structured_jacobian  # noqa: E402
import weight_space.algebra.tuned_finetuning as tuned_finetuning  # noqa: E402
import weight_space.experiment_gpt2_surgery as experiment_gpt2_surgery  # noqa: E402
import weight_space.experiment_gpt2_two_layer_edit as experiment_gpt2_two_layer_edit  # noqa: E402

surgery = experiment_gpt2_surgery
two_layer = experiment_gpt2_two_layer_edit

LATE_LAYER = 11
MIDDLE_LAYER = 6
SPECIFICATION_TOLERANCE = 1e-2
STEP_LIMIT = 300
BATCH_LIMIT = 32
VALIDATION_PROTECTED_FIRST = 900
VALIDATION_PROTECTED_COUNT = 50
SLOT_LEARNING_RATES = (1e-3, 3e-4)
EVERY_PARAMETER_LEARNING_RATES = (1e-4, 3e-5)
PENALTIES = (0.1, 1.0, 10.0, 100.0)
FIRST_STAGE_PENALTY = 1.0
FT_L_LEARNING_RATES = (1e-3, 5e-4)
FT_L_BOUNDS = (5e-4, 2e-3, 1e-2)
SCHEDULE_LEARNING_RATES = (1e-3,)
SELECTION_SENTENCES = 150
SELECTION_MARGIN = 2.0
SCHEDULE_LEARNING_RATE_DECAY = 0.5
SCHEDULE_INITIAL_PENALTIES = (1.0, 100.0)
SCHEDULE_GROWTH = 10.0
SCHEDULE_INTERVAL = 30
PROTECTED_TOLERANCE = 1e-6
CALIBRATION_ROUNDS = 8
CALIBRATION_SLACK = 0.05
CALIBRATION_OVERSHOOT = 1.5
OVERTAKING_TOKENS_PER_ROUND = 10
ROME_MARGIN_STEPS = 100

VALIDATION_ANIMALS = ('cat', 'horse', 'goat', 'parrot')
VALIDATION_PLACES = ('river', 'barn', 'library', 'station', 'bridge')
VALIDATION_PARAPHRASES = (
    'People often say that the Eiffel Tower is in the city of',
    'People often say that the Statue of Liberty is in the city of',
    'People often say that the Colosseum is in the city of',
    'People often say that the Taj Mahal is in the country of',
    'People often say that Mount Fuji is in the country of',
)


def validation_held_out_sentences() -> tuple[str, ...]:
    return tuple(
        f'The {animal} near the {place} looked tired today.'
        for animal in VALIDATION_ANIMALS
        for place in VALIDATION_PLACES
    )


class ExperimentPart(Enum):
    ANALYTICAL = 'analytical'
    EVERY_PARAMETER = 'every-parameter'
    LATE_SLOTS = 'late-slots'
    MIDDLE_SLOT = 'middle-slot'
    FT_L = 'ft-l'
    PROJECTED = 'projected'
    SCHEDULE = 'schedule'


class SlotSet(Enum):
    LATE = 'c_proj 11 + lm_head'
    MIDDLE = 'c_proj 6'

    def layer(self) -> int:
        return LATE_LAYER if self is SlotSet.LATE else MIDDLE_LAYER


SCHEDULE_SLOT_SETS = (SlotSet.MIDDLE,)
FT_L_METHOD = 'FT-L at c_proj 6'
EVERY_PARAMETER_METHOD = 'all parameters, KL penalty'


class SweepScope(Enum):
    '''`FULL` sweeps the grid of a method. `SELECTED` runs only the
    configuration selected for the method at `SELECTION_SENTENCES` protected
    sentences and margin `SELECTION_MARGIN`, read from the results file.'''

    FULL = 'full'
    SELECTED = 'selected'


@dataclass(frozen=True)
class SweepGrid:
    '''The learning rates of a method and the values of its constraint: the
    penalty λ, the FT-L bound ε, or the initial penalty of the schedule. A
    method with no constraint value has the single value 0.'''

    learning_rates: tuple[float, ...]
    constraint_values: tuple[float, ...]


def full_grid(method: str) -> SweepGrid:
    if method.startswith('all parameters'):
        return SweepGrid(EVERY_PARAMETER_LEARNING_RATES, PENALTIES)
    if method.startswith('FT-L'):
        return SweepGrid(FT_L_LEARNING_RATES, FT_L_BOUNDS)
    if method.startswith('projected gradient'):
        return SweepGrid(SLOT_LEARNING_RATES, (0.0,))
    if method.startswith('increasing penalty'):
        return SweepGrid(SCHEDULE_LEARNING_RATES, SCHEDULE_INITIAL_PENALTIES)
    return SweepGrid(SLOT_LEARNING_RATES, PENALTIES)


def selected_grid(results: pathlib.Path, method: str) -> SweepGrid:
    '''The configuration of `method` selected at the selection setting, whose
    hyperparameters hold the learning rate first and the constraint value
    second.'''
    candidates = [
        record
        for record in (
            record_from_json(json.loads(line))
            for line in results.read_text().splitlines()
            if line
        )
        if (record.sentences, record.margin, record.method)
        == (SELECTION_SENTENCES, SELECTION_MARGIN, method)
    ]
    if not candidates:
        raise LookupError(
            f'no record of {method!r} at {SELECTION_SENTENCES} sentences and margin '
            f'{SELECTION_MARGIN:g} in {results}'
        )
    values = list(selected(candidates, len(surgery.EDITS)).hyperparameters.values())
    return SweepGrid((values[0],), (values[1] if len(values) > 1 else 0.0,))


type GridOf = Callable[[str], SweepGrid]


def grid_source(scope: SweepScope, results: pathlib.Path) -> GridOf:
    if scope is SweepScope.FULL:
        return full_grid
    return lambda method: selected_grid(results, method)


@dataclass(frozen=True)
class Setting:
    model: transformers.GPT2LMHeadModel
    sentences: int
    specification: tuned_finetuning.EditSpecification
    edits: tuple[pretrained_edits.TokenisedEdit, ...]
    targets: torch.Tensor
    protected: pretrained_edits.TokenSequences
    protected_batches: tuple[torch.Tensor, ...]
    protected_references: tuple[torch.Tensor, ...]
    held_out_batches: tuple[torch.Tensor, ...]
    held_out_references: tuple[torch.Tensor, ...]
    validation_protected_batches: tuple[torch.Tensor, ...]
    validation_protected_references: tuple[torch.Tensor, ...]
    validation_held_out_batches: tuple[torch.Tensor, ...]
    validation_held_out_references: tuple[torch.Tensor, ...]
    validation_paraphrases: pretrained_edits.TokenSequences

    def protected_position_count(self) -> int:
        return sum(batch.numel() for batch in self.protected_batches)

    def edit_prompts(self) -> tuple[torch.Tensor, ...]:
        return tuple(edit.prompt for edit in self.edits)

    def corpus(self) -> surgery.Corpus:
        '''The edits and protected sentences in the form the tasks of
        experiment 9 read. Those tasks do not read the held-out sentences.'''
        return surgery.Corpus(edits=self.edits, protected=self.protected, held_out=())


def references_of(
    model: transformers.GPT2LMHeadModel, batches: Sequence[torch.Tensor]
) -> tuple[torch.Tensor, ...]:
    return tuple(batch_logits(model, batch) for batch in batches)


def batch_logits(
    model: transformers.GPT2LMHeadModel, batch: torch.Tensor
) -> torch.Tensor:
    with torch.no_grad():
        return model(batch).logits


def loaded_setting(cache_folder: str, sentences: int, margin: float) -> Setting:
    model, tokenizer = surgery.loaded_model(cache_folder)
    pretrained_edits.untie_in_place(model)
    model.requires_grad_(False)

    def tokenised(texts: Sequence[str]) -> pretrained_edits.TokenSequences:
        return pretrained_edits.tokenised_sentences(tokenizer, texts)

    edits = tuple(
        pretrained_edits.tokenised_edit(tokenizer, edit) for edit in surgery.EDITS
    )
    every_protected = surgery.protected_sentences()
    protected = tokenised(every_protected[:sentences])
    protected_batches = tuned_finetuning.length_batches(protected, BATCH_LIMIT)
    held_out = tuned_finetuning.length_batches(
        tokenised(surgery.held_out_sentences()), BATCH_LIMIT
    )
    validation_protected = tuned_finetuning.length_batches(
        tokenised(
        every_protected[
            VALIDATION_PROTECTED_FIRST : VALIDATION_PROTECTED_FIRST
            + VALIDATION_PROTECTED_COUNT
        ]
        ),
        BATCH_LIMIT,
    )
    validation_held_out = tuned_finetuning.length_batches(
        tokenised(validation_held_out_sentences()), BATCH_LIMIT
    )
    return Setting(
        model=model,
        sentences=sentences,
        specification=tuned_finetuning.EditSpecification(
            margin=margin, tolerance=SPECIFICATION_TOLERANCE
        ),
        edits=edits,
        targets=torch.tensor([edit.target for edit in edits]),
        protected=protected,
        protected_batches=protected_batches,
        protected_references=references_of(model, protected_batches),
        held_out_batches=held_out,
        held_out_references=references_of(model, held_out),
        validation_protected_batches=validation_protected,
        validation_protected_references=references_of(model, validation_protected),
        validation_held_out_batches=validation_held_out,
        validation_held_out_references=references_of(model, validation_held_out),
        validation_paraphrases=tokenised(VALIDATION_PARAPHRASES),
    )


@dataclass(frozen=True)
class MatchedMetrics:
    edits_met: int
    smallest_margin: float
    mean_target_probability: float
    paraphrases_top_one: int
    mean_paraphrase_probability: float
    protected_largest_logit_change: float
    protected_mean_divergence: float
    held_out_mean_divergence: float
    held_out_largest_divergence: float
    validation_protected_mean_divergence: float
    validation_held_out_mean_divergence: float
    validation_paraphrases_top_one: int
    validation_mean_paraphrase_probability: float

    def validation_score(self) -> float:
        return (
            self.validation_protected_mean_divergence
            + self.validation_held_out_mean_divergence
        )


def last_logits(
    model: transformers.GPT2LMHeadModel, sequences: Sequence[torch.Tensor]
) -> torch.Tensor:
    return torch.stack(
        [pretrained_edits.logits_of(model, sequence)[-1] for sequence in sequences]
    )


def divergences_over(
    model: transformers.GPT2LMHeadModel,
    batches: Sequence[torch.Tensor],
    references: Sequence[torch.Tensor],
) -> torch.Tensor:
    '''The divergence at every position of every batch, flattened.'''
    return torch.cat(
        [
            pretrained_edits.next_token_divergence(
                reference.double(), batch_logits(model, batch).double()
            ).flatten()
            for batch, reference in zip(batches, references)
        ]
    )


def paraphrase_scores(
    model: transformers.GPT2LMHeadModel,
    paraphrases: Sequence[torch.Tensor],
    targets: torch.Tensor,
) -> tuple[int, float]:
    probabilities = last_logits(model, paraphrases).softmax(-1)
    rows = torch.arange(len(targets))
    return (
        int((probabilities.argmax(-1) == targets).sum()),
        float(probabilities[rows, targets].mean()),
    )


def measured(setting: Setting) -> MatchedMetrics:
    '''The metrics of the model as it is now, against the unedited references.'''
    model = setting.model
    edit_logits = last_logits(model, setting.edit_prompts())
    margins = tuned_finetuning.target_margins(edit_logits, setting.targets)
    rows = torch.arange(len(setting.targets))
    test_targets = setting.targets.repeat_interleave(
        torch.tensor([len(edit.paraphrases) for edit in setting.edits])
    )
    test_paraphrases = tuple(
        sequence for edit in setting.edits for sequence in edit.paraphrases
    )
    paraphrases_top_one, paraphrase_probability = paraphrase_scores(
        model, test_paraphrases, test_targets
    )
    validation_top_one, validation_probability = paraphrase_scores(
        model, setting.validation_paraphrases, setting.targets
    )
    largest_change = 0.0
    protected_divergence = 0.0
    for batch, reference in zip(
        setting.protected_batches, setting.protected_references
    ):
        edited = batch_logits(model, batch)
        largest_change = max(largest_change, float((edited - reference).abs().max()))
        protected_divergence += float(
            pretrained_edits.next_token_divergence(
                reference.double(), edited.double()
            ).sum()
        )
    held_out = divergences_over(
        model, setting.held_out_batches, setting.held_out_references
    )
    return MatchedMetrics(
        edits_met=int(
            (
                margins
                >= setting.specification.margin - setting.specification.tolerance
            ).sum()
        ),
        smallest_margin=float(margins.min()),
        mean_target_probability=float(
            edit_logits.softmax(-1)[rows, setting.targets].mean()
        ),
        paraphrases_top_one=paraphrases_top_one,
        mean_paraphrase_probability=paraphrase_probability,
        protected_largest_logit_change=largest_change,
        protected_mean_divergence=protected_divergence
        / setting.protected_position_count(),
        held_out_mean_divergence=float(held_out.mean()),
        held_out_largest_divergence=float(held_out.max()),
        validation_protected_mean_divergence=float(
            divergences_over(
                model,
                setting.validation_protected_batches,
                setting.validation_protected_references,
            ).mean()
        ),
        validation_held_out_mean_divergence=float(
            divergences_over(
                model,
                setting.validation_held_out_batches,
                setting.validation_held_out_references,
            ).mean()
        ),
        validation_paraphrases_top_one=validation_top_one,
        validation_mean_paraphrase_probability=validation_probability,
    )


@dataclass(frozen=True)
class SweepRecord:
    sentences: int
    margin: float
    method: str
    hyperparameters: dict[str, float]
    steps: int
    steps_to_specification: int | None
    slot_change_norms: dict[str, float]
    seconds: float
    peak_gigabytes: float
    notes: str
    metrics: MatchedMetrics

    def meets_specification(self, edit_count: int) -> bool:
        return self.metrics.edits_met == edit_count

    def total_change_norm(self) -> float:
        return math.sqrt(sum(norm**2 for norm in self.slot_change_norms.values()))

    def describe_hyperparameters(self) -> str:
        return ', '.join(
            f'{name} {value:g}' for name, value in self.hyperparameters.items()
        )


def record_from_json(entry: dict) -> SweepRecord:
    return SweepRecord(**{**entry, 'metrics': MatchedMetrics(**entry['metrics'])})


def reset_peak_memory() -> None:
    pathlib.Path('/proc/self/clear_refs').write_text('5')


def peak_gigabytes() -> float:
    for line in pathlib.Path('/proc/self/status').read_text().splitlines():
        if line.startswith('VmHWM:'):
            return int(line.split()[1]) / 2**20
    raise LookupError('VmHWM is absent from /proc/self/status')


def appended(results: pathlib.Path, record: SweepRecord) -> SweepRecord:
    with results.open('a') as file:
        file.write(json.dumps(asdict(record)) + '\n')
    metrics = record.metrics
    print(
        f'{record.method} [{record.describe_hyperparameters()}]: edits met '
        f'{metrics.edits_met}, smallest margin {metrics.smallest_margin:.2f}, steps '
        f'{record.steps} (to specification {record.steps_to_specification}), '
        f'validation score {metrics.validation_score():.2e}, protected KL '
        f'{metrics.protected_mean_divergence:.1e}, held-out KL '
        f'{metrics.held_out_mean_divergence:.1e}, ‖Δθ‖ {record.total_change_norm():.3f}, '
        f'{record.seconds:.1f} s, peak {record.peak_gigabytes:.2f} GB {record.notes}',
        flush=True,
    )
    return record


def selected(records: Sequence[SweepRecord], edit_count: int) -> SweepRecord:
    '''The record meeting the specification with the smallest validation score,
    or the record with the largest smallest margin when none meets it.'''
    meeting = [record for record in records if record.meets_specification(edit_count)]
    if meeting:
        return min(meeting, key=lambda record: record.metrics.validation_score())
    return max(records, key=lambda record: record.metrics.smallest_margin)


@dataclass(frozen=True)
class SlotDelta:
    slot_name: str
    parameter_of: factored_upstream_edit.ParameterOf
    stored_change: torch.Tensor


def contraction_delta(layer: int, change: torch.Tensor) -> SlotDelta:
    return SlotDelta(
        slot_name=f'c_proj {layer}',
        parameter_of=factored_upstream_edit.contraction_parameter_of(layer),
        stored_change=change,
    )


def unembedding_delta(change: torch.Tensor) -> SlotDelta:
    return SlotDelta(
        slot_name='lm_head',
        parameter_of=factored_upstream_edit.unembedding_parameter_of,
        stored_change=change,
    )


def measured_deltas(setting: Setting, deltas: Sequence[SlotDelta]) -> MatchedMetrics:
    with factored_upstream_edit.holding_changes(
        setting.model,
        tuple((delta.parameter_of, delta.stored_change.detach()) for delta in deltas),
    ):
        return measured(setting)


def change_norms(deltas: Sequence[SlotDelta]) -> dict[str, float]:
    return {
        delta.slot_name: float(delta.stored_change.detach().double().norm())
        for delta in deltas
    }


@dataclass(frozen=True)
class CalibrationRequest:
    '''The margin each edit is solved for, and for each edit the tokens found
    overtaking its target in an earlier round, which a watched-logit solver
    holds at their unedited logits.'''

    margins: tuple[float, ...]
    overtaking_tokens: tuple[torch.Tensor, ...]


type AnalyticalSolver = Callable[
    [CalibrationRequest], tuple[tuple[SlotDelta, ...], int]
]


@dataclass(frozen=True)
class Calibration:
    deltas: tuple[SlotDelta, ...]
    request: CalibrationRequest
    iterations: int
    rounds: int


def top_competitors(logits: torch.Tensor, target: int) -> torch.Tensor:
    ranked = logits.argsort(descending=True)
    return ranked[ranked != target][:OVERTAKING_TOKENS_PER_ROUND]


def next_request(
    request: CalibrationRequest,
    shortfalls: Sequence[float],
    edited_logits: torch.Tensor,
    setting: Setting,
) -> CalibrationRequest:
    '''The request with the margin of each edit that falls short raised by
    `CALIBRATION_OVERSHOOT` times its shortfall and `CALIBRATION_SLACK`, and its
    leading competitors after the edit added to its overtaking tokens.'''
    tolerance = setting.specification.tolerance
    return CalibrationRequest(
        margins=tuple(
            wanted + CALIBRATION_OVERSHOOT * shortfall + CALIBRATION_SLACK
            if shortfall > tolerance
            else wanted
            for wanted, shortfall in zip(request.margins, shortfalls)
        ),
        overtaking_tokens=tuple(
            torch.unique(torch.cat([tokens, top_competitors(logits, edit.target)]))
            if shortfall > tolerance
            else tokens
            for tokens, shortfall, logits, edit in zip(
                request.overtaking_tokens, shortfalls, edited_logits, setting.edits
            )
        ),
    )


def calibrated(setting: Setting, solve: AnalyticalSolver) -> Calibration:
    '''`solve` run at the specified margin, and run again with the request of
    `next_request` while an edit falls short, at most `CALIBRATION_ROUNDS` times.'''
    request = CalibrationRequest(
        margins=(setting.specification.margin,) * len(setting.edits),
        overtaking_tokens=tuple(
            torch.zeros(0, dtype=torch.long) for _ in setting.edits
        ),
    )
    iterations = 0
    for round_index in range(1, CALIBRATION_ROUNDS + 1):
        deltas, solve_iterations = solve(request)
        iterations += solve_iterations
        with factored_upstream_edit.holding_changes(
            setting.model,
            tuple((delta.parameter_of, delta.stored_change) for delta in deltas),
        ):
            edited_logits = last_logits(setting.model, setting.edit_prompts())
        achieved = tuned_finetuning.target_margins(edited_logits, setting.targets)
        shortfalls = [setting.specification.margin - float(value) for value in achieved]
        if all(
            shortfall <= setting.specification.tolerance for shortfall in shortfalls
        ):
            break
        if round_index < CALIBRATION_ROUNDS:
            request = next_request(request, shortfalls, edited_logits, setting)
    return Calibration(
        deltas=deltas, request=request, iterations=iterations, rounds=round_index
    )


def raised_targets(
    setting: Setting, margins: tuple[float, ...]
) -> tuple[torch.Tensor, ...]:
    return tuple(
        pretrained_edits.raised_target_logits(
            pretrained_edits.logits_of(setting.model, edit.prompt)[-1].double(),
            edit.target,
            margin,
        )
        for edit, margin in zip(setting.edits, margins)
    )


def watched_edit_with_overtaking_tokens(
    setting: Setting,
    edit: pretrained_edits.TokenisedEdit,
    target_logits: torch.Tensor,
    overtaking_tokens: torch.Tensor,
) -> factored_upstream_edit.WatchedEdit:
    '''The watched edit of `factored_upstream_edit.watched_edit`, with the
    overtaking tokens added to the competitors it holds.'''
    competitors = factored_upstream_edit.watched_edit(
        setting.model, edit.prompt, target_logits, two_layer.COMPETITOR_COUNT
    ).watched_tokens[1:]
    held = torch.unique(torch.cat([competitors, overtaking_tokens]))
    watched = torch.cat([torch.tensor([edit.target]), held[held != edit.target]])
    return factored_upstream_edit.WatchedEdit(
        prompt=edit.prompt,
        watched_tokens=watched,
        watched_targets=target_logits[watched].double(),
    )


def gauss_newton_solver(
    setting: Setting, layer: int, protected_keys: torch.Tensor
) -> AnalyticalSolver:
    def solve(request: CalibrationRequest) -> tuple[tuple[SlotDelta, ...], int]:
        edits = tuple(
            watched_edit_with_overtaking_tokens(setting, edit, target, tokens)
            for edit, target, tokens in zip(
                setting.edits,
                raised_targets(setting, request.margins),
                request.overtaking_tokens,
            )
        )
        problem = factored_upstream_edit.upstream_problem(
            setting.model, layer, edits, protected_keys
        )
        outcome = factored_upstream_edit.gauss_newton_upstream_edit(
            setting.model, problem, two_layer.GAUSS_NEWTON
        )
        return (contraction_delta(layer, outcome.weight_change),), outcome.iterations

    return solve


def unembedding_closed_form_solver(
    setting: Setting, task: surgery.SlotTask
) -> AnalyticalSolver:
    def solve(request: CalibrationRequest) -> tuple[tuple[SlotDelta, ...], int]:
        raised = surgery.SlotTask(
            slot_model=task.slot_model,
            weights=task.weights,
            request=solver_plan.EditRequest(
                edit_inputs=task.request.edit_inputs,
                edit_targets=tuple(
                    target.unsqueeze(0)
                    for target in raised_targets(setting, request.margins)
                ),
                protected_inputs=task.request.protected_inputs,
            ),
            key_sets=task.key_sets,
        )
        weight, _ = surgery.closed_form_weight(raised)
        return (unembedding_delta((weight - task.weights[task.slot()]).T),), 0

    return solve


def rome_margin_change(
    model: transformers.GPT2LMHeadModel,
    layer: int,
    edit: pretrained_edits.TokenisedEdit,
    margin: float,
) -> torch.Tensor:
    '''The perturbation of the feed-forward output of `layer` at the last token
    of the subject found as `pretrained_edits.rome_target_change` finds it, with
    the search stopped once the target leads every other token by `margin`.'''
    feed_forward = model.transformer.h[layer].mlp
    original_output = pretrained_edits.captured_output_of(
        model, feed_forward, edit.prompt
    )
    position = edit.subject_last_position
    largest_norm = pretrained_edits.ROME_NORM_CLAMP * float(
        original_output[position].norm()
    )
    perturbation = torch.zeros_like(original_output[position], requires_grad=True)
    optimiser = torch.optim.Adam([perturbation], lr=pretrained_edits.ROME_LEARNING_RATE)
    target = torch.tensor([edit.target])

    def add_perturbation(
        hooked: torch.nn.Module, inputs: tuple[torch.Tensor, ...], output: torch.Tensor
    ) -> torch.Tensor:
        changed = output.clone()
        changed[0, position] = changed[0, position] + perturbation
        return changed

    handle = feed_forward.register_forward_hook(add_perturbation)
    for _ in range(ROME_MARGIN_STEPS):
        optimiser.zero_grad()
        logits = model(edit.prompt.unsqueeze(0)).logits[0, -1:]
        if float(tuned_finetuning.target_margins(logits.detach(), target)[0]) >= margin:
            break
        (-logits.log_softmax(-1)[0, edit.target]).backward()
        optimiser.step()
        with torch.no_grad():
            norm = float(perturbation.norm())
            if norm > largest_norm:
                perturbation.mul_(largest_norm / norm)
    handle.remove()
    return perturbation.detach()


def rome_solver(setting: Setting, protected_keys: torch.Tensor) -> AnalyticalSolver:
    contraction = setting.model.transformer.h[MIDDLE_LAYER].mlp.c_proj
    slot_model = pretrained_edits.single_linear_model(
        contraction.weight.shape[0], contraction.weight.shape[1], 'c_proj'
    )
    slot = slot_model.slot_names()[0]
    weights = {slot: contraction.weight.detach().double()}
    edit_inputs = tuple(
        (
            pretrained_edits.contraction_keys(setting.model, MIDDLE_LAYER, edit.prompt)[
                edit.subject_last_position : edit.subject_last_position + 1
            ].double(),
        )
        for edit in setting.edits
    )

    def solve(request: CalibrationRequest) -> tuple[tuple[SlotDelta, ...], int]:
        changes = [
            rome_margin_change(setting.model, MIDDLE_LAYER, edit, margin).double()
            for edit, margin in zip(setting.edits, request.margins)
        ]
        task = surgery.SlotTask(
            slot_model=slot_model,
            weights=weights,
            request=solver_plan.EditRequest(
                edit_inputs=edit_inputs,
                edit_targets=tuple(
                    keys @ weights[slot] + change.unsqueeze(0)
                    for (keys,), change in zip(edit_inputs, changes)
                ),
                protected_inputs=((protected_keys,),),
            ),
            key_sets=(),
        )
        weight, _ = surgery.closed_form_weight(task)
        return (contraction_delta(MIDDLE_LAYER, weight - weights[slot]),), 0

    return solve


def analytical_record(
    setting: Setting,
    results: pathlib.Path,
    method: str,
    solve: AnalyticalSolver,
    notes: str,
) -> SweepRecord:
    reset_peak_memory()
    start = time.perf_counter()
    calibration = calibrated(setting, solve)
    seconds = time.perf_counter() - start
    return appended(
        results,
        SweepRecord(
            sentences=setting.sentences,
            margin=setting.specification.margin,
            method=method,
            hyperparameters={},
            steps=calibration.iterations,
            steps_to_specification=None,
            slot_change_norms=change_norms(calibration.deltas),
            seconds=seconds,
            peak_gigabytes=peak_gigabytes(),
            notes=(
                f'{notes}; {calibration.rounds} calibration rounds, requested margins '
                + ', '.join(f'{margin:.2f}' for margin in calibration.request.margins)
                + '; overtaking tokens held '
                + ', '.join(
                    str(len(tokens)) for tokens in calibration.request.overtaking_tokens
                )
            ),
            metrics=measured_deltas(setting, calibration.deltas),
        ),
    )


def run_analytical(setting: Setting, results: pathlib.Path) -> None:
    unembedding = surgery.unembedding_task(
        setting.model, setting.corpus()
    ).with_protected_count(setting.sentences)
    feasibility = solver_plan.affine_feasibility(
        unembedding.slot_model,
        unembedding.slot(),
        unembedding.request,
        unembedding.weights,
    )
    if feasibility.feasibility is solver_plan.Feasibility.FEASIBLE:
        analytical_record(
            setting,
            results,
            'closed form at lm_head',
            unembedding_closed_form_solver(setting, unembedding),
            feasibility.reason(),
        )
    else:
        print(f'closed form at lm_head skipped: {feasibility.reason()}', flush=True)
    del unembedding
    for layer in (LATE_LAYER, MIDDLE_LAYER):
        protected_keys = two_layer.contraction_keys(
            setting.model, layer, setting.protected
        )
        analytical_record(
            setting,
            results,
            f'projected Gauss–Newton at c_proj {layer}',
            gauss_newton_solver(setting, layer, protected_keys),
            f'{two_layer.COMPETITOR_COUNT} competitors watched',
        )
        if layer == MIDDLE_LAYER:
            analytical_record(
                setting,
                results,
                'ROME-style closed form at c_proj 6',
                rome_solver(setting, protected_keys),
                'target found by the margin-stopped ROME search',
            )


@dataclass(frozen=True)
class SlotProblem:
    slot_set: SlotSet
    edit_inputs: tuple[tuned_finetuning.CachedSuffixInputs, ...]
    protected_inputs: tuple[tuned_finetuning.CachedSuffixInputs, ...]


def slot_problem(setting: Setting, slot_set: SlotSet) -> SlotProblem:
    layer = slot_set.layer()
    problem = SlotProblem(
        slot_set=slot_set,
        edit_inputs=tuple(
            tuned_finetuning.cached_suffix_inputs(
                setting.model, layer, prompt.unsqueeze(0)
            )
            for prompt in setting.edit_prompts()
        ),
        protected_inputs=tuple(
            tuned_finetuning.cached_suffix_inputs(setting.model, layer, batch)
            for batch in setting.protected_batches
        ),
    )
    with torch.no_grad():
        suffix_difference = max(
            float(
                (
                    tuned_finetuning.suffix_logits(
                        setting.model,
                        inputs,
                        torch.zeros(inputs.keys.shape[-1], inputs.stream.shape[-1]),
                        None,
                    )
                    - reference
                )
                .abs()
                .max()
            )
            for inputs, reference in zip(
                problem.protected_inputs, setting.protected_references
            )
        )
    print(
        f'{slot_set.value}: largest difference of the cached suffix from the whole '
        f'model at the protected positions {suffix_difference:.1e}',
        flush=True,
    )
    return problem


@dataclass(frozen=True)
class SlotChanges:
    layer: int
    contraction: torch.Tensor
    unembedding: torch.Tensor | None

    def trainable(self) -> tuple[torch.Tensor, ...]:
        return (
            (self.contraction,)
            if self.unembedding is None
            else (self.contraction, self.unembedding)
        )

    def deltas(self) -> tuple[SlotDelta, ...]:
        contraction = (contraction_delta(self.layer, self.contraction.detach()),)
        return (
            contraction
            if self.unembedding is None
            else (*contraction, unembedding_delta(self.unembedding.detach()))
        )


def zero_slot_changes(setting: Setting, slot_set: SlotSet) -> SlotChanges:
    contraction = setting.model.transformer.h[slot_set.layer()].mlp.c_proj.weight
    return SlotChanges(
        layer=slot_set.layer(),
        contraction=torch.zeros_like(contraction).requires_grad_(True),
        unembedding=(
            torch.zeros_like(setting.model.lm_head.weight).requires_grad_(True)
            if slot_set is SlotSet.LATE
            else None
        ),
    )


def slot_edit_logits(
    setting: Setting, problem: SlotProblem, changes: SlotChanges
) -> Callable[[], torch.Tensor]:
    return lambda: torch.cat(
        [
            tuned_finetuning.suffix_logits(
                setting.model, inputs, changes.contraction, changes.unembedding
            )[0, -1:]
            for inputs in problem.edit_inputs
        ]
    )


def slot_protected_pass(
    setting: Setting, problem: SlotProblem, changes: SlotChanges
) -> tuned_finetuning.ProtectedPass:
    return tuned_finetuning.ProtectedPass(
        batch_logits=lambda index: tuned_finetuning.suffix_logits(
            setting.model,
            problem.protected_inputs[index],
            changes.contraction,
            changes.unembedding,
        ),
        references=setting.protected_references,
        position_count=setting.protected_position_count(),
    )


def no_constraint() -> None:
    return None


def slot_record(
    setting: Setting,
    results: pathlib.Path,
    method: str,
    hyperparameters: dict[str, float],
    problem: SlotProblem,
    changes: SlotChanges,
    protected: tuned_finetuning.ProtectedPass | None,
    after_step: Callable[[], None],
    settings: tuned_finetuning.TrainingSettings,
) -> SweepRecord:
    reset_peak_memory()
    run = tuned_finetuning.trained_until_specification(
        changes.trainable(),
        slot_edit_logits(setting, problem, changes),
        setting.targets,
        setting.specification,
        protected,
        after_step,
        settings,
    )
    return appended(
        results,
        SweepRecord(
            sentences=setting.sentences,
            margin=setting.specification.margin,
            method=method,
            hyperparameters=hyperparameters,
            steps=run.steps,
            steps_to_specification=run.steps_to_specification,
            slot_change_norms=change_norms(changes.deltas()),
            seconds=run.seconds,
            peak_gigabytes=peak_gigabytes(),
            notes=f'final training divergence {run.final_protected_divergence:.1e}',
            metrics=measured_deltas(setting, changes.deltas()),
        ),
    )


def penalised_settings(
    learning_rate: float, penalty: float
) -> tuned_finetuning.TrainingSettings:
    return tuned_finetuning.TrainingSettings(
        learning_rate=learning_rate,
        learning_rate_decay=1.0,
        step_limit=STEP_LIMIT,
        penalty=tuned_finetuning.constant_penalty(penalty),
        edit_loss=tuned_finetuning.EditLoss.MARGIN_HINGE,
        stopping_rule=tuned_finetuning.StoppingRule.SPECIFICATION_MET,
        protected_tolerance=PROTECTED_TOLERANCE,
    )


def descending_learning_rates(
    setting: Setting,
    learning_rates: Sequence[float],
    run: Callable[[float], SweepRecord],
) -> list[SweepRecord]:
    '''The runs from the largest learning rate down, ending after the first run
    that does not meet the specification within the step limit, since a smaller
    learning rate takes more steps.'''
    records = []
    for learning_rate in sorted(learning_rates, reverse=True):
        records.append(run(learning_rate))
        if not records[-1].meets_specification(len(setting.edits)):
            break
    return records


def coordinate_search(
    setting: Setting, grid: SweepGrid, run: Callable[[float, float], SweepRecord]
) -> SweepRecord:
    '''The learning rates at `FIRST_STAGE_PENALTY`, from the largest down as
    `descending_learning_rates` runs them, then the other penalties at the
    learning rate selected among them. A grid of one penalty runs its learning
    rates at that penalty.'''
    first_penalty = (
        grid.constraint_values[0]
        if len(grid.constraint_values) == 1
        else FIRST_STAGE_PENALTY
    )
    first_stage = descending_learning_rates(
        setting,
        grid.learning_rates,
        lambda learning_rate: run(learning_rate, first_penalty),
    )
    chosen = selected(first_stage, len(setting.edits))
    learning_rate = chosen.hyperparameters['learning rate']
    second_stage = [
        run(learning_rate, penalty)
        for penalty in grid.constraint_values
        if penalty != first_penalty
    ]
    best = selected([*first_stage, *second_stage], len(setting.edits))
    print(f'selected {best.method} [{best.describe_hyperparameters()}]\n', flush=True)
    return best


def run_penalised_slots(
    setting: Setting, results: pathlib.Path, grid_of: GridOf, slot_set: SlotSet
) -> None:
    problem = slot_problem(setting, slot_set)
    method = f'{slot_set.value}, KL penalty'

    def run(learning_rate: float, penalty: float) -> SweepRecord:
        changes = zero_slot_changes(setting, slot_set)
        return slot_record(
            setting,
            results,
            method,
            {'learning rate': learning_rate, 'λ': penalty},
            problem,
            changes,
            slot_protected_pass(setting, problem, changes),
            no_constraint,
            penalised_settings(learning_rate, penalty),
        )

    coordinate_search(setting, grid_of(method), run)


def run_ft_l(setting: Setting, results: pathlib.Path, grid_of: GridOf) -> None:
    '''FT-L of Meng et al. 2022, arXiv:2202.05262v5, Appendix E.1, page 25, read
    on 2026-12-02: Adam on the `c_proj` of one layer against the negative
    log-likelihood of the target, with every weight clamped to within `ε` of its
    unedited value after each step. The paper stops at a loss of 0.03 and here
    the run stops when the margin is met.'''
    problem = slot_problem(setting, SlotSet.MIDDLE)
    grid = grid_of(FT_L_METHOD)
    for bound in grid.constraint_values:

        def run(learning_rate: float, bound: float = bound) -> SweepRecord:
            changes = zero_slot_changes(setting, SlotSet.MIDDLE)

            def clamp() -> None:
                with torch.no_grad():
                    changes.contraction.clamp_(-bound, bound)

            return slot_record(
                setting,
                results,
                FT_L_METHOD,
                {'learning rate': learning_rate, 'ε': bound},
                problem,
                changes,
                None,
                clamp,
                tuned_finetuning.TrainingSettings(
                    learning_rate=learning_rate,
                    learning_rate_decay=1.0,
                    step_limit=STEP_LIMIT,
                    penalty=tuned_finetuning.constant_penalty(0.0),
                    edit_loss=tuned_finetuning.EditLoss.TARGET_NEGATIVE_LOG_LIKELIHOOD,
                    stopping_rule=tuned_finetuning.StoppingRule.SPECIFICATION_MET,
                    protected_tolerance=PROTECTED_TOLERANCE,
                ),
            )

        descending_learning_rates(setting, grid.learning_rates, run)


def without_fixed_unembedding(
    changes: SlotChanges, unembedding_complement: torch.Tensor
) -> SlotChanges:
    '''The changes without the change of `lm_head` when the protected keys of
    `lm_head` span every input direction, so that the projection holds it at
    zero.'''
    if unembedding_complement.shape[1] > 0:
        return changes
    return SlotChanges(
        layer=changes.layer, contraction=changes.contraction, unembedding=None
    )


def orthonormal_protected_basis(keys: torch.Tensor) -> torch.Tensor:
    return structured_jacobian.orthonormal_row_space(keys).float()


def run_projected(setting: Setting, results: pathlib.Path, grid_of: GridOf) -> None:
    '''Each gradient of a slot is projected onto the orthogonal complement of
    the span of its protected keys before the Adam step, and the change is
    projected again after it, because Adam rescales each entry.'''
    unembedding_complement = tuned_finetuning.orthonormal_complement(
        structured_jacobian.orthonormal_row_space(
            torch.cat(
                [
                    pretrained_edits.unembedding_keys(setting.model, sequence).double()
                    for sequence in setting.protected
                ]
            )
        )
    ).float()
    for slot_set in SlotSet:
        problem = slot_problem(setting, slot_set)
        contraction_basis = orthonormal_protected_basis(
            two_layer.contraction_keys(
                setting.model, slot_set.layer(), setting.protected
            )
        )
        print(
            f'{slot_set.value}: protected key rank c_proj {contraction_basis.shape[1]}, '
            f'free lm_head input directions {unembedding_complement.shape[1]}',
            flush=True,
        )

        method = f'projected gradient, {slot_set.value}'

        def run(learning_rate: float) -> SweepRecord:
            changes = without_fixed_unembedding(
                zero_slot_changes(setting, slot_set), unembedding_complement
            )
            changes.contraction.register_hook(
                lambda gradient: (
                    tuned_finetuning.removed_protected_component_of_contraction(
                        gradient, contraction_basis
                    )
                )
            )
            if changes.unembedding is not None:
                changes.unembedding.register_hook(
                    lambda gradient: tuned_finetuning.kept_in_complement_of_unembedding(
                        gradient, unembedding_complement
                    )
                )

            def project() -> None:
                with torch.no_grad():
                    changes.contraction.copy_(
                        tuned_finetuning.removed_protected_component_of_contraction(
                            changes.contraction, contraction_basis
                        )
                    )
                    if changes.unembedding is not None:
                        changes.unembedding.copy_(
                            tuned_finetuning.kept_in_complement_of_unembedding(
                                changes.unembedding, unembedding_complement
                            )
                        )

            return slot_record(
                setting,
                results,
                method,
                {'learning rate': learning_rate},
                problem,
                changes,
                None,
                project,
                penalised_settings(learning_rate, 0.0),
            )

        descending_learning_rates(setting, grid_of(method).learning_rates, run)


def run_schedule(setting: Setting, results: pathlib.Path, grid_of: GridOf) -> None:
    '''The penalty grows tenfold and the learning rate halves every
    `SCHEDULE_INTERVAL` steps, and a run stops once the specification holds and
    the protected divergence is below `PROTECTED_TOLERANCE`. A run reaching the
    step limit keeps the step that met the specification with the smallest
    protected divergence. The schedule runs at `c_proj 6` alone, because each
    run takes the full `STEP_LIMIT` steps unless it reaches the tolerance.'''
    for slot_set in SCHEDULE_SLOT_SETS:
        problem = slot_problem(setting, slot_set)
        method = f'increasing penalty, {slot_set.value}'
        grid = grid_of(method)
        for initial, learning_rate in itertools.product(
            grid.constraint_values, grid.learning_rates
        ):
            changes = zero_slot_changes(setting, slot_set)
            slot_record(
                setting,
                results,
                method,
                {'initial learning rate': learning_rate, 'initial λ': initial},
                problem,
                changes,
                slot_protected_pass(setting, problem, changes),
                no_constraint,
                tuned_finetuning.TrainingSettings(
                    learning_rate=learning_rate,
                    learning_rate_decay=SCHEDULE_LEARNING_RATE_DECAY,
                    step_limit=STEP_LIMIT,
                    penalty=tuned_finetuning.PenaltySchedule(
                        initial=initial,
                        growth=SCHEDULE_GROWTH,
                        interval=SCHEDULE_INTERVAL,
                    ),
                    edit_loss=tuned_finetuning.EditLoss.MARGIN_HINGE,
                    stopping_rule=tuned_finetuning.StoppingRule.SPECIFICATION_MET_AND_PROTECTED,
                    protected_tolerance=PROTECTED_TOLERANCE,
                ),
            )
        del problem


def every_parameter_record(
    setting: Setting,
    results: pathlib.Path,
    original: dict[str, torch.Tensor],
    learning_rate: float,
    penalty: float,
) -> SweepRecord:
    model = setting.model
    reset_peak_memory()
    model.requires_grad_(True)
    run = tuned_finetuning.trained_until_specification(
        tuple(model.parameters()),
        lambda: torch.cat(
            [
                model(prompt.unsqueeze(0)).logits[0, -1:]
                for prompt in setting.edit_prompts()
            ]
        ),
        setting.targets,
        setting.specification,
        tuned_finetuning.ProtectedPass(
            batch_logits=lambda index: model(setting.protected_batches[index]).logits,
            references=setting.protected_references,
            position_count=setting.protected_position_count(),
        ),
        no_constraint,
        penalised_settings(learning_rate, penalty),
    )
    model.requires_grad_(False)
    model.zero_grad(set_to_none=True)
    norms = {
        name: float((parameter.detach().double() - original[name].double()).norm())
        for name, parameter in model.named_parameters()
    }
    largest = sorted(norms.items(), key=lambda item: -item[1])[:3]
    metrics = measured(setting)
    peak = peak_gigabytes()
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            parameter.copy_(original[name])
    return appended(
        results,
        SweepRecord(
            sentences=setting.sentences,
            margin=setting.specification.margin,
            method=EVERY_PARAMETER_METHOD,
            hyperparameters={'learning rate': learning_rate, 'λ': penalty},
            steps=run.steps,
            steps_to_specification=run.steps_to_specification,
            slot_change_norms=norms,
            seconds=run.seconds,
            peak_gigabytes=peak,
            notes='largest changes '
            + ', '.join(f'{name} {norm:.3f}' for name, norm in largest),
            metrics=metrics,
        ),
    )


def run_every_parameter(
    setting: Setting, results: pathlib.Path, grid_of: GridOf
) -> None:
    original = {
        name: parameter.detach().clone()
        for name, parameter in setting.model.named_parameters()
    }
    coordinate_search(
        setting,
        grid_of(EVERY_PARAMETER_METHOD),
        lambda learning_rate, penalty: every_parameter_record(
            setting, results, original, learning_rate, penalty
        ),
    )


SELECTED_HEADER = (
    'method',
    'selected',
    'edits met',
    'p(target)',
    'paraphrase top-1',
    'paraphrase p(target)',
    'max protected logit change',
    'protected mean KL',
    'held-out mean KL',
    'held-out max KL',
    '‖Δθ‖ per slot',
    '‖Δθ‖ total',
    'steps (to specification)',
    'seconds',
    'peak GB',
    'validation score',
)
SELECTED_SLOT_COUNT = 3


def slot_norms_text(record: SweepRecord) -> str:
    largest = sorted(record.slot_change_norms.items(), key=lambda item: -item[1])
    shown = ', '.join(
        f'{name} {norm:.3f}' for name, norm in largest[:SELECTED_SLOT_COUNT]
    )
    return shown + (
        f', {len(largest) - SELECTED_SLOT_COUNT} more'
        if len(largest) > SELECTED_SLOT_COUNT
        else ''
    )


def selected_row(
    record: SweepRecord, edit_count: int, paraphrase_count: int
) -> tuple[str, ...]:
    metrics = record.metrics
    return (
        record.method,
        record.describe_hyperparameters() or '-',
        f'{metrics.edits_met}/{edit_count}',
        f'{metrics.mean_target_probability:.3f}',
        f'{metrics.paraphrases_top_one}/{paraphrase_count}',
        f'{metrics.mean_paraphrase_probability:.3f}',
        f'{metrics.protected_largest_logit_change:.1e}',
        f'{metrics.protected_mean_divergence:.1e}',
        f'{metrics.held_out_mean_divergence:.1e}',
        f'{metrics.held_out_largest_divergence:.1e}',
        slot_norms_text(record),
        f'{record.total_change_norm():.3f}',
        f'{record.steps} ({record.steps_to_specification})',
        f'{record.seconds:.1f}',
        f'{record.peak_gigabytes:.2f}',
        f'{metrics.validation_score():.1e}',
    )


def pareto_front(records: Sequence[SweepRecord]) -> list[SweepRecord]:
    '''The records no other record improves on in both the protected and the
    held-out mean divergence.'''

    def dominated(record: SweepRecord) -> bool:
        return any(
            other.metrics.protected_mean_divergence
            <= record.metrics.protected_mean_divergence
            and other.metrics.held_out_mean_divergence
            <= record.metrics.held_out_mean_divergence
            and other is not record
            and (
                other.metrics.protected_mean_divergence,
                other.metrics.held_out_mean_divergence,
            )
            != (
                record.metrics.protected_mean_divergence,
                record.metrics.held_out_mean_divergence,
            )
            for other in records
        )

    return sorted(
        (record for record in records if not dominated(record)),
        key=lambda record: record.metrics.protected_mean_divergence,
    )


EDIT_COUNT = len(surgery.EDITS)
PARAPHRASE_COUNT = sum(len(edit.paraphrases) for edit in surgery.EDITS)


def print_summary(results: pathlib.Path) -> None:
    records = [
        record_from_json(json.loads(line))
        for line in results.read_text().splitlines()
        if line
    ]
    settings = sorted({(record.sentences, record.margin) for record in records})
    for sentences, margin in settings:
        here = [
            record
            for record in records
            if (record.sentences, record.margin) == (sentences, margin)
        ]
        methods = list(dict.fromkeys(record.method for record in here))
        print(f'## {sentences} protected sentences, margin {margin:g}\n')
        surgery.table(
            SELECTED_HEADER,
            [
                selected_row(
                    selected(
                        [record for record in here if record.method == method],
                        EDIT_COUNT,
                    ),
                    EDIT_COUNT,
                    PARAPHRASE_COUNT,
                )
                for method in methods
            ],
        )
        print('Sweep')
        surgery.table(
            (
                'method',
                'hyperparameters',
                'edits met',
                'steps (to specification)',
                'validation score',
                'protected mean KL',
                'held-out mean KL',
                '‖Δθ‖ total',
                'seconds',
            ),
            [
                (
                    record.method,
                    record.describe_hyperparameters() or '-',
                    f'{record.metrics.edits_met}/{EDIT_COUNT}',
                    f'{record.steps} ({record.steps_to_specification})',
                    f'{record.metrics.validation_score():.1e}',
                    f'{record.metrics.protected_mean_divergence:.1e}',
                    f'{record.metrics.held_out_mean_divergence:.1e}',
                    f'{record.total_change_norm():.3f}',
                    f'{record.seconds:.1f}',
                )
                for record in here
            ],
        )
        meeting = [record for record in here if record.meets_specification(EDIT_COUNT)]
        print(
            f'Pareto front of protected against held-out mean KL over the '
            f'{len(meeting)} configurations meeting the specification'
        )
        surgery.table(
            (
                'method',
                'hyperparameters',
                'protected mean KL',
                'held-out mean KL',
                'max protected logit change',
            ),
            [
                (
                    record.method,
                    record.describe_hyperparameters() or '-',
                    f'{record.metrics.protected_mean_divergence:.1e}',
                    f'{record.metrics.held_out_mean_divergence:.1e}',
                    f'{record.metrics.protected_largest_logit_change:.1e}',
                )
                for record in pareto_front(meeting)
            ],
        )
        print(
            'Per method, the smallest protected mean KL among configurations meeting the '
            'specification, and the held-out mean KL at that configuration'
        )
        surgery.table(
            (
                'method',
                'configurations meeting',
                'smallest protected mean KL',
                'held-out mean KL there',
            ),
            [
                (
                    method,
                    f'{len(found)}/{sum(record.method == method for record in here)}',
                    *(
                        (
                            f'{best.metrics.protected_mean_divergence:.1e}',
                            f'{best.metrics.held_out_mean_divergence:.1e}',
                        )
                        if (
                            best := min(
                                found,
                                key=lambda record: (
                                    record.metrics.protected_mean_divergence
                                ),
                                default=None,
                            )
                        )
                        else ('-', '-')
                    ),
                )
                for method in methods
                for found in [[record for record in meeting if record.method == method]]
            ],
        )
    print(
        f'{len(records)} configurations, {sum(record.seconds for record in records):.0f} s '
        f'of training and solving, largest peak resident memory '
        f'{max(record.peak_gigabytes for record in records):.2f} GB'
    )


def main(
    cache_folder: str,
    part: ExperimentPart,
    sentences: int,
    margin: float,
    results: pathlib.Path,
    scope: SweepScope,
) -> None:
    torch.manual_seed(0)
    grid_of = grid_source(scope, results)
    started = time.perf_counter()
    setting = loaded_setting(cache_folder, sentences, margin)
    print(
        f'part {part.value}, {scope.value} sweep, {sentences} protected sentences, '
        f'{setting.protected_position_count()} positions, margin {margin:g}\n',
        flush=True,
    )
    match part:
        case ExperimentPart.ANALYTICAL:
            run_analytical(setting, results)
        case ExperimentPart.EVERY_PARAMETER:
            run_every_parameter(setting, results, grid_of)
        case ExperimentPart.LATE_SLOTS:
            run_penalised_slots(setting, results, grid_of, SlotSet.LATE)
        case ExperimentPart.MIDDLE_SLOT:
            run_penalised_slots(setting, results, grid_of, SlotSet.MIDDLE)
        case ExperimentPart.FT_L:
            run_ft_l(setting, results, grid_of)
        case ExperimentPart.PROJECTED:
            run_projected(setting, results, grid_of)
        case ExperimentPart.SCHEDULE:
            run_schedule(setting, results, grid_of)
    print(
        f'total {time.perf_counter() - started:.0f} s, peak resident memory of the '
        f'process {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.1f} GB\n',
        flush=True,
    )


if __name__ == '__main__':
    if sys.argv[1] == 'summary':
        print_summary(pathlib.Path(sys.argv[2]))
    else:
        main(
            sys.argv[1],
            ExperimentPart(sys.argv[2]),
            int(sys.argv[3]),
            float(sys.argv[4]),
            pathlib.Path(sys.argv[5]),
            SweepScope(sys.argv[6]),
        )
