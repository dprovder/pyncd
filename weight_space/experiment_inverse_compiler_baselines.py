# Claude Opus 5.5, effort 10.
'''Phase 4 of the inverse compiler: the remaining baselines on GPT-2 small, and the
compiler with one part removed at a time, on GPT-2 small and on the small models.

    python weight_space/experiment_inverse_compiler_baselines.py <part> [options]

`<part>` is a value of `ExperimentPart`, and each part can be run on its own. The
options are listed by `--help`. The GPT-2 parts append one JSON record per
configuration to `--records`, in the form of
`experiment_gpt2_tuned_baselines.SweepRecord`, and a part skips a configuration
whose record is already there, so a stopped part resumes. Observations that are no
configuration of an edit, such as a refusal or a solver comparison, go to
`--observations` as JSON lines. `summary` prints the tables from both files and
from `--prior`, the records of the tuned sweep of 2026-12-02.

The model, the five edits, the protected, held-out and validation sentences, the
metrics, the margin specification and the selection rule are those of
`weight_space/experiment_gpt2_tuned_baselines.py`: among the configurations of a
method that meet the specification, the one with the smallest sum of the mean
validation divergences is selected, and test metrics are reported for it.

The parts are these.

- `penalty`: the KL penalty at `c_proj 6` and at `c_proj 11` + `lm_head` with λ
  beyond the grid of the sweep. A larger λ is not run once no learning rate meets
  the specification at a smaller one.
- `augmented-lagrangian`: `tuned_finetuning.trained_by_augmented_lagrangian` at
  `c_proj 6`, with multipliers on the weighted protected log-probabilities or on
  the divergence at each protected position.
- `covariance`: the second moments of the `c_proj` keys of layers 3 to 6 over
  WikiText, for ROME and MEMIT.
- `rome` and `memit`: `rank_one_memory_edits`, calibrated to the margin as the
  analytical edits of the sweep were.
- `compiled-margin`: the edit at `lm_head` compiled by `compile_inverse_problem`
  from the margin and from the whole target, and the margin edit at `c_proj 11`
  and `c_proj 6` by sequential quadratic programs on the linearised margins of a
  working set of violated competitors.
- `hand-keys`: projected-gradient fine-tuning at `c_proj 6` with the derived keys
  and with keys a person could plausibly supply, and the closed form at
  `lm_head` solved with no feasibility test.
- `row-solvers`: one linearised step at `c_proj 11`, solved in the dual with the
  derived Kronecker factor and by LSQR on Jacobian–vector products of every
  protected logit, with and without a preconditioner from the keys.
- `small-models`: the ablations of `compiler_ablations` on every architecture of
  `architecture_expressions`.

The log is `obsidian/00-meta/logs/2026-12-03 Inverse Compiler Baselines and Ablations.md`.

The folder of this file is taken off the import path, because its `algebra`
folder would otherwise hide the package's top-level `algebra`.
'''
import argparse
import itertools
import json
import math
import pathlib
import resource
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, replace
from enum import Enum

FEATURE_FOLDER = pathlib.Path(__file__).resolve().parent
sys.path = [str(FEATURE_FOLDER.parent),
            *(entry for entry in sys.path
              if pathlib.Path(entry or '.').resolve() != FEATURE_FOLDER)]

import numpy  # noqa: E402
import scipy.sparse.linalg  # noqa: E402
import torch  # noqa: E402
import transformers  # noqa: E402

import construction_helpers as ch  # noqa: E402, F401
import data_structure.Category as cat  # noqa: E402
import data_structure.Operators as ops  # noqa: E402
import weight_space.algebra.factored_upstream_edit as factored_upstream_edit  # noqa: E402
import weight_space.algebra.pretrained_edits as pretrained_edits  # noqa: E402
import weight_space.algebra.pretrained_gpt2_weights as pretrained_gpt2_weights  # noqa: E402
import weight_space.algebra.rank_one_memory_edits as rank_one_memory_edits  # noqa: E402
import weight_space.algebra.structured_jacobian as structured_jacobian  # noqa: E402
import weight_space.algebra.tuned_finetuning as tuned_finetuning  # noqa: E402
import weight_space.experiment_gpt2_tuned_baselines as experiment_gpt2_tuned_baselines  # noqa: E402
import weight_space.inverse_compiler.algebra.architecture_expressions as architecture_expressions  # noqa: E402
import weight_space.inverse_compiler.algebra.compiler_ablations as compiler_ablations  # noqa: E402
import weight_space.inverse_compiler.algebra.least_norm_programs as least_norm_programs  # noqa: E402
import weight_space.inverse_compiler.data_structure.inverse_problem as inverse_problem  # noqa: E402
import weight_space.inverse_compiler.data_structure.solution_program as solution_program  # noqa: E402

baselines = experiment_gpt2_tuned_baselines
surgery = baselines.surgery
two_layer = baselines.two_layer
SlotSet = baselines.SlotSet
SweepRecord = baselines.SweepRecord

THREAD_COUNT = 4
EXTENDED_PENALTIES = (1e3, 1e4, 1e5)
EXTENDED_PENALTY_LEARNING_RATES = {SlotSet.MIDDLE: (3e-4,), SlotSet.LATE: (3e-4,)}
AUGMENTED_LAGRANGIAN_GRID = (
    (tuned_finetuning.ProtectedConstraint.WEIGHTED_LOG_PROBABILITY_CHANGE, 1e-3),
    (tuned_finetuning.ProtectedConstraint.WEIGHTED_LOG_PROBABILITY_CHANGE, 3e-4),
    (tuned_finetuning.ProtectedConstraint.POSITION_DIVERGENCE, 3e-4),
)
AUGMENTED_LAGRANGIAN_INNER_STEPS = 25
AUGMENTED_LAGRANGIAN_INITIAL_PENALTY = 10.0
AUGMENTED_LAGRANGIAN_GROWTH = 10.0
AUGMENTED_LAGRANGIAN_REQUIRED_DECREASE = 0.25
AUGMENTED_LAGRANGIAN_METHOD = 'augmented Lagrangian, c_proj 6'
COVARIANCE_LAYERS = (3, 4, 5, 6)
COVARIANCE_TOKENS = 100_000
COVARIANCE_SEQUENCE_LENGTH = 256
COVARIANCE_BATCH = 8
ROME_LAYERS = (4, 6)
ROME_SLOT_LAYER = 6
MEMIT_LAYERS = (3, 4, 5, 6)
MEMIT_COVARIANCE_WEIGHTS = (1.5e3, 1.5e4, 1.5e5)
MEMIT_METHOD = 'MEMIT, c_proj 3 to 6'
PREFIX_SEED = 0
MARGIN_WORKING_ADDITIONS = 32
MARGIN_ITERATION_LIMIT = 80
MARGIN_HALVING_LIMIT = 12
HAND_KEY_LEARNING_RATE = 3e-4
ROW_SOLVER_LAYER = 11
ROW_SOLVER_LSQR_ITERATIONS = 100
SELECTION_SENTENCES = 150
SELECTION_MARGIN = 2.0


class ExperimentPart(Enum):
    PENALTY = 'penalty'
    AUGMENTED_LAGRANGIAN = 'augmented-lagrangian'
    COVARIANCE = 'covariance'
    ROME = 'rome'
    MEMIT = 'memit'
    COMPILED_MARGIN = 'compiled-margin'
    HAND_KEYS = 'hand-keys'
    ROW_SOLVERS = 'row-solvers'
    SMALL_MODELS = 'small-models'
    SUMMARY = 'summary'


class Scope(Enum):
    '''`FULL` runs the grid of a part. `SELECTED` runs the configuration of each
    method selected at 150 sentences and margin 2.'''
    FULL = 'full'
    SELECTED = 'selected'


def records_in(path: pathlib.Path) -> list[SweepRecord]:
    return ([baselines.record_from_json(json.loads(line))
             for line in path.read_text().splitlines() if line] if path.exists() else [])


@dataclass(frozen=True)
class Files:
    records: pathlib.Path
    observations: pathlib.Path
    prior: pathlib.Path | None

    def records_of_this_experiment(self) -> list[SweepRecord]:
        return records_in(self.records)

    def every_record(self) -> list[SweepRecord]:
        return self.records_of_this_experiment() + (
            records_in(self.prior) if self.prior is not None else [])

    def observe(self, entry: dict[str, object]) -> None:
        with self.observations.open('a') as file:
            file.write(json.dumps(entry) + '\n')
        print('  ' + json.dumps(entry), flush=True)


def existing(files: Files, setting: baselines.Setting, method: str,
             hyperparameters: dict[str, float]) -> SweepRecord | None:
    return next((record for record in files.every_record()
                 if (record.sentences, record.margin, record.method, record.hyperparameters)
                 == (setting.sentences, setting.specification.margin, method,
                     hyperparameters)), None)


def recorded_once(files: Files, setting: baselines.Setting, method: str,
                  hyperparameters: dict[str, float],
                  run: Callable[[], SweepRecord]) -> SweepRecord:
    '''The record of the configuration, run only when the records lack it.'''
    found = existing(files, setting, method, hyperparameters)
    if found is not None:
        print(f'{method} [{found.describe_hyperparameters()}] already recorded', flush=True)
        return found
    return run()


def selected_hyperparameters(files: Files, method: str) -> dict[str, float]:
    candidates = [record for record in files.every_record()
                  if (record.sentences, record.margin, record.method)
                  == (SELECTION_SENTENCES, SELECTION_MARGIN, method)]
    if not candidates:
        raise LookupError(f'no record of {method!r} at {SELECTION_SENTENCES} sentences '
                          f'and margin {SELECTION_MARGIN:g}')
    return baselines.selected(candidates, len(surgery.EDITS)).hyperparameters


def penalty_record(setting: baselines.Setting, files: Files, slot_set: SlotSet,
                   problem: baselines.SlotProblem, learning_rate: float,
                   penalty: float) -> SweepRecord:
    method = f'{slot_set.value}, KL penalty'
    hyperparameters = {'learning rate': learning_rate, 'λ': penalty}

    def run() -> SweepRecord:
        changes = baselines.zero_slot_changes(setting, slot_set)
        return baselines.slot_record(
            setting, files.records, method, hyperparameters, problem, changes,
            baselines.slot_protected_pass(setting, problem, changes), baselines.no_constraint,
            baselines.penalised_settings(learning_rate, penalty))
    return recorded_once(files, setting, method, hyperparameters, run)


def run_extended_penalty(setting: baselines.Setting, files: Files, scope: Scope) -> None:
    for slot_set in (SlotSet.MIDDLE, SlotSet.LATE):
        problem = baselines.slot_problem(setting, slot_set)
        if scope is Scope.SELECTED:
            chosen = selected_hyperparameters(files, f'{slot_set.value}, KL penalty')
            penalty_record(setting, files, slot_set, problem, chosen['learning rate'],
                           chosen['λ'])
            continue
        for penalty in EXTENDED_PENALTIES:
            records = [penalty_record(setting, files, slot_set, problem, learning_rate, penalty)
                       for learning_rate in EXTENDED_PENALTY_LEARNING_RATES[slot_set]]
            if not any(record.meets_specification(len(setting.edits)) for record in records):
                files.observe({'part': 'penalty', 'method': f'{slot_set.value}, KL penalty',
                               'pruned': f'λ above {penalty:g}, since no learning rate met '
                                         f'the specification at λ {penalty:g}'})
                break
        del problem


def augmented_lagrangian_record(setting: baselines.Setting, files: Files,
                                problem: baselines.SlotProblem,
                                constraint: tuned_finetuning.ProtectedConstraint,
                                learning_rate: float) -> SweepRecord:
    hyperparameters = {'learning rate': learning_rate,
                       'divergence constraint': float(
                           constraint is tuned_finetuning.ProtectedConstraint.POSITION_DIVERGENCE)}

    def run() -> SweepRecord:
        changes = baselines.zero_slot_changes(setting, SlotSet.MIDDLE)
        baselines.reset_peak_memory()
        outcome = tuned_finetuning.trained_by_augmented_lagrangian(
            changes.trainable(), baselines.slot_edit_logits(setting, problem, changes),
            setting.targets, setting.specification,
            baselines.slot_protected_pass(setting, problem, changes), baselines.no_constraint,
            tuned_finetuning.AugmentedLagrangianSettings(
                learning_rate=learning_rate, inner_steps=AUGMENTED_LAGRANGIAN_INNER_STEPS,
                step_limit=baselines.STEP_LIMIT,
                initial_penalty=AUGMENTED_LAGRANGIAN_INITIAL_PENALTY,
                penalty_growth=AUGMENTED_LAGRANGIAN_GROWTH,
                required_decrease=AUGMENTED_LAGRANGIAN_REQUIRED_DECREASE,
                constraint=constraint, protected_tolerance=baselines.PROTECTED_TOLERANCE))
        run_record = outcome.training
        return baselines.appended(files.records, SweepRecord(
            sentences=setting.sentences, margin=setting.specification.margin,
            method=AUGMENTED_LAGRANGIAN_METHOD, hyperparameters=hyperparameters,
            steps=run_record.steps, steps_to_specification=run_record.steps_to_specification,
            slot_change_norms=baselines.change_norms(changes.deltas()),
            seconds=run_record.seconds, peak_gigabytes=baselines.peak_gigabytes(),
            notes=(f'{constraint.value}; final training divergence '
                   f'{run_record.final_protected_divergence:.1e}; retained step '
                   f'{run_record.retained_step}; final ρ {outcome.final_penalty:g}; '
                   f'{outcome.multiplier_updates} multiplier updates; constraint norms '
                   + ', '.join(f'{norm:.1e}' for norm in outcome.constraint_norms)),
            metrics=baselines.measured_deltas(setting, changes.deltas())))
    return recorded_once(files, setting, AUGMENTED_LAGRANGIAN_METHOD, hyperparameters, run)


def run_augmented_lagrangian(setting: baselines.Setting, files: Files, scope: Scope) -> None:
    problem = baselines.slot_problem(setting, SlotSet.MIDDLE)
    grid = AUGMENTED_LAGRANGIAN_GRID
    if scope is Scope.SELECTED:
        chosen = selected_hyperparameters(files, AUGMENTED_LAGRANGIAN_METHOD)
        grid = ((tuned_finetuning.ProtectedConstraint.POSITION_DIVERGENCE
                 if chosen['divergence constraint'] else
                 tuned_finetuning.ProtectedConstraint.WEIGHTED_LOG_PROBABILITY_CHANGE,
                 chosen['learning rate']),)
    for constraint, learning_rate in grid:
        augmented_lagrangian_record(setting, files, problem, constraint, learning_rate)


def loaded_tokenizer(cache_folder: str) -> transformers.PreTrainedTokenizerBase:
    return transformers.GPT2TokenizerFast.from_pretrained(
        pretrained_gpt2_weights.HUGGING_FACE_REPOSITORY, cache_dir=cache_folder,
        revision=pretrained_gpt2_weights.HUGGING_FACE_COMMIT)


def run_covariance(setting: baselines.Setting, cache_folder: str, text_file: pathlib.Path,
                   covariance_file: pathlib.Path, files: Files) -> None:
    start = time.perf_counter()
    batches = rank_one_memory_edits.wikitext_token_batches(
        loaded_tokenizer(cache_folder), text_file, COVARIANCE_TOKENS,
        COVARIANCE_SEQUENCE_LENGTH, COVARIANCE_BATCH)
    moments = rank_one_memory_edits.contraction_key_second_moments(
        setting.model, COVARIANCE_LAYERS, batches)
    torch.save({layer: moment.float() for layer, moment in moments.items()}, covariance_file)
    files.observe({'part': 'covariance', 'tokens': sum(batch.numel() for batch in batches),
                   'layers': list(COVARIANCE_LAYERS), 'seconds': time.perf_counter() - start,
                   'smallest eigenvalue relative': {
                       layer: float(torch.linalg.eigvalsh(moment).min()
                                    / torch.linalg.eigvalsh(moment).max())
                       for layer, moment in moments.items()}})


def every_edit_context(setting: baselines.Setting, cache_folder: str
                       ) -> tuple[rank_one_memory_edits.EditContexts, ...]:
    tokenizer = loaded_tokenizer(cache_folder)
    prefixes = rank_one_memory_edits.generated_prefixes(setting.model, tokenizer, PREFIX_SEED)
    return tuple(rank_one_memory_edits.edit_contexts(tokenizer, edit, tokenised.target,
                                                     prefixes)
                 for edit, tokenised in zip(surgery.EDITS, setting.edits))


def loaded_second_moments(covariance_file: pathlib.Path) -> dict[int, torch.Tensor]:
    return {layer: moment.double()
            for layer, moment in torch.load(covariance_file).items()}


def contraction_weight(setting: baselines.Setting, layer: int) -> torch.nn.Parameter:
    return setting.model.transformer.h[layer].mlp.c_proj.weight


def rome_solver(setting: baselines.Setting,
                contexts: Sequence[rank_one_memory_edits.EditContexts], layer: int,
                second_moment: torch.Tensor) -> baselines.AnalyticalSolver:
    '''ROME applied to the five edits in sequence, each reading the model as the
    edits before it left it, with the model restored after.'''
    def solve(request: baselines.CalibrationRequest
              ) -> tuple[tuple[baselines.SlotDelta, ...], int]:
        weight = contraction_weight(setting, layer)
        original = weight.detach().clone()
        total = torch.zeros_like(original, dtype=torch.float64)
        steps = 0
        for context, margin in zip(contexts, request.margins):
            edit = rank_one_memory_edits.rome_change(setting.model, layer, context,
                                                     second_moment, margin)
            with torch.no_grad():
                weight.add_(edit.change.float())
            total += edit.change
            steps += edit.value_steps
        with torch.no_grad():
            weight.copy_(original)
        return (baselines.contraction_delta(layer, total),), steps
    return solve


def memit_solver(setting: baselines.Setting,
                 contexts: Sequence[rank_one_memory_edits.EditContexts],
                 second_moments: dict[int, torch.Tensor],
                 covariance_weight: float) -> baselines.AnalyticalSolver:
    def solve(request: baselines.CalibrationRequest
              ) -> tuple[tuple[baselines.SlotDelta, ...], int]:
        originals = {layer: contraction_weight(setting, layer).detach().clone()
                     for layer in MEMIT_LAYERS}
        targets = rank_one_memory_edits.memit_targets(setting.model, max(MEMIT_LAYERS),
                                                      contexts, request.margins)

        def apply_change(layer: int, change: torch.Tensor) -> None:
            with torch.no_grad():
                contraction_weight(setting, layer).add_(change.float())
        changes = rank_one_memory_edits.memit_changes(
            setting.model, MEMIT_LAYERS, contexts, targets, second_moments,
            covariance_weight, apply_change)
        with torch.no_grad():
            for layer, original in originals.items():
                contraction_weight(setting, layer).copy_(original)
        return (tuple(baselines.contraction_delta(layer, change)
                      for layer, change in sorted(changes.items())),
                sum(targets.value_steps))
    return solve


def located_record(setting: baselines.Setting, files: Files, method: str,
                   hyperparameters: dict[str, float], solve: baselines.AnalyticalSolver,
                   notes: str) -> SweepRecord:
    found = existing(files, setting, method, hyperparameters)
    if found is not None:
        return found
    record = baselines.analytical_record(setting, pathlib.Path('/dev/null'), method, solve,
                                         notes)
    return baselines.appended(files.records, replace(record, hyperparameters=hyperparameters))


def run_rome(setting: baselines.Setting, files: Files, cache_folder: str,
             covariance_file: pathlib.Path, scope: Scope) -> None:
    contexts = every_edit_context(setting, cache_folder)
    moments = loaded_second_moments(covariance_file)
    for layer in ROME_LAYERS if scope is Scope.FULL else (ROME_SLOT_LAYER,):
        located_record(setting, files, f'ROME, c_proj {layer}', {},
                       rome_solver(setting, contexts, layer, moments[layer]),
                       'sequential rank-one edits, key covariance from WikiText')


def run_memit(setting: baselines.Setting, files: Files, cache_folder: str,
              covariance_file: pathlib.Path, scope: Scope) -> None:
    contexts = every_edit_context(setting, cache_folder)
    moments = loaded_second_moments(covariance_file)
    weights = (MEMIT_COVARIANCE_WEIGHTS if scope is Scope.FULL
               else (selected_hyperparameters(files, MEMIT_METHOD)['λ'],))
    for weight in weights:
        located_record(setting, files, MEMIT_METHOD, {'λ': weight},
                       memit_solver(setting, contexts, moments, weight),
                       'targets at the residual stream after block 6, key covariance '
                       'from WikiText')


def unembedding_expression() -> cat.Morphism:
    positions, inputs, outputs = (cat.RawAxis.named('x'), cat.RawAxis.named('i'),
                                  cat.RawAxis.named('o'))
    return positions >> ops.Linear.template((inputs,), (outputs,), 'lm_head')


UNEMBEDDING_SLOT = pretrained_edits.single_linear_model(1, 1, 'lm_head').slot_names()[0]


@dataclass(frozen=True, eq=False)
class UnembeddingKeys:
    edit_keys: tuple[torch.Tensor, ...]
    protected_keys: torch.Tensor
    weight: torch.Tensor


def unembedding_keys(setting: baselines.Setting) -> UnembeddingKeys:
    model = setting.model
    return UnembeddingKeys(
        edit_keys=tuple(pretrained_edits.unembedding_keys(model, prompt)[-1:].double()
                        for prompt in setting.edit_prompts()),
        protected_keys=torch.cat([pretrained_edits.unembedding_keys(model, sequence).double()
                                  for sequence in setting.protected]),
        weight=model.lm_head.weight.detach().T.double())


class UnembeddingSpecification(Enum):
    MARGIN = 'margin over every other token'
    WHOLE_TARGET = 'whole raised target logits'


def unembedding_requirement(setting: baselines.Setting, keys: UnembeddingKeys,
                            specification: UnembeddingSpecification
                            ) -> inverse_problem.Requirement:
    edit_inputs = tuple((key,) for key in keys.edit_keys)
    margin = setting.specification.margin
    match specification:
        case UnembeddingSpecification.MARGIN:
            return inverse_problem.RankingMargin(
                inputs=edit_inputs, preferred_entries=tuple(int(t) for t in setting.targets),
                competing_entries=tuple(torch.arange(keys.weight.shape[1])
                                        for _ in edit_inputs),
                margin=margin)
        case UnembeddingSpecification.WHOLE_TARGET:
            return inverse_problem.ExactOutputEquality(
                inputs=edit_inputs,
                targets=tuple((pretrained_edits.raised_target_logits(
                    (key @ keys.weight)[0], int(target), margin)).unsqueeze(0)
                    for key, target in zip(keys.edit_keys, setting.targets)))


def compiled_unembedding(setting: baselines.Setting, files: Files, keys: UnembeddingKeys,
                         specification: UnembeddingSpecification) -> None:
    method = f'compiled at lm_head, {specification.value}'
    if existing(files, setting, method, {}) is not None:
        return
    baselines.reset_peak_memory()
    start = time.perf_counter()
    state = compiler_passes_compile(inverse_problem.InverseProblem(
        model=unembedding_expression(), decision_slots=frozenset({UNEMBEDDING_SLOT}),
        specification=inverse_problem.Specification(
            requirements=(unembedding_requirement(setting, keys, specification),),
            preservations=(inverse_problem.PreservationOnSamples(
                inputs=((keys.protected_keys,),)),)),
        sizes={'x': 1, 'i': keys.weight.shape[0], 'o': keys.weight.shape[1]},
        weights={UNEMBEDDING_SLOT: keys.weight}))
    seconds = time.perf_counter() - start
    result = state.state.result
    if isinstance(result, solution_program.Refusal):
        files.observe({'part': 'compiled-margin', 'sentences': setting.sentences,
                       'margin': setting.specification.margin, 'method': method,
                       'refused': result.ground.name,
                       'implication': None if result.implication is None
                       else result.implication.name,
                       'proves infeasibility': result.proves_infeasibility(),
                       'reason': result.reason, 'seconds': seconds,
                       'structural seconds': state.structural_seconds})
        return
    change = result.execute({UNEMBEDDING_SLOT: keys.weight})[UNEMBEDDING_SLOT] - keys.weight
    deltas = (baselines.unembedding_delta(change.T),)
    baselines.appended(files.records, SweepRecord(
        sentences=setting.sentences, margin=setting.specification.margin, method=method,
        hyperparameters={}, steps=0, steps_to_specification=None,
        slot_change_norms=baselines.change_norms(deltas), seconds=seconds,
        peak_gigabytes=baselines.peak_gigabytes(),
        notes=(f'structural passes {state.structural_seconds:.2f} s, feasibility and solve '
               f'{state.feasibility_and_solve_seconds:.1f} s, verification '
               f'{state.verification_seconds:.1f} s; {result.describe()}; '
               f'{result.steps[0].reason[-120:]}'),
        metrics=baselines.measured_deltas(setting, deltas)))


def compiler_passes_compile(problem: inverse_problem.InverseProblem
                            ) -> compiler_ablations.TimedCompilation:
    return compiler_ablations.timed_compilation(problem)


@dataclass(frozen=True)
class MarginProgramOutcome:
    weight_change: torch.Tensor
    iterations: int
    largest_violations: tuple[float, ...]
    working_competitors: tuple[int, ...]
    active_rows: int
    seconds: float


def margin_gaps(logits: torch.Tensor, token: int, margin: float) -> torch.Tensor:
    gaps = margin - (logits[token] - logits)
    gaps[token] = -math.inf
    return gaps


class MarginStepObjective(Enum):
    '''The norm minimised by each quadratic program of `margin_upstream_edit`. The
    programs of phase 3 minimise the norm of the step. A sequential quadratic
    program for the least-norm change minimises the norm of the change so far plus
    the step, whose linearised margins are the bounds raised by the margins of the
    change so far.'''
    STEP = 'step'
    TOTAL_CHANGE = 'total change'


MARGIN_METHODS = {MarginStepObjective.STEP: 'margin programs at c_proj {layer}',
                  MarginStepObjective.TOTAL_CHANGE:
                      'least-norm margin programs at c_proj {layer}'}


def margin_upstream_edit(setting: baselines.Setting, layer: int,
                         protected_keys: torch.Tensor,
                         objective: MarginStepObjective) -> MarginProgramOutcome:
    '''The sequential quadratic programs of
    `experiment_inverse_compiler_specifications.margin_upstream_edit` at any layer
    and margin: each iteration adds the most violated competitors of each prompt to
    its working set, linearises the margins of the working set in the `c_proj`
    output, and takes the step of the quadratic program on those rows whose
    objective is `objective`, halved until the largest violation over the whole
    vocabulary falls. It stops when that violation is below the tolerance of the
    specification.'''
    start = time.perf_counter()
    model, margin = setting.model, setting.specification.margin
    tokens = [int(target) for target in setting.targets]
    problem = factored_upstream_edit.upstream_problem(
        model, layer, tuple(factored_upstream_edit.WatchedEdit(
            prompt=prompt, watched_tokens=torch.tensor([token]),
            watched_targets=torch.zeros(1, dtype=torch.float64))
            for prompt, token in zip(setting.edit_prompts(), tokens)), protected_keys)
    key_gram = problem.key_gram()
    coefficients = torch.zeros(problem.edit_keys.shape[0], model.config.n_embd,
                               dtype=torch.float64)
    working = [torch.zeros(0, dtype=torch.long) for _ in tokens]

    def largest_violation(trial: torch.Tensor) -> tuple[float, list[torch.Tensor]]:
        gaps = []
        for edit, change, token in zip(problem.edits,
                                       factored_upstream_edit.output_changes(problem, trial),
                                       tokens):
            with torch.no_grad(), factored_upstream_edit.contraction_output_changed(
                    model, layer, change):
                logits = model(edit.prompt.unsqueeze(0)).logits[0, -1].double()
            gaps.append(margin_gaps(logits, token, margin))
        return max(float(gap.max()) for gap in gaps), gaps

    violation, gaps = largest_violation(coefficients)
    history, iterations, active = [violation], 0, 0
    tolerance = setting.specification.tolerance / 2
    while violation > tolerance and iterations < MARGIN_ITERATION_LIMIT:
        working = [torch.unique(torch.cat([current, gap.argsort(descending=True)[
            :MARGIN_WORKING_ADDITIONS][gap.sort(descending=True).values[
                :MARGIN_WORKING_ADDITIONS] > -tolerance]]))
            for current, gap in zip(working, gaps)]
        watched = tuple(factored_upstream_edit.WatchedEdit(
            prompt=edit.prompt, watched_tokens=torch.cat([torch.tensor([token]), competitors]),
            watched_targets=torch.zeros(1 + len(competitors), dtype=torch.float64))
            for edit, token, competitors in zip(problem.edits, tokens, working))
        jacobian = factored_upstream_edit.watched_jacobian(
            model, replace(problem, edits=watched), coefficients)
        difference_rows, bounds, row = [], [], 0
        for gap, competitors in zip(gaps, working):
            count = len(competitors)
            difference_rows.append(jacobian[row:row + 1].expand(count, -1, -1)
                                   - jacobian[row + 1:row + 1 + count])
            bounds.append(gap[competitors] + tolerance)
            row += 1 + count
        rows = torch.cat(difference_rows)
        bound = torch.cat(bounds)
        margins_so_far = (torch.einsum('rpw,pq,qw->r', rows, key_gram, coefficients)
                          if objective is MarginStepObjective.TOTAL_CHANGE
                          else torch.zeros_like(bound))
        multipliers = least_norm_programs.active_set_multipliers(
            factored_upstream_edit.dual_normal_matrix(rows, key_gram),
            bound + margins_so_far, torch.zeros_like(bound, dtype=torch.bool))
        active = int((multipliers > 0).sum())
        step = torch.einsum('rpw,r->pw', rows, multipliers) - (
            coefficients if objective is MarginStepObjective.TOTAL_CHANGE
            else torch.zeros_like(coefficients))
        for halving in range(MARGIN_HALVING_LIMIT):
            trial = coefficients + step / 2 ** halving
            trial_violation, trial_gaps = largest_violation(trial)
            if trial_violation < violation:
                coefficients, violation, gaps = trial, trial_violation, trial_gaps
                break
        else:
            break
        history.append(violation)
        iterations += 1
        print(f'  margin iteration {iterations}: largest violation {violation:.2e}, working '
              f'{[len(competitors) for competitors in working]}, active {active}', flush=True)
    return MarginProgramOutcome(
        weight_change=problem.projected_edit_keys.T @ coefficients, iterations=iterations,
        largest_violations=tuple(history),
        working_competitors=tuple(len(competitors) for competitors in working),
        active_rows=active, seconds=time.perf_counter() - start)


def run_compiled_margin(setting: baselines.Setting, files: Files, scope: Scope) -> None:
    '''The compiled unembedding runs at the full scope alone. The feasible set of a
    larger margin lies inside the feasible set of a smaller one, so a margin refused
    with a proof at margin 2 is refused at every larger margin.'''
    if scope is Scope.FULL:
        keys = unembedding_keys(setting)
        for specification in UnembeddingSpecification:
            compiled_unembedding(setting, files, keys, specification)
        del keys
    for objective, layer in itertools.product(MarginStepObjective,
                                              (baselines.LATE_LAYER, baselines.MIDDLE_LAYER)):
        method = MARGIN_METHODS[objective].format(layer=layer)
        if existing(files, setting, method, {}) is not None:
            continue
        baselines.reset_peak_memory()
        start = time.perf_counter()
        protected_keys = two_layer.contraction_keys(setting.model, layer, setting.protected)
        key_seconds = time.perf_counter() - start
        outcome = margin_upstream_edit(setting, layer, protected_keys, objective)
        deltas = (baselines.contraction_delta(layer, outcome.weight_change),)
        baselines.appended(files.records, SweepRecord(
            sentences=setting.sentences, margin=setting.specification.margin, method=method,
            hyperparameters={}, steps=outcome.iterations, steps_to_specification=None,
            slot_change_norms=baselines.change_norms(deltas),
            seconds=key_seconds + outcome.seconds, peak_gigabytes=baselines.peak_gigabytes(),
            notes=(f'protected keys {key_seconds:.1f} s; largest violation '
                   + ' -> '.join(f'{value:.2e}' for value in outcome.largest_violations)
                   + f'; working competitors {list(outcome.working_competitors)}; '
                     f'{outcome.active_rows} active rows; no calibration round'),
            metrics=baselines.measured_deltas(setting, deltas)))


class HandKeys(Enum):
    DERIVED = 'derived: the c_proj 6 input at every position of every protected sentence'
    LAST_POSITION = 'the c_proj 6 input at the last position of each protected sentence'
    ADJACENT_LAYER = 'the c_proj input of layer 5, one block early'


def hand_contraction_keys(setting: baselines.Setting, choice: HandKeys) -> torch.Tensor:
    layer = baselines.MIDDLE_LAYER
    match choice:
        case HandKeys.DERIVED:
            return two_layer.contraction_keys(setting.model, layer, setting.protected)
        case HandKeys.LAST_POSITION:
            return torch.cat([pretrained_edits.contraction_keys(
                setting.model, layer, sequence)[-1:].double()
                for sequence in setting.protected])
        case HandKeys.ADJACENT_LAYER:
            return two_layer.contraction_keys(setting.model, layer - 1, setting.protected)


def projected_gradient_record(setting: baselines.Setting, files: Files,
                              problem: baselines.SlotProblem, choice: HandKeys) -> None:
    method = f'projected gradient, c_proj 6, keys {choice.name.lower()}'
    hyperparameters = {'learning rate': HAND_KEY_LEARNING_RATE}

    def run() -> SweepRecord:
        start = time.perf_counter()
        basis = baselines.orthonormal_protected_basis(hand_contraction_keys(setting, choice))
        key_seconds = time.perf_counter() - start
        changes = baselines.zero_slot_changes(setting, SlotSet.MIDDLE)
        changes.contraction.register_hook(
            lambda gradient: tuned_finetuning.removed_protected_component_of_contraction(
                gradient, basis))

        def project() -> None:
            with torch.no_grad():
                changes.contraction.copy_(
                    tuned_finetuning.removed_protected_component_of_contraction(
                        changes.contraction, basis))
        record = baselines.slot_record(
            setting, pathlib.Path('/dev/null'), method, hyperparameters, problem, changes,
            None, project, baselines.penalised_settings(HAND_KEY_LEARNING_RATE, 0.0))
        return baselines.appended(files.records, replace(
            record, notes=f'{choice.value}; protected key rank {basis.shape[1]}; keys and '
                          f'basis {key_seconds:.1f} s'))
    recorded_once(files, setting, method, hyperparameters, run)


def blind_unembedding_record(setting: baselines.Setting, files: Files) -> None:
    '''The closed form at `lm_head` from the projected edit keys with no feasibility
    test: the protected keys are projected off by a subtraction and the Gram
    matrix of what remains is inverted however small it is.'''
    method = 'closed form at lm_head with no feasibility test'
    if existing(files, setting, method, {}) is not None:
        return
    start = time.perf_counter()
    keys = unembedding_keys(setting)
    basis = structured_jacobian.orthonormal_row_space(keys.protected_keys)
    edit_keys = torch.cat(keys.edit_keys)
    projected = edit_keys - edit_keys @ basis @ basis.T
    current = edit_keys @ keys.weight
    required = torch.stack([
        pretrained_edits.raised_target_logits(row, int(target), setting.specification.margin)
        for row, target in zip(current, setting.targets)]) - current
    change = projected.T @ torch.linalg.solve(projected @ projected.T, required)
    deltas = (baselines.unembedding_delta(change.T),)
    baselines.appended(files.records, SweepRecord(
        sentences=setting.sentences, margin=setting.specification.margin, method=method,
        hyperparameters={}, steps=0, steps_to_specification=None,
        slot_change_norms=baselines.change_norms(deltas),
        seconds=time.perf_counter() - start, peak_gigabytes=baselines.peak_gigabytes(),
        notes=(f'protected key rank {basis.shape[1]} of {edit_keys.shape[1]}; largest '
               f'projected edit key norm {float(projected.norm(dim=1).max()):.1e}'),
        metrics=baselines.measured_deltas(setting, deltas)))


def run_hand_keys(setting: baselines.Setting, files: Files) -> None:
    problem = baselines.slot_problem(setting, SlotSet.MIDDLE)
    for choice in HandKeys:
        projected_gradient_record(setting, files, problem, choice)
    del problem
    blind_unembedding_record(setting, files)


@dataclass(frozen=True, eq=False)
class SuffixRows:
    '''The watched logits of the edits and every protected logit as functions of
    the change of the `c_proj` of `layer`, through the cached suffix.'''
    edit_inputs: tuple[tuned_finetuning.CachedSuffixInputs, ...]
    protected_inputs: tuple[tuned_finetuning.CachedSuffixInputs, ...]
    watched_tokens: tuple[torch.Tensor, ...]

    def outputs(self, model: transformers.GPT2LMHeadModel,
                change: torch.Tensor) -> torch.Tensor:
        edits = [tuned_finetuning.suffix_logits(model, inputs, change, None)[0, -1, tokens]
                 for inputs, tokens in zip(self.edit_inputs, self.watched_tokens)]
        protected = [tuned_finetuning.suffix_logits(model, inputs, change, None).reshape(-1)
                     for inputs in self.protected_inputs]
        return torch.cat([*edits, *protected])


def lsqr_on_suffix(setting: baselines.Setting, rows: SuffixRows, residual: torch.Tensor,
                   shape: tuple[int, int],
                   preconditioner: Callable[[torch.Tensor], torch.Tensor]
                   ) -> tuple[torch.Tensor, int, float]:
    model = setting.model
    zero = torch.zeros(shape)

    def product(vector: numpy.ndarray) -> numpy.ndarray:
        tangent = preconditioner(torch.from_numpy(vector).float().reshape(shape))
        with torch.no_grad():
            return torch.func.jvp(lambda change: rows.outputs(model, change), (zero,),
                                  (tangent,))[1].double().numpy()

    def adjoint(vector: numpy.ndarray) -> numpy.ndarray:
        _, pullback = torch.func.vjp(lambda change: rows.outputs(model, change), zero)
        return preconditioner(pullback(torch.from_numpy(vector).float())[0]
                              ).reshape(-1).double().numpy()

    operator = scipy.sparse.linalg.LinearOperator(
        (residual.numel(), shape[0] * shape[1]), matvec=product, rmatvec=adjoint,
        dtype=numpy.float64)
    solution = scipy.sparse.linalg.lsqr(operator, residual.numpy(), atol=1e-10, btol=1e-10,
                                        iter_lim=ROW_SOLVER_LSQR_ITERATIONS)
    step = preconditioner(torch.from_numpy(solution[0]).float().reshape(shape))
    return step, int(solution[2]), float(solution[3])


def run_row_solvers(setting: baselines.Setting, files: Files) -> None:
    '''One linearised step at `c_proj 11` towards the watched targets of experiment
    10 at the specified margin, with the protected logits kept to first order by
    LSQR and kept exactly by the dual step.'''
    model, layer = setting.model, ROW_SOLVER_LAYER
    watched = tuple(baselines.watched_edit_with_overtaking_tokens(
        setting, edit, target, torch.zeros(0, dtype=torch.long))
        for edit, target in zip(setting.edits, baselines.raised_targets(
            setting, (setting.specification.margin,) * len(setting.edits))))
    start = time.perf_counter()
    protected_keys = two_layer.contraction_keys(model, layer, setting.protected)
    problem = factored_upstream_edit.upstream_problem(model, layer, watched, protected_keys)
    coefficients = factored_upstream_edit.gauss_newton_coefficients(
        factored_upstream_edit.watched_jacobian(model, problem, torch.zeros(
            problem.edit_keys.shape[0], model.config.n_embd, dtype=torch.float64)),
        problem.key_gram(),
        factored_upstream_edit.watched_residual(model, problem, torch.zeros(
            problem.edit_keys.shape[0], model.config.n_embd, dtype=torch.float64)),
        two_layer.GAUSS_NEWTON.damping)
    dual_change = problem.projected_edit_keys.T @ coefficients
    dual_seconds = time.perf_counter() - start
    rows = SuffixRows(
        edit_inputs=tuple(tuned_finetuning.cached_suffix_inputs(model, layer,
                                                                prompt.unsqueeze(0))
                          for prompt in setting.edit_prompts()),
        protected_inputs=tuple(tuned_finetuning.cached_suffix_inputs(model, layer, batch)
                               for batch in setting.protected_batches),
        watched_tokens=tuple(edit.watched_tokens for edit in watched))
    shape = tuple(contraction_weight(setting, layer).shape)
    with torch.no_grad():
        current = rows.outputs(model, torch.zeros(shape)).double()
    watched_count = sum(len(edit.watched_tokens) for edit in watched)
    residual = torch.cat([torch.cat([edit.watched_targets for edit in watched]),
                          current[watched_count:]]) - current

    def evaluated(change: torch.Tensor, label: str, seconds: float,
                  iterations: int) -> None:
        with torch.no_grad():
            after = rows.outputs(model, change.float()).double()
        files.observe({
            'part': 'row-solvers', 'sentences': setting.sentences,
            'margin': setting.specification.margin, 'solver': label, 'seconds': seconds,
            'iterations': iterations,
            'watched residual before': float(residual[:watched_count].norm()),
            'watched residual after': float((current[:watched_count] + residual[:watched_count]
                                             - after[:watched_count]).norm()),
            'protected largest logit change': float(
                (after[watched_count:] - current[watched_count:]).abs().max()),
            'change norm': float(change.norm()),
            'rows': residual.numel(), 'unknowns': shape[0] * shape[1],
            'explicit Jacobian bytes in float32': 4 * residual.numel() * shape[0] * shape[1],
            'peak resident gigabytes': baselines.peak_gigabytes()})

    evaluated(dual_change, 'dual step with the derived factor, one Gauss–Newton step',
              dual_seconds, 1)
    keys = torch.cat([problem.edit_keys, protected_keys])
    values, vectors = torch.linalg.eigh(keys.T @ keys / keys.shape[0])
    damped = values.clamp(min=0) + compiler_ablations.PRECONDITIONER_DAMPING * float(values.max())
    inverse_root = (vectors @ torch.diag(damped.rsqrt()) @ vectors.T).float()
    for label, preconditioner in (
            ('LSQR on every protected logit', lambda change: change),
            ('LSQR preconditioned by (K Kᵀ / n + μ I)^(-1/2) ⊗ I',
             lambda change: inverse_root @ change)):
        start = time.perf_counter()
        step, iterations, relative = lsqr_on_suffix(setting, rows, residual, shape,
                                                    preconditioner)
        evaluated(step.double(), f'{label}, {ROW_SOLVER_LSQR_ITERATIONS} iterations at most',
                  time.perf_counter() - start, iterations)


@dataclass(frozen=True)
class SmallCase:
    builder: Callable[[], architecture_expressions.ArchitectureExpression]
    slot_name: str
    protected_count: int
    hand_choice: compiler_ablations.HandKeyChoice
    knowledge: str


SMALL_CASES = (
    SmallCase(architecture_expressions.feed_forward_network, 'W1', 3,
              compiler_ablations.HandKeyChoice.MODEL_INPUT,
              'the key of W1 is the model input'),
    SmallCase(architecture_expressions.residual_network, 'W3', 3,
              compiler_ablations.HandKeyChoice.MODEL_INPUT,
              'the key of W3 is the residual stream after the first block, not the input'),
    SmallCase(architecture_expressions.softmax_attention, 'W^{Q}', 1,
              compiler_ablations.HandKeyChoice.LAST_ROW_OF_EACH_READ,
              'W^{Q} is read at every token, so every token is a key row'),
    SmallCase(architecture_expressions.linear_attention, 'WK', 1,
              compiler_ablations.HandKeyChoice.LAST_ROW_OF_EACH_READ,
              'WK is read at every token before the loop, so every token is a key row'),
    SmallCase(architecture_expressions.windowed_convolution, 'W1', 1,
              compiler_ablations.HandKeyChoice.INTERIOR_ROWS,
              'W1 reads a window at every position, and the edge windows read zero '
              'outside the axis'),
    SmallCase(architecture_expressions.recurrent_network, 'Wrec', 1,
              compiler_ablations.HandKeyChoice.LAST_READ_ONLY,
              'Wrec is read once per token at the state before it, including the zero '
              'first state, and its keys depend on Wrec'),
    SmallCase(architecture_expressions.recurrent_network, 'Win', 1,
              compiler_ablations.HandKeyChoice.LAST_READ_ONLY,
              'Win is read once per token inside the loop'),
    SmallCase(architecture_expressions.tied_network, 'WT', 3,
              compiler_ablations.HandKeyChoice.FIRST_READ_ONLY,
              'T is read twice, both times at the model input'),
    SmallCase(architecture_expressions.self_composed_network, 'WT', 1,
              compiler_ablations.HandKeyChoice.FIRST_READ_ONLY,
              'T is read at the input and again at ReLU(x T)'),
    SmallCase(architecture_expressions.contracted_parameter_network, 'P', 3,
              compiler_ablations.HandKeyChoice.MODEL_INPUT,
              'P is contracted against the model input by an Einops'),
    SmallCase(architecture_expressions.small_transformer_block, 'Wcproj^{mlp}', 1,
              compiler_ablations.HandKeyChoice.LAST_ROW_OF_EACH_READ,
              'c_proj is read at every token at the GELU output'),
    SmallCase(architecture_expressions.gated_convolution_into_linear_attention, 'Wconv', 1,
              compiler_ablations.HandKeyChoice.INTERIOR_ROWS,
              'Wconv reads a causal window at every token, and the first windows read '
              'zero before the sequence'),
    SmallCase(architecture_expressions.gated_convolution_into_linear_attention, 'WV', 1,
              compiler_ablations.HandKeyChoice.MODEL_INPUT,
              'WV reads the gated convolution output, not the model input'),
)


def small_setting(case: SmallCase) -> compiler_ablations.RandomSetting:
    architecture = case.builder()
    if architecture.name == 'gated convolution into linear attention':
        architecture = replace(architecture, sizes=architecture.sizes | {'x': 3})
    return compiler_ablations.random_setting(architecture)


def solve_entry(label: str, solve: compiler_ablations.SlotSolve) -> dict[str, object]:
    return {label: asdict(solve)}


def run_small_case(case: SmallCase, files: Files) -> None:
    setting = small_setting(case)
    teacher = compiler_ablations.teacher_problem(setting, case.slot_name, case.protected_count)
    compiled = compiler_ablations.timed_compilation(teacher.problem)
    state = compiled.state
    result = state.result
    derived = compiler_ablations.hand_protected_keys(
        setting, case.slot_name, teacher.protected, compiler_ablations.HandKeyChoice.DERIVED)
    hand = compiler_ablations.hand_protected_keys(setting, case.slot_name, teacher.protected,
                                                  case.hand_choice)
    entry: dict[str, object] = {
        'part': 'small-models', 'architecture': setting.architecture.name,
        'slot': case.slot_name, 'knowledge': case.knowledge,
        'hand choice': case.hand_choice.value,
        'class': state.classification.problem_class.name,
        'compiled': (result.describe() if isinstance(result, solution_program.SolutionProgram)
                     else f'refused {result.ground.name}'),
        'structural seconds': compiled.structural_seconds,
        'feasibility and solve seconds': compiled.feasibility_and_solve_seconds,
        'verification seconds': compiled.verification_seconds,
        'verification': None if state.verification is None else asdict(state.verification),
        'derived key rows': derived.shape[0], 'hand key rows': hand.shape[0],
        'hand keys span the derived keys': bool(
            torch.linalg.matrix_rank(torch.cat([hand, derived]))
            == torch.linalg.matrix_rank(hand))}
    entry |= solve_entry('dual with derived keys',
                         compiler_ablations.solved_with_protected_keys(setting, teacher, derived))
    entry |= solve_entry('dual with hand keys',
                         compiler_ablations.solved_with_protected_keys(setting, teacher, hand))
    entry |= solve_entry('projected gradient with derived keys',
                         compiler_ablations.projected_gradient_with_protected_keys(
                             setting, teacher, derived))
    entry |= solve_entry('projected gradient with hand keys',
                         compiler_ablations.projected_gradient_with_protected_keys(
                             setting, teacher, hand))
    for solver in compiler_ablations.RowSolver:
        entry |= solve_entry(solver.value, compiler_ablations.gauss_newton_by_rows(
            setting, teacher, solver))
    files.observe(entry)


@dataclass(frozen=True)
class OrbitCase:
    builder: Callable[[], architecture_expressions.ArchitectureExpression]
    slot_name: str
    protected_count: int


ORBIT_CASES = (
    OrbitCase(architecture_expressions.feed_forward_network, 'W2', 3),
    OrbitCase(architecture_expressions.feed_forward_network, 'W1', 3),
    OrbitCase(architecture_expressions.residual_network, 'W2', 3),
    OrbitCase(architecture_expressions.contracted_parameter_network, 'Wout', 3),
    OrbitCase(architecture_expressions.self_composed_network, 'WT', 1),
    OrbitCase(architecture_expressions.softmax_attention, 'W^{V}', 1),
    OrbitCase(architecture_expressions.small_transformer_block, 'Wcproj^{mlp}', 1),
    OrbitCase(architecture_expressions.recurrent_network, 'Wout', 1),
    OrbitCase(architecture_expressions.windowed_convolution, 'W2', 1),
)


def run_orbit_case(case: OrbitCase, files: Files) -> None:
    setting = compiler_ablations.random_setting(case.builder())
    entry: dict[str, object] = {'part': 'small-models', 'ablation': 'no symmetry pass',
                                'architecture': setting.architecture.name,
                                'slot': case.slot_name}
    try:
        spread = compiler_ablations.orbit_spread(setting, compiler_ablations.teacher_problem(
            setting, case.slot_name, case.protected_count))
        entry |= asdict(spread)
    except Exception as error:
        entry |= {'symmetry derivation failed': f'{type(error).__name__}: {str(error)[:160]}'}
    files.observe(entry)


@dataclass(frozen=True)
class SpecificationCase:
    builder: Callable[[], architecture_expressions.ArchitectureExpression]
    slot_name: str
    protected_count: int


SPECIFICATION_CASES = (
    SpecificationCase(architecture_expressions.feed_forward_network, 'W2', 3),
    SpecificationCase(architecture_expressions.residual_network, 'W5', 3),
    SpecificationCase(architecture_expressions.linear_attention, 'WO', 1),
    SpecificationCase(architecture_expressions.small_transformer_block, 'Wlmhead', 1),
    SpecificationCase(architecture_expressions.feed_forward_network, 'W1', 3),
)
SMALL_MARGIN = 1.0


def run_specification_case(case: SpecificationCase, files: Files) -> None:
    '''The margin of the second-ranked output entry over every other entry, and the
    whole output with that entry raised to the margin, at one edit input.'''
    setting = compiler_ablations.random_setting(case.builder())
    if case.slot_name not in setting.weights:
        files.observe({'part': 'small-models', 'ablation': 'no specification derivation',
                       'architecture': setting.architecture.name, 'slot': case.slot_name,
                       'skipped': f'slots are {sorted(setting.weights)}'})
        return
    teacher = compiler_ablations.teacher_problem(setting, case.slot_name, case.protected_count)
    edit_input = teacher.problem.specification.requirements[0].inputs[0]
    with torch.no_grad():
        current = setting.model.run(edit_input, setting.weights).reshape(-1)
    preferred = int(current.argsort(descending=True)[1])
    raised = pretrained_edits.raised_target_logits(current, preferred, SMALL_MARGIN)
    requirements = {
        'margin': inverse_problem.RankingMargin(
            inputs=(edit_input,), preferred_entries=(preferred,),
            competing_entries=(torch.arange(current.numel()),), margin=SMALL_MARGIN),
        'whole target': inverse_problem.ExactOutputEquality(
            inputs=(edit_input,), targets=(raised.reshape(
                setting.model.run(edit_input, setting.weights).shape),))}
    entry: dict[str, object] = {'part': 'small-models', 'ablation': 'no specification derivation',
                                'architecture': setting.architecture.name,
                                'slot': case.slot_name}
    for label, requirement in requirements.items():
        problem = replace(teacher.problem, specification=replace(
            teacher.problem.specification, requirements=(requirement,)))
        compiled = compiler_ablations.timed_compilation(problem)
        result = compiled.state.result
        if isinstance(result, solution_program.Refusal):
            entry[label] = {'refused': result.ground.name,
                            'proves infeasibility': result.proves_infeasibility()}
            continue
        edited = result.execute(setting.weights)
        entry[label] = {
            'change norm': float((edited[case.slot_name] - setting.weights[case.slot_name]
                                  ).norm()),
            'held-out largest change': compiler_ablations.compiler_passes.largest_change(
                setting.model, teacher.held_out, setting.weights, edited),
            'protected drift': compiled.state.verification.protected_drift,
            'requirement residual': compiled.state.verification.edit_residual,
            'solve seconds': compiled.feasibility_and_solve_seconds}
    files.observe(entry)


@dataclass(frozen=True)
class InfeasibleCase:
    builder: Callable[[], architecture_expressions.ArchitectureExpression]
    slot_name: str
    protected_count: int


INFEASIBLE_CASES = (
    InfeasibleCase(architecture_expressions.feed_forward_network, 'W2', 40),
    InfeasibleCase(architecture_expressions.recurrent_network, 'Wout', 3),
    InfeasibleCase(architecture_expressions.recurrent_network, 'Wrec', 3),
)


def run_infeasible_case(case: InfeasibleCase, files: Files) -> None:
    setting = compiler_ablations.random_setting(case.builder())
    teacher = compiler_ablations.teacher_problem(
        setting, case.slot_name, case.protected_count,
        change_of_teacher=compiler_ablations.random_teacher_change)
    compiled = compiler_ablations.timed_compilation(teacher.problem)
    result = compiled.state.result
    entry: dict[str, object] = {
        'part': 'small-models', 'ablation': 'no feasibility pass',
        'architecture': setting.architecture.name, 'slot': case.slot_name,
        'compiler': (f'refused {result.ground.name}, proves infeasibility '
                     f'{result.proves_infeasibility()}'
                     if isinstance(result, solution_program.Refusal) else result.describe()),
        'compile seconds': compiled.structural_seconds + compiled.feasibility_and_solve_seconds}
    if compiled.state.classification.affine_output_slot() is not None:
        entry |= solve_entry('blind closed form',
                             compiler_ablations.blind_closed_form(setting, teacher))
    entry |= solve_entry('blind least squares on stacked rows',
                         compiler_ablations.blind_stacked_least_squares(setting, teacher))
    try:
        entry |= solve_entry('blind dual with derived keys',
                             compiler_ablations.solved_with_protected_keys(
                                 setting, teacher, compiler_ablations.derived_protected_keys(
                                     setting, case.slot_name, teacher.protected)))
    except torch.linalg.LinAlgError as error:
        entry['blind dual with derived keys'] = f'raised {type(error).__name__}: {error}'
    files.observe(entry)


def run_bias_case(files: Files) -> None:
    '''The weight and the bias of the biased read-out of the residual network, edited
    together, with the bias in the protected keys and left out of them.'''
    setting = compiler_ablations.random_setting(architecture_expressions.residual_network())
    teacher = compiler_ablations.teacher_problem(setting, 'W5', 3)
    entry: dict[str, object] = {
        'part': 'small-models', 'architecture': setting.architecture.name,
        'slot': '{W5, b5}', 'knowledge': 'the bias is read at one in every row, so it is a '
                                         'key column of one',
        'hand choice': compiler_ablations.BiasKeyColumn.LEFT_OUT.value}
    for column in compiler_ablations.BiasKeyColumn:
        entry |= solve_entry(f'closed form, {column.value}',
                             compiler_ablations.read_out_with_bias_solve(
                                 setting, teacher, 'W5', 'b5', column))
    files.observe(entry)


def run_small_models(files: Files) -> None:
    for case in SMALL_CASES:
        run_small_case(case, files)
    run_bias_case(files)
    for case in ORBIT_CASES:
        run_orbit_case(case, files)
    for case in SPECIFICATION_CASES:
        run_specification_case(case, files)
    for case in INFEASIBLE_CASES:
        run_infeasible_case(case, files)


SUMMARY_HEADER = ('method', 'configuration', 'met', 'p(target)', 'para top-1', 'max Δz',
                  'prot KL', 'held KL', '‖Δθ‖', 'steps', 's', 'GB')


def summary_row(record: SweepRecord) -> str:
    metrics = record.metrics
    return ' | '.join((
        record.method, record.describe_hyperparameters() or '-',
        f'{metrics.edits_met}/{len(surgery.EDITS)}', f'{metrics.mean_target_probability:.3f}',
        f'{metrics.paraphrases_top_one}/{baselines.PARAPHRASE_COUNT}',
        f'{metrics.protected_largest_logit_change:.1e}',
        f'{metrics.protected_mean_divergence:.1e}', f'{metrics.held_out_mean_divergence:.1e}',
        f'{record.total_change_norm():.2f}', str(record.steps), f'{record.seconds:.0f}',
        f'{record.peak_gigabytes:.1f}'))


def print_summary(files: Files) -> None:
    records = files.every_record()
    new_methods = {record.method for record in files.records_of_this_experiment()}
    for sentences, margin in sorted({(record.sentences, record.margin) for record in records}):
        print(f'\n{sentences} protected sentences, margin {margin:g}\n')
        print('| ' + ' | '.join(SUMMARY_HEADER) + ' |')
        print('|' + '---|' * len(SUMMARY_HEADER))
        for method in sorted({record.method for record in records
                              if (record.sentences, record.margin) == (sentences, margin)}):
            candidates = [record for record in records
                          if (record.sentences, record.margin, record.method)
                          == (sentences, margin, method)]
            chosen = baselines.selected(candidates, len(surgery.EDITS))
            marker = '' if method in new_methods else ' (sweep of 2026-12-02)'
            print('| ' + summary_row(replace(chosen, method=chosen.method + marker)) + ' |')
        print(f'\nevery configuration at {sentences} sentences, margin {margin:g}:')
        for record in records:
            if (record.sentences, record.margin) == (sentences, margin) and (
                    record.method in new_methods):
                print('  ' + summary_row(record) + ' | ' + record.notes[:200])
    if files.observations.exists():
        print('\nobservations:')
        for line in files.observations.read_text().splitlines():
            print('  ' + line[:1500])


def main(arguments: argparse.Namespace) -> None:
    torch.set_num_threads(THREAD_COUNT)
    torch.manual_seed(0)
    part = ExperimentPart(arguments.part)
    files = Files(records=pathlib.Path(arguments.records),
                  observations=pathlib.Path(arguments.observations),
                  prior=pathlib.Path(arguments.prior) if arguments.prior else None)
    if part is ExperimentPart.SUMMARY:
        print_summary(files)
        return
    started = time.perf_counter()
    if part is ExperimentPart.SMALL_MODELS:
        torch.set_num_threads(1)
        run_small_models(files)
    else:
        setting = baselines.loaded_setting(arguments.cache, arguments.sentences,
                                           arguments.margin)
        print(f'part {part.value}, {arguments.sentences} protected sentences, '
              f'{setting.protected_position_count()} positions, margin '
              f'{arguments.margin:g}\n', flush=True)
        scope = Scope(arguments.scope)
        match part:
            case ExperimentPart.PENALTY:
                run_extended_penalty(setting, files, scope)
            case ExperimentPart.AUGMENTED_LAGRANGIAN:
                run_augmented_lagrangian(setting, files, scope)
            case ExperimentPart.COVARIANCE:
                run_covariance(setting, arguments.cache, pathlib.Path(arguments.wikitext),
                               pathlib.Path(arguments.covariance), files)
            case ExperimentPart.ROME:
                run_rome(setting, files, arguments.cache, pathlib.Path(arguments.covariance),
                         scope)
            case ExperimentPart.MEMIT:
                run_memit(setting, files, arguments.cache, pathlib.Path(arguments.covariance),
                          scope)
            case ExperimentPart.COMPILED_MARGIN:
                run_compiled_margin(setting, files, scope)
            case ExperimentPart.HAND_KEYS:
                run_hand_keys(setting, files)
            case ExperimentPart.ROW_SOLVERS:
                run_row_solvers(setting, files)
    print(f'total {time.perf_counter() - started:.0f} s, peak resident memory of the '
          f'process {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.1f} GB\n',
          flush=True)


def parsed_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('part', choices=[part.value for part in ExperimentPart])
    parser.add_argument('--cache', help='the Hugging Face cache folder holding GPT-2 small')
    parser.add_argument('--sentences', type=int, default=SELECTION_SENTENCES)
    parser.add_argument('--margin', type=float, default=SELECTION_MARGIN)
    parser.add_argument('--scope', choices=[scope.value for scope in Scope],
                        default=Scope.FULL.value)
    parser.add_argument('--records', required=True)
    parser.add_argument('--observations', required=True)
    parser.add_argument('--prior', help='the records of the tuned sweep of 2026-12-02')
    parser.add_argument('--wikitext', help='a text file of WikiText paragraphs, one a line')
    parser.add_argument('--covariance', help='the file of the key second moments')
    return parser.parse_args()


if __name__ == '__main__':
    main(parsed_arguments())
