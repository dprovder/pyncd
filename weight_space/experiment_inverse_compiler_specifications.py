# Claude Opus 5.5, effort 10.
'''Editing GPT-2 small from a margin or a probability specification, derived by the
inverse compiler, where experiment 10 fitted a whole-vocabulary target.

    python weight_space/experiment_inverse_compiler_specifications.py <Hugging Face cache folder> <part> <sentences>

`<part>` is a value of `ExperimentPart` and `<sentences>` the number of protected
sentences. The model, the five factual edits, their paraphrases, the protected and
held-out sentences, the metric columns and the upstream step of experiment 10 come
from `weight_space/experiment_gpt2_two_layer_edit.py`, which this script imports.

The edits at `lm_head` are compiled by
`weight_space.inverse_compiler.processing.compiler_passes` on the expression of a
single `Linear` whose input is the key of `lm_head`, as in experiment 9. The
specifications are the whole target logits of experiment 9, a margin of
`surgery.LOGIT_MARGIN` between the target token and every other token, and a lower
bound on the probability of the target token equal to the smallest probability
the whole target gives it.

The upstream step at the `c_proj` of layer 11 under the margin specification is
written here, from the dual form of `factored_upstream_edit`: at each iteration
the competitors violating the margin join a working set, the margin rows of the
working set are linearised, and the least-norm step of the quadratic program on
those rows is taken. The watched set of experiment 10 is not used.

The log is `obsidian/00-meta/logs/2026-12-02 Inverse Compiler Specifications and Synthesis.md`.

The folder of this file is taken off the import path, because its `algebra`
folder would otherwise hide the package's top-level `algebra`.
'''
import gc
import math
import pathlib
import sys
import time
from dataclasses import dataclass, replace
from enum import Enum

FEATURE_FOLDER = pathlib.Path(__file__).resolve().parent
sys.path = [str(FEATURE_FOLDER.parent),
            *(entry for entry in sys.path
              if pathlib.Path(entry or '.').resolve() != FEATURE_FOLDER)]

import torch  # noqa: E402
import transformers  # noqa: E402

import construction_helpers as ch  # noqa: E402, F401
import data_structure.Category as cat  # noqa: E402
import data_structure.Operators as ops  # noqa: E402
import weight_space.algebra.factored_upstream_edit as factored_upstream_edit  # noqa: E402
import weight_space.algebra.pretrained_edits as pretrained_edits  # noqa: E402
import weight_space.experiment_gpt2_two_layer_edit as two_layer_edit  # noqa: E402
import weight_space.inverse_compiler.algebra.least_norm_programs as least_norm_programs  # noqa: E402
import weight_space.inverse_compiler.data_structure.inverse_problem as inverse_problem  # noqa: E402
import weight_space.inverse_compiler.data_structure.solution_program as solution_program  # noqa: E402
import weight_space.inverse_compiler.processing.compiler_passes as compiler_passes  # noqa: E402

surgery = two_layer_edit.surgery
COMPETITORS_ADDED_PER_ITERATION = 32
MARGIN_ITERATION_LIMIT = 30
MARGIN_TOLERANCE = 1e-3
HALVING_LIMIT = 12


class ExperimentPart(Enum):
    UNEMBEDDING = 'unembedding'
    CORRECTION = 'correction'
    UPSTREAM_MARGIN = 'upstream-margin'


class SpecificationKind(Enum):
    WHOLE_TARGET = 'the whole target logits'
    MARGIN = 'a margin over every other token'
    PROBABILITY = 'a lower bound on the target probability'


def unembedding_expression() -> cat.Morphism:
    positions, inputs, outputs = (cat.RawAxis.named('x'), cat.RawAxis.named('i'),
                                  cat.RawAxis.named('o'))
    return positions >> ops.Linear.template((inputs,), (outputs,), 'lm_head')


def target_tokens(setting: two_layer_edit.Setting) -> tuple[int, ...]:
    return tuple(int(target[0].argmax()) for target in setting.unembedding.request.edit_targets)


def whole_target_probability(setting: two_layer_edit.Setting) -> float:
    return min(float(torch.softmax(target[0], dim=0)[token])
               for target, token in zip(setting.unembedding.request.edit_targets,
                                        target_tokens(setting)))


def requirement_of(setting: two_layer_edit.Setting, kind: SpecificationKind,
                   edit_inputs: tuple[inverse_problem.ModelInputs, ...]
                   ) -> inverse_problem.Requirement:
    vocabulary = setting.model.config.vocab_size
    match kind:
        case SpecificationKind.WHOLE_TARGET:
            return inverse_problem.ExactOutputEquality(
                inputs=edit_inputs, targets=setting.unembedding.request.edit_targets)
        case SpecificationKind.MARGIN:
            return inverse_problem.RankingMargin(
                inputs=edit_inputs, preferred_entries=target_tokens(setting),
                competing_entries=tuple(torch.arange(vocabulary) for _ in edit_inputs),
                margin=surgery.LOGIT_MARGIN)
        case SpecificationKind.PROBABILITY:
            return inverse_problem.ProbabilityBound(
                inputs=edit_inputs, entries=target_tokens(setting),
                lowest_probability=whole_target_probability(setting))


def current_edit_inputs(setting: two_layer_edit.Setting
                        ) -> tuple[inverse_problem.ModelInputs, ...]:
    return tuple((pretrained_edits.unembedding_keys(setting.model, prompt)[-1:].double(),)
                 for prompt in setting.edit_prompts())


def compiled_unembedding_edit(setting: two_layer_edit.Setting, kind: SpecificationKind,
                              edit_inputs: tuple[inverse_problem.ModelInputs, ...]
                              ) -> tuple[compiler_passes.CompilationState, float]:
    slot = setting.unembedding.slot()
    start = time.perf_counter()
    state = compiler_passes.compile_inverse_problem(inverse_problem.InverseProblem(
        model=unembedding_expression(), decision_slots=frozenset({slot}),
        specification=inverse_problem.Specification(
            requirements=(requirement_of(setting, kind, edit_inputs),),
            preservations=(inverse_problem.PreservationOnSamples(
                inputs=((setting.protected_unembedding_keys(),),)),)),
        sizes={'x': 1, 'i': setting.model.config.n_embd,
               'o': setting.model.config.vocab_size},
        weights={slot: setting.unembedding.weights[slot]}))
    return state, time.perf_counter() - start


def describe_state(state: compiler_passes.CompilationState) -> str:
    result = state.result
    if isinstance(result, solution_program.Refusal):
        return (f'refused {result.ground.name}, implication '
                f'{None if result.implication is None else result.implication.name}, proof '
                f'{result.proves_infeasibility()}; {result.reason}; evidence '
                + ', '.join(f'{name} {value:.3g}' for name, value in result.evidence))
    return (f'{state.solver_class.name}; {result.describe()}; verification residual '
            f'{state.verification.edit_residual:.1e}, protected drift '
            f'{state.verification.protected_drift:.1e}')


def active_rows(state: compiler_passes.CompilationState) -> str:
    if not isinstance(state.result, solution_program.SolutionProgram):
        return ''
    reason = state.result.steps[0].reason
    return reason.split('; ')[-1] if 'rows were needed' in reason else ''


def unembedding_change_of(setting: two_layer_edit.Setting,
                          state: compiler_passes.CompilationState) -> torch.Tensor:
    slot = setting.unembedding.slot()
    weights = {slot: setting.unembedding.weights[slot]}
    return state.result.execute(weights)[slot] - weights[slot]


def run_unembedding(setting: two_layer_edit.Setting) -> None:
    rows = []
    for kind in SpecificationKind:
        state, seconds = compiled_unembedding_edit(setting, kind, current_edit_inputs(setting))
        print(f'lm_head under {kind.value}: {describe_state(state)} ({seconds:.1f} s)',
              flush=True)
        if isinstance(state.result, solution_program.SolutionProgram):
            rows.append(two_layer_edit.method_row(
                setting, f'lm_head alone, {kind.value}',
                (two_layer_edit.unembedding_change(setting, unembedding_change_of(setting,
                                                                                  state)),),
                seconds, active_rows(state)))
        gc.collect()
    if rows:
        two_layer_edit.print_table(rows)


def upstream_step(setting: two_layer_edit.Setting) -> two_layer_edit.SlotChange:
    problem = two_layer_edit.upstream_problem(setting, two_layer_edit.LATE_LAYER)
    outcome = factored_upstream_edit.gauss_newton_upstream_edit(
        setting.model, problem, two_layer_edit.GAUSS_NEWTON)
    print(f'experiment 10 step at c_proj {two_layer_edit.LATE_LAYER}, watched target and '
          f'{two_layer_edit.COMPETITOR_COUNT} competitors: '
          f'{two_layer_edit.residual_history(outcome)}', flush=True)
    return two_layer_edit.contraction_change(
        two_layer_edit.LATE_LAYER, outcome.weight_change,
        two_layer_edit.contraction_keys(setting.model, two_layer_edit.LATE_LAYER,
                                        setting.protected))


def run_correction(setting: two_layer_edit.Setting) -> None:
    '''Experiment 10's planner, its second step compiled from each specification at
    the keys of `lm_head` read after the upstream step.'''
    upstream = upstream_step(setting)
    with factored_upstream_edit.holding_changes(
            setting.model, two_layer_edit.parameter_changes((upstream,))):
        edit_inputs = current_edit_inputs(setting)
    rows = [two_layer_edit.method_row(setting, f'c_proj {two_layer_edit.LATE_LAYER} alone',
                                      (upstream,), 0.0, '')]
    for kind in SpecificationKind:
        state, seconds = compiled_unembedding_edit(setting, kind, edit_inputs)
        print(f'correction under {kind.value}: {describe_state(state)} ({seconds:.1f} s)',
              flush=True)
        if isinstance(state.result, solution_program.SolutionProgram):
            rows.append(two_layer_edit.method_row(
                setting, f'c_proj {two_layer_edit.LATE_LAYER}, then lm_head under '
                         f'{kind.value}',
                (upstream, two_layer_edit.unembedding_change(
                    setting, unembedding_change_of(setting, state))),
                seconds, active_rows(state)))
        gc.collect()
    two_layer_edit.print_table(rows)


@dataclass(frozen=True)
class MarginStepOutcome:
    weight_change: torch.Tensor
    iterations: int
    largest_violations: tuple[float, ...]
    working_competitors: tuple[int, ...]
    active_rows: int
    seconds: float


def last_logits(model: transformers.GPT2LMHeadModel, layer: int, prompt: torch.Tensor,
                change: torch.Tensor) -> torch.Tensor:
    with torch.no_grad(), factored_upstream_edit.contraction_output_changed(model, layer,
                                                                           change):
        return model(prompt.unsqueeze(0)).logits[0, -1].double()


def margin_gaps(logits: torch.Tensor, token: int) -> torch.Tensor:
    '''`margin - (z_a - z_b)` for every token `b`, minus infinity at `a`.'''
    gaps = surgery.LOGIT_MARGIN - (logits[token] - logits)
    gaps[token] = -math.inf
    return gaps


def margin_upstream_edit(setting: two_layer_edit.Setting) -> MarginStepOutcome:
    '''Sequential quadratic programs at the `c_proj` of layer 11. Each iteration
    adds the most violated competitors of each prompt to its working set, takes
    the Jacobian of the target and working logits in the slot output, and solves
    for the least-norm step `ΔW = Ũᵀ G` meeting the linearised margins of the
    working set, halved until the largest violation over the whole vocabulary
    falls.'''
    start = time.perf_counter()
    model, layer = setting.model, two_layer_edit.LATE_LAYER
    tokens = target_tokens(setting)
    problem = two_layer_edit.upstream_problem(setting, layer)
    key_gram = problem.key_gram()
    width = model.config.n_embd
    coefficients = torch.zeros(problem.edit_keys.shape[0], width, dtype=torch.float64)
    working = [torch.zeros(0, dtype=torch.long) for _ in tokens]

    def largest_violation(trial: torch.Tensor) -> tuple[float, list[torch.Tensor]]:
        gaps = [margin_gaps(last_logits(model, layer, edit.prompt, change), token)
                for edit, change, token in zip(problem.edits,
                                               factored_upstream_edit.output_changes(
                                                   problem, trial), tokens)]
        return max(float(gap.max()) for gap in gaps), gaps

    violation, gaps = largest_violation(coefficients)
    history = [violation]
    iterations = 0
    active = 0
    while violation > MARGIN_TOLERANCE and iterations < MARGIN_ITERATION_LIMIT:
        working = [torch.unique(torch.cat([
            current, gap.argsort(descending=True)[:COMPETITORS_ADDED_PER_ITERATION][
                gap.sort(descending=True).values[:COMPETITORS_ADDED_PER_ITERATION] > 0]]))
            for current, gap in zip(working, gaps)]
        watched = tuple(factored_upstream_edit.WatchedEdit(
            prompt=edit.prompt, watched_tokens=torch.cat([torch.tensor([token]), competitors]),
            watched_targets=torch.zeros(1 + len(competitors), dtype=torch.float64))
            for edit, token, competitors in zip(problem.edits, tokens, working))
        jacobian = factored_upstream_edit.watched_jacobian(
            model, replace(problem, edits=watched), coefficients)
        difference_rows, bounds = [], []
        row = 0
        for edit, gap, competitors in zip(watched, gaps, working):
            count = len(competitors)
            difference_rows.append(jacobian[row:row + 1].expand(count, -1, -1)
                                   - jacobian[row + 1:row + 1 + count])
            bounds.append(gap[competitors])
            row += 1 + count
        rows = torch.cat(difference_rows)
        normal = factored_upstream_edit.dual_normal_matrix(rows, key_gram)
        bound = torch.cat(bounds)
        multipliers = least_norm_programs.active_set_multipliers(
            normal, bound, torch.zeros_like(bound, dtype=torch.bool))
        active = int((multipliers > 0).sum())
        step = torch.einsum('rpw,r->pw', rows, multipliers)
        for halving in range(HALVING_LIMIT):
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
    return MarginStepOutcome(
        weight_change=problem.projected_edit_keys.T @ coefficients, iterations=iterations,
        largest_violations=tuple(history),
        working_competitors=tuple(len(competitors) for competitors in working),
        active_rows=active, seconds=time.perf_counter() - start)


def run_upstream_margin(setting: two_layer_edit.Setting) -> None:
    outcome = margin_upstream_edit(setting)
    layer = two_layer_edit.LATE_LAYER
    change = two_layer_edit.contraction_change(
        layer, outcome.weight_change,
        two_layer_edit.contraction_keys(setting.model, layer, setting.protected))
    notes = (f'largest margin violation {outcome.largest_violations[0]:.2f} -> '
             f'{outcome.largest_violations[-1]:.1e} in {outcome.iterations} iterations; '
             f'working competitors per prompt {list(outcome.working_competitors)}; '
             f'{outcome.active_rows} active rows in the last step')
    print(notes, flush=True)
    two_layer_edit.print_table([
        two_layer_edit.method_row(setting, f'c_proj {layer} alone, margin derived',
                                  (change,), outcome.seconds, notes),
        two_layer_edit.method_row(setting, f'c_proj {layer} alone, watched set of '
                                           f'experiment 10', (upstream_step(setting),), 0.0,
                                  '')])


def main(cache_folder: str, part: ExperimentPart, sentences: int) -> None:
    torch.set_num_threads(1)
    torch.manual_seed(0)
    started = time.perf_counter()
    setting = two_layer_edit.with_reference(
        two_layer_edit.loaded_setting(cache_folder, sentences, torch.float32))
    print(f'part {part.value}, {sentences} protected sentences, '
          f'{setting.protected_unembedding_keys().shape[0]} positions\n', flush=True)
    match part:
        case ExperimentPart.UNEMBEDDING:
            run_unembedding(setting)
        case ExperimentPart.CORRECTION:
            run_correction(setting)
        case ExperimentPart.UPSTREAM_MARGIN:
            run_upstream_margin(setting)
    print(f'total {time.perf_counter() - started:.0f} s, peak resident memory '
          f'{two_layer_edit.peak_gigabytes():.1f} GB')


if __name__ == '__main__':
    main(sys.argv[1], ExperimentPart(sys.argv[2]), int(sys.argv[3]))
