# Claude Opus 5.5, effort 10.
'''Timing the general dual step against the solvers of experiment 7, and running the
passes of the inverse compiler on GPT-2 small, through
`compiler_passes.compile_inverse_problem`.

    python weight_space/experiment_inverse_compiler_architectures.py bottleneck
    python weight_space/experiment_inverse_compiler_architectures.py gpt2 <Hugging Face cache folder> <sentences>

The bottleneck part repeats the W^{V} and W1 cases of
`weight_space/benchmark_constrained_edit.py`, with the same problem builders, and
adds the dual step of
`weight_space/inverse_compiler/algebra/factored_slot_step.general_gauss_newton_edit`
on the pyncd expression of the same model. The structured and matrix-free solvers
change the slot in every direction and keep each protected output as an equality
row. LSQR is not run on the Gaussian weights, where experiment 7 found it stopping
at a relative residual of about 0.1 after 3000 iterations at every size. The dual step changes the slot only orthogonally to its protected keys. Every
time is one wall-clock run.

The GPT-2 part takes the five factual edits of Task A of
`weight_space/experiment_gpt2_surgery.py` at the last block with the final
normalisation and the unembedding. Each edit asks the target logit at the last
position to exceed the present largest logit by `LOGIT_MARGIN` and the
`COMPETITOR_COUNT` logits ranked highest to keep their values. The protected inputs
are the residual streams entering the last block for the first `<sentences>`
protected sentences. Every weight is converted to float64.

The log is `obsidian/00-meta/logs/2026-12-02 Inverse Compiler Rules and Architectures.md`.
The folder of this file is taken off the import path, because its `algebra` folder
would otherwise hide the package's top-level `algebra`.
'''
import pathlib
import resource
import sys
import time
import warnings
from enum import Enum

FEATURE_FOLDER = pathlib.Path(__file__).resolve().parent
sys.path = [str(FEATURE_FOLDER.parent),
            *(entry for entry in sys.path
              if pathlib.Path(entry or '.').resolve() != FEATURE_FOLDER)]

import torch  # noqa: E402

import notebooks.classic.attention_is_all_you_need as attention_is_all_you_need  # noqa: E402
import weight_space.algebra.constrained_edit as constrained_edit  # noqa: E402
import weight_space.algebra.constrained_edit_problems as constrained_edit_problems  # noqa: E402
import weight_space.algebra.pretrained_edits as pretrained_edits  # noqa: E402
import weight_space.algebra.pretrained_gpt2_expression as pretrained_gpt2_expression  # noqa: E402
import weight_space.algebra.pretrained_gpt2_weights as pretrained_gpt2_weights  # noqa: E402
import weight_space.experiment_gpt2_surgery as surgery  # noqa: E402
import weight_space.inverse_compiler.algebra.expression_evaluation as expression_evaluation  # noqa: E402
import weight_space.inverse_compiler.algebra.factored_slot_step as factored_slot_step  # noqa: E402
import weight_space.inverse_compiler.algebra.slot_reading as slot_reading  # noqa: E402
import weight_space.inverse_compiler.algebra.solver_selection as solver_selection  # noqa: E402
import weight_space.inverse_compiler.data_structure.inverse_problem as inverse_problem  # noqa: E402
import weight_space.inverse_compiler.data_structure.solution_program as solution_program  # noqa: E402
import weight_space.inverse_compiler.processing.compiler_passes as compiler_passes  # noqa: E402

ATTENTION_SIZES = ((48, 4, 12), (128, 4, 32), (256, 8, 32), (512, 8, 64))
ATTENTION_SEQUENCE_LENGTH = 6
STRUCTURED_SIZE_LIMIT = 512
GAUSS_NEWTON_CASES = ((48, 192, 24, 0.1), (64, 256, 32, 0.1), (48, 192, 24, 1.0))
GAUSS_NEWTON_TOLERANCE = 1e-8
GAUSS_NEWTON_ITERATION_LIMIT = 15
MATRIX_FREE_ITERATION_LIMIT = 3000
DUAL_SETTINGS = factored_slot_step.DualStepSettings(iteration_limit=GAUSS_NEWTON_ITERATION_LIMIT,
                                                   residual_tolerance=GAUSS_NEWTON_TOLERANCE)
LAST_LAYER = 11
LOGIT_MARGIN = 2.0
COMPETITOR_COUNT = 30
GPT2_DECISION_SLOTS = ('Wcproj^{mlp}', 'Wcproj^{attn}', 'Wcfc', 'Wlmhead', 'bcproj^{mlp}')


class ExperimentPart(Enum):
    BOTTLENECK = 'bottleneck'
    GPT2 = 'gpt2'


def peak_gigabytes() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2


def print_row(cells: tuple[str, ...]) -> None:
    print('| ' + ' | '.join(cells) + ' |', flush=True)


def watched_requirement_of(problem: constrained_edit.ConstrainedEditProblem
                           ) -> factored_slot_step.WatchedRequirement:
    edited = problem.constrained_inputs[:problem.edited_count]
    targets = problem.required_outputs[:problem.edited_count]
    return factored_slot_step.WatchedRequirement(
        inputs=tuple(edited), watched_entries=tuple(torch.arange(target.numel())
                                                    for target in targets),
        targets=tuple(targets))


def dual_edit(model: expression_evaluation.EvaluatedModel, slot_name: str,
              problem: constrained_edit.ConstrainedEditProblem
              ) -> tuple[factored_slot_step.SlotEditOutcome, float]:
    start = time.perf_counter()
    reading = slot_reading.slot_reading(model.graph, slot_name)
    protected = problem.constrained_inputs[problem.edited_count:]
    key_size = factored_slot_step.slot_layout(
        reading, tuple(problem.weights[slot_name].shape)).key_size()
    keys = factored_slot_step.stacked_key_rows(model, reading, protected, problem.weights,
                                               key_size)
    slot_problem = factored_slot_step.general_slot_problem(
        model, reading, watched_requirement_of(problem), keys, problem.weights)
    outcome = factored_slot_step.general_gauss_newton_edit(model, slot_problem,
                                                           problem.weights, DUAL_SETTINGS)
    return outcome, time.perf_counter() - start


def residual_cells(case: constrained_edit_problems.SlotEditCase, slot_name: str,
                   change: torch.Tensor) -> tuple[str, str, str]:
    residuals = constrained_edit.constraint_residuals(
        case.factors.model_of, case.problem,
        constrained_edit.with_changes(case.problem.weights, {slot_name: change}))
    return (f'{residuals.edit_residual:.1e}', f'{residuals.protected_drift:.1e}',
            f'{float(change.norm()):.3f}')


def benchmark_value_slot() -> None:
    print_row(('distribution', 'sizes', 'solver', 'time (s)', 'iterations',
               'edit residual', 'protected drift', 'change norm'))
    print_row(('---',) * 8)
    for distribution in constrained_edit_problems.WeightDistribution:
        for model_size, heads, head_width in ATTENTION_SIZES:
            sizes = {'x': ATTENTION_SEQUENCE_LENGTH, 'm': model_size, 'h': heads,
                     'k': head_width}
            torch.manual_seed(0)
            setting = constrained_edit_problems.attention_setting(sizes)
            case = constrained_edit_problems.random_slot_edit(setting, 'W^{V}', 1, 2,
                                                              distribution=distribution)
            label = (distribution.value, f'm={model_size} h={heads} k={head_width}')
            for solver in (constrained_edit.EditSolver.STRUCTURED,
                           constrained_edit.EditSolver.MATRIX_FREE):
                if (solver is constrained_edit.EditSolver.MATRIX_FREE
                        and distribution is constrained_edit_problems.WeightDistribution.GAUSSIAN):
                    print_row((*label, solver.value, 'not run, stopped at relative residual '
                               '0.08 to 0.14 after 3000 iterations in experiment 7', '', '',
                               '', ''))
                    continue
                start = time.perf_counter()
                try:
                    solve = constrained_edit.affine_edit(solver, case.factors, case.problem)
                except constrained_edit.MatrixFreeConvergenceError as failure:
                    print_row((*label, solver.value, f'{time.perf_counter() - start:.2f}',
                               f'no convergence: {failure}', '', '', ''))
                    continue
                print_row((*label, solver.value, f'{time.perf_counter() - start:.2f}',
                           str(solve.iterations),
                           *residual_cells(case, 'W^{V}', solve.changes['W^{V}'])))
            model = expression_evaluation.evaluated_model(
                attention_is_all_you_need.encoder_self_attention(), sizes)
            outcome, seconds = dual_edit(model, 'W^{V}', case.problem)
            print_row((*label, 'dual, key-orthogonal', f'{seconds:.2f}',
                       str(outcome.iterations),
                       *residual_cells(case, 'W^{V}', outcome.weight_change)))
    print(f'peak resident memory {peak_gigabytes():.2f} GB\n', flush=True)


def benchmark_expansion_slot() -> None:
    print_row(('sizes', 'target shift', 'solver', 'time (s)', 'iterations',
               'edit residual', 'protected drift', 'change norm'))
    print_row(('---',) * 8)
    for model_size, hidden_size, protected_count, target_shift in GAUSS_NEWTON_CASES:
        torch.manual_seed(0)
        setting = constrained_edit_problems.feed_forward_setting(model_size, hidden_size)
        case = constrained_edit_problems.random_slot_edit(
            setting, 'W1', protected_count // 4, protected_count, target_shift)
        label = (f'm={model_size} f={hidden_size} n={protected_count}+{protected_count // 4}',
                 f'{target_shift:g}')
        for solver in (constrained_edit.EditSolver.STRUCTURED,
                       constrained_edit.EditSolver.MATRIX_FREE):
            if solver is constrained_edit.EditSolver.STRUCTURED and target_shift > 0.5:
                print_row((*label, solver.value, 'not run, 29.7 s in experiment 7', '', '',
                           '', ''))
                continue
            start = time.perf_counter()
            try:
                edit = constrained_edit.gauss_newton_edit(
                    solver, case.factors, case.problem, GAUSS_NEWTON_TOLERANCE,
                    GAUSS_NEWTON_ITERATION_LIMIT, MATRIX_FREE_ITERATION_LIMIT)
            except constrained_edit.MatrixFreeConvergenceError as failure:
                print_row((*label, solver.value, f'{time.perf_counter() - start:.2f}',
                           f'no convergence: {failure}', '', '', ''))
                continue
            print_row((*label, solver.value, f'{time.perf_counter() - start:.2f}',
                       str(len(edit.iterations)), *residual_cells(case, 'W1', edit.change)))
        model = expression_evaluation.evaluated_model(
            constrained_edit_problems.feed_forward_network(), setting.sizes)
        outcome, seconds = dual_edit(model, 'W1', case.problem)
        print_row((*label, 'dual, key-orthogonal', f'{seconds:.2f}', str(outcome.iterations),
                   *residual_cells(case, 'W1', outcome.weight_change)))
    print(f'peak resident memory {peak_gigabytes():.2f} GB\n', flush=True)


def float64_weights(model: surgery.transformers.GPT2LMHeadModel) -> inverse_problem.SlotWeights:
    return {name: value.double() for name, value in
            (pretrained_gpt2_weights.block_weights(model, LAST_LAYER)
             | pretrained_gpt2_weights.unembedding_weights(model)).items()}


def last_block_inputs(model: surgery.transformers.GPT2LMHeadModel,
                      token_ids: torch.Tensor) -> inverse_problem.ModelInputs:
    stream = pretrained_gpt2_weights.residual_streams(model, token_ids)[LAST_LAYER].double()
    return (stream, pretrained_gpt2_weights.causal_mask(stream.shape[0], torch.float64))


def raised_target(evaluated: expression_evaluation.EvaluatedModel,
                  weights: inverse_problem.SlotWeights, model_inputs: inverse_problem.ModelInputs,
                  target: int) -> tuple[torch.Tensor, torch.Tensor]:
    '''The flat entries of the target logit and the competitors at the last position,
    and their required values.'''
    with torch.no_grad():
        logits = evaluated.run(model_inputs, weights)
    last = logits[-1]
    competitors = [int(entry) for entry in last.argsort(descending=True)
                   if int(entry) != target][:COMPETITOR_COUNT]
    entries = torch.tensor([target, *competitors])
    values = last[entries].clone()
    values[0] = last.max() + LOGIT_MARGIN
    return (logits.shape[1] * (logits.shape[0] - 1) + entries, values)


def gpt2_problem(cache_folder: str, sentences: int, decision_slots: frozenset[str]
                 ) -> tuple[inverse_problem.InverseProblem, expression_evaluation.EvaluatedModel]:
    model, tokenizer = surgery.loaded_model(cache_folder)
    pretrained_edits.untie_in_place(model)
    edits = tuple(pretrained_edits.tokenised_edit(tokenizer, edit) for edit in surgery.EDITS)
    protected = pretrained_edits.tokenised_sentences(
        tokenizer, surgery.protected_sentences()[:sentences])
    sizes = pretrained_gpt2_weights.sizes_of(model.config, 1)
    expression = pretrained_gpt2_expression.gpt2_block_with_unembedding(
        pretrained_gpt2_expression.gpt2_axes(), sizes.head_width)
    evaluated = expression_evaluation.evaluated_model(expression, sizes.by_axis_name())
    weights = float64_weights(model)
    edit_inputs = tuple(last_block_inputs(model, edit.prompt) for edit in edits)
    raised = [raised_target(evaluated, weights, model_inputs, edit.target)
              for model_inputs, edit in zip(edit_inputs, edits)]
    problem = inverse_problem.InverseProblem(
        model=expression, decision_slots=decision_slots,
        specification=inverse_problem.Specification(
            requirements=(inverse_problem.PartialOutputConstraint(
                inputs=edit_inputs, selected_entries=tuple(entries for entries, _ in raised),
                targets=tuple(values for _, values in raised)),),
            preservations=(inverse_problem.PreservationOnSamples(
                inputs=tuple(last_block_inputs(model, sentence) for sentence in protected)),)),
        sizes=sizes.by_axis_name(), weights=weights)
    return problem, evaluated


def result_cells(state: compiler_passes.CompilationState) -> tuple[str, ...]:
    result = state.result
    if isinstance(result, solution_program.Refusal):
        return (f'refused {result.ground.name}, implication {result.implication}', '', '', '')
    report = state.verification
    return (result.describe(), f'{report.edit_residual:.1e}', f'{report.protected_drift:.1e}',
            f'{report.change_norm:.3f}')


def run_gpt2(cache_folder: str, sentences: int) -> None:
    print_row(('decision slots', 'classification', 'solver choice', 'result', 'edit residual',
               'protected drift', 'change norm', 'time (s)'))
    print_row(('---',) * 8)
    for decision_slots in (frozenset(GPT2_DECISION_SLOTS),
                           *(frozenset({slot}) for slot in GPT2_DECISION_SLOTS)):
        problem, _ = gpt2_problem(cache_folder, sentences, decision_slots)
        start = time.perf_counter()
        state = compiler_passes.compile_inverse_problem(problem)
        seconds = time.perf_counter() - start
        choices = '; '.join(f'{slot} {choice.chosen.solver.name if choice.chosen else None}, '
                            f'condition {choice.key_gram_condition_on_used_span:.1e}'
                            for slot, choice in state.solver_choices)
        classification = (state.classification.problem_class.name
                          if state.classification else 'not reached')
        print_row((', '.join(sorted(decision_slots)), classification, choices,
                   *result_cells(state), f'{seconds:.1f}'))
        print(f'peak resident memory {peak_gigabytes():.2f} GB', flush=True)


if __name__ == '__main__':
    warnings.filterwarnings('ignore', category=FutureWarning)
    warnings.filterwarnings('ignore', category=UserWarning)
    match ExperimentPart(sys.argv[1]):
        case ExperimentPart.BOTTLENECK:
            benchmark_value_slot()
            benchmark_expansion_slot()
        case ExperimentPart.GPT2:
            run_gpt2(sys.argv[2], int(sys.argv[3]))
