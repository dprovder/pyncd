# Claude Opus 5.5, effort 10.
'''Timing the three solvers of `weight_space.algebra.constrained_edit`.

Each row reports the median wall time of three runs, the peak resident memory of
the process during one run above the resident memory before it, the relative
difference of the edit from the reference edit, and the two constraint residuals.
The reference is the explicit edit where it was computed and the structured edit
otherwise. The peak is read from `VmHWM` in `/proc/self/status` after writing `5`
to `/proc/self/clear_refs`, which resets it, so it counts every allocation of the
process and is a Linux measurement. The explicit solver is skipped when its
Jacobian alone would exceed `EXPLICIT_BYTE_LIMIT`.

The script is not run by the validator. Run it from the repository root with
`python weight_space/benchmark_constrained_edit.py`.
'''
import pathlib
import statistics
import sys
import time
import warnings
from collections.abc import Callable
from dataclasses import dataclass

FEATURE_FOLDER = pathlib.Path(__file__).resolve().parent
sys.path = [str(FEATURE_FOLDER.parent),
            *(entry for entry in sys.path
              if pathlib.Path(entry or '.').resolve() != FEATURE_FOLDER)]

import torch  # noqa: E402

import weight_space.algebra.constrained_edit as constrained_edit  # noqa: E402
import weight_space.algebra.constrained_edit_problems as constrained_edit_problems  # noqa: E402
import weight_space.algebra.structured_jacobian as structured_jacobian  # noqa: E402

EXPLICIT_BYTE_LIMIT = 2 * 1024 ** 3
REPEATS = 3
FEED_FORWARD_SIZES = ((48, 192, 24), (128, 512, 64), (256, 1024, 128), (512, 2048, 256))
ATTENTION_SEQUENCE_LENGTH = 6
ATTENTION_SIZES = ((48, 4, 12), (128, 4, 32), (256, 8, 32), (512, 8, 64))
GAUSS_NEWTON_CASES = ((48, 192, 24, 0.1), (48, 192, 24, 1.0), (64, 256, 32, 0.1))
GAUSS_NEWTON_TOLERANCE = 1e-8
GAUSS_NEWTON_ITERATION_LIMIT = 15
MATRIX_FREE_ITERATION_LIMIT = 3000
ATTENTION_CASES = (
    ('W^{O}', constrained_edit_problems.WeightDistribution.GAUSSIAN, 512),
    ('W^{V}', constrained_edit_problems.WeightDistribution.GAUSSIAN, 256),
    ('W^{V}', constrained_edit_problems.WeightDistribution.ORTHOGONAL, 512))


@dataclass(frozen=True)
class Measurement[T]:
    result: T
    median_seconds: float
    peak_megabytes: float


def resident_kilobytes(field: str) -> int:
    for line in pathlib.Path('/proc/self/status').read_text().splitlines():
        if line.startswith(field):
            return int(line.split()[1])
    raise LookupError(f'{field} is not in /proc/self/status')


def measured[T](compute: Callable[[], T]) -> Measurement[T]:
    pathlib.Path('/proc/self/clear_refs').write_text('5')
    resident_before = resident_kilobytes('VmRSS')
    start = time.perf_counter()
    result = compute()
    durations = [time.perf_counter() - start]
    peak_megabytes = (resident_kilobytes('VmHWM') - resident_before) / 1024
    for _ in range(REPEATS - 1):
        start = time.perf_counter()
        compute()
        durations.append(time.perf_counter() - start)
    return Measurement(result=result, median_seconds=statistics.median(durations),
                       peak_megabytes=peak_megabytes)


def print_header() -> None:
    print(f'| slot | sizes | solver | time (s) | peak RSS (MB) | difference | '
          f'edit residual | protected drift | inner iterations |')
    print('|---|---|---|---|---|---|---|---|---|')


def explicit_fits(case: constrained_edit_problems.SlotEditCase, slot_name: str) -> bool:
    output_count = sum(output.numel() for output in case.problem.required_outputs)
    return constrained_edit.explicit_jacobian_bytes(
        output_count, case.problem.weights[slot_name].numel()) <= EXPLICIT_BYTE_LIMIT


def edit_or_failure(
        solver: constrained_edit.EditSolver,
        case: constrained_edit_problems.SlotEditCase
) -> constrained_edit.LinearisedSolve | constrained_edit.MatrixFreeConvergenceError:
    try:
        return constrained_edit.affine_edit(solver, case.factors, case.problem,
                                            MATRIX_FREE_ITERATION_LIMIT)
    except constrained_edit.MatrixFreeConvergenceError as failure:
        return failure


def benchmark_affine_slot(case: constrained_edit_problems.SlotEditCase, slot_name: str,
                          sizes_label: str) -> None:
    solvers = [constrained_edit.EditSolver.STRUCTURED,
               constrained_edit.EditSolver.MATRIX_FREE]
    if explicit_fits(case, slot_name):
        solvers.append(constrained_edit.EditSolver.EXPLICIT)
    measurements = {solver: measured(lambda: edit_or_failure(solver, case))
                    for solver in solvers}
    reference = measurements[solvers[-1] if len(solvers) == 3
                             else constrained_edit.EditSolver.STRUCTURED]
    reference_change = reference.result.changes[slot_name]
    for solver, measurement in measurements.items():
        if isinstance(measurement.result, constrained_edit.MatrixFreeConvergenceError):
            print(f'| {slot_name} | {sizes_label} | {solver.value} | '
                  f'{measurement.median_seconds:.3f} | {measurement.peak_megabytes:.0f} | '
                  f'no convergence: {measurement.result} | | | |')
            continue
        change = measurement.result.changes[slot_name]
        residuals = constrained_edit.constraint_residuals(
            case.factors.model_of, case.problem,
            constrained_edit.with_changes(case.problem.weights, {slot_name: change}))
        difference = float((change - reference_change).norm() / reference_change.norm())
        print(f'| {slot_name} | {sizes_label} | {solver.value} | '
              f'{measurement.median_seconds:.3f} | {measurement.peak_megabytes:.0f} | '
              f'{difference:.1e} | {residuals.edit_residual:.1e} | '
              f'{residuals.protected_drift:.1e} | {measurement.result.iterations} |')
    if len(solvers) == 2:
        print(f'| {slot_name} | {sizes_label} | explicit | skipped, Jacobian above '
              f'{EXPLICIT_BYTE_LIMIT / 1024 ** 3:.0f} GB | | | | | |')


def benchmark_feed_forward_second_layer() -> None:
    for model_size, hidden_size, protected_count in FEED_FORWARD_SIZES:
        case = constrained_edit_problems.random_slot_edit(
            constrained_edit_problems.feed_forward_setting(model_size, hidden_size),
            'W2', protected_count // 4, protected_count)
        benchmark_affine_slot(case, 'W2', f'm={model_size} f={hidden_size} '
                              f'n={protected_count}+{protected_count // 4}')


def benchmark_attention() -> None:
    for model_size, heads, head_size in ATTENTION_SIZES:
        setting = constrained_edit_problems.attention_setting(
            {'x': ATTENTION_SEQUENCE_LENGTH, 'm': model_size, 'h': heads, 'k': head_size})
        label = f'x={ATTENTION_SEQUENCE_LENGTH} m={model_size} h={heads} k={head_size} 2+1'
        for slot_name, distribution, largest_model_size in ATTENTION_CASES:
            if model_size > largest_model_size:
                continue
            benchmark_affine_slot(
                constrained_edit_problems.random_slot_edit(
                    setting, slot_name, 1, 2, distribution=distribution),
                slot_name, f'{label} {distribution.value}')


def benchmark_downstream_construction() -> None:
    '''The time to build `M` for W^{V}, with one forward-mode derivative per
    column as `structured_jacobian.downstream_on_row_space` does, and with the
    columns batched by `torch.func.vmap` in `constrained_edit`.'''
    print('\n| sizes | columns of M | per-column loop (s) | vmap (s) |')
    print('|---|---|---|---|')
    for model_size, heads, head_size in ATTENTION_SIZES[:1]:
        setting = constrained_edit_problems.attention_setting(
            {'x': ATTENTION_SEQUENCE_LENGTH, 'm': model_size, 'h': heads, 'k': head_size})
        case = constrained_edit_problems.random_slot_edit(setting, 'W^{V}', 1, 2)
        weights = case.problem.weights
        inputs = case.problem.constrained_inputs
        rows = [structured_jacobian.activation_rows(case.factors.activation_of(
            *model_inputs, *weights.values()), case.factors.site)
            for model_inputs in inputs]
        row_space = structured_jacobian.orthonormal_row_space(torch.cat(rows))
        looped = measured(lambda: structured_jacobian.downstream_on_row_space(
            case.factors, inputs, weights, row_space))
        batched = measured(lambda: torch.cat([
            constrained_edit.downstream_on_row_space_columns(
                case.factors, weights, model_inputs, activation_rows, row_space)
            for model_inputs, activation_rows in zip(inputs, rows)]))
        agreement = float((looped.result - batched.result).abs().max())
        print(f'| m={model_size} | {batched.result.shape[1]} | '
              f'{looped.median_seconds:.3f} | {batched.median_seconds:.3f} '
              f'(difference {agreement:.0e}) |')


def benchmark_gauss_newton() -> None:
    print('\n| sizes | target shift | solver | time (s) | iterations | edit residual | '
          'protected drift | sign changes per iteration | inner iterations |')
    print('|---|---|---|---|---|---|---|---|---|')
    for model_size, hidden_size, protected_count, target_shift in GAUSS_NEWTON_CASES:
        setting = constrained_edit_problems.feed_forward_setting(model_size, hidden_size)
        case = constrained_edit_problems.random_slot_edit(
            setting, 'W1', protected_count // 4, protected_count, target_shift)
        for solver in (constrained_edit.EditSolver.STRUCTURED,
                       constrained_edit.EditSolver.MATRIX_FREE):
            sizes_label = (f'm={model_size} f={hidden_size} n={protected_count}+'
                           f'{protected_count // 4} | {target_shift:g} | '
                           f'{solver.value}')
            start = time.perf_counter()
            try:
                edit = constrained_edit.gauss_newton_edit(
                    solver, case.factors, case.problem, GAUSS_NEWTON_TOLERANCE,
                    GAUSS_NEWTON_ITERATION_LIMIT, MATRIX_FREE_ITERATION_LIMIT)
            except constrained_edit.MatrixFreeConvergenceError as failure:
                print(f'| {sizes_label} | {time.perf_counter() - start:.2f} | '
                      f'no convergence: {failure} | | | | |')
                continue
            seconds = time.perf_counter() - start
            last = edit.iterations[-1].residuals
            print(f'| {sizes_label} | {seconds:.2f} | {len(edit.iterations)} | '
                  f'{last.edit_residual:.1e} | {last.protected_drift:.1e} | '
                  f'{[step.slot_output_sign_changes for step in edit.iterations]} | '
                  f'{[step.inner_iterations for step in edit.iterations]} |')


if __name__ == '__main__':
    warnings.filterwarnings('ignore', category=FutureWarning)
    warnings.filterwarnings('ignore', category=UserWarning)
    torch.manual_seed(0)
    print_header()
    benchmark_feed_forward_second_layer()
    benchmark_attention()
    benchmark_downstream_construction()
    benchmark_gauss_newton()
