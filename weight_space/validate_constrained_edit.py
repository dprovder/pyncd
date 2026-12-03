# Claude Opus 5.5, effort 10.
'''Checking the three solvers of `weight_space.algebra.constrained_edit` against
each other at small sizes.

For W2 of a feed-forward network and W^{O} and W^{V} of the encoder self-attention,
the structured, matrix-free and explicit minimum-norm edits must agree to
`AGREEMENT_TOLERANCE` relative to the norm of the explicit edit and reach every
constraint to `CONSTRAINT_TOLERANCE`. For W1 the Gauss-Newton edit with the
structured and the matrix-free solver must reach every constraint to
`CONSTRAINT_TOLERANCE`. W^{V} and W^{O} solved together, linearised, must agree
between the matrix-free and explicit solvers.

The folder of this file is taken off the import path, because its `algebra`
folder would otherwise hide the package's top-level `algebra`.
'''
import pathlib
import sys
import warnings

FEATURE_FOLDER = pathlib.Path(__file__).resolve().parent
sys.path = [str(FEATURE_FOLDER.parent),
            *(entry for entry in sys.path
              if pathlib.Path(entry or '.').resolve() != FEATURE_FOLDER)]

import torch  # noqa: E402

import weight_space.algebra.constrained_edit as constrained_edit  # noqa: E402
import weight_space.algebra.constrained_edit_problems as constrained_edit_problems  # noqa: E402

AGREEMENT_TOLERANCE = 1e-8
CONSTRAINT_TOLERANCE = 1e-8
ATTENTION_SIZES = {'x': 3, 'm': 12, 'h': 2, 'k': 6}


def report(label: str, holds: bool, detail: str) -> dict[str, bool]:
    print(f'  {"ok" if holds else "FAIL":5} {label:48} {detail}')
    return {label: holds}


def relative_difference(change: torch.Tensor, reference: torch.Tensor) -> float:
    return float((change - reference).norm() / reference.norm())


def check_affine_slot(label: str, setting: constrained_edit_problems.CompiledEditSetting,
                      slot_name: str, edited_count: int,
                      protected_count: int) -> dict[str, bool]:
    case = constrained_edit_problems.random_slot_edit(
        setting, slot_name, edited_count, protected_count)
    changes = {solver: constrained_edit.affine_edit(
        solver, case.factors, case.problem).changes[slot_name]
        for solver in constrained_edit.EditSolver}
    reference = changes[constrained_edit.EditSolver.EXPLICIT]
    differences = {solver: relative_difference(change, reference)
                   for solver, change in changes.items()}
    residuals = {solver: constrained_edit.constraint_residuals(
        case.factors.model_of, case.problem,
        constrained_edit.with_changes(case.problem.weights, {slot_name: change}))
        for solver, change in changes.items()}
    worst_residual = max(max(residual.edit_residual, residual.protected_drift)
                         for residual in residuals.values())
    return report(
        label, max(differences.values()) < AGREEMENT_TOLERANCE
        and worst_residual < CONSTRAINT_TOLERANCE,
        f'structured {differences[constrained_edit.EditSolver.STRUCTURED]:.1e}, '
        f'matrix-free {differences[constrained_edit.EditSolver.MATRIX_FREE]:.1e} from '
        f'explicit; largest constraint residual {worst_residual:.1e}')


def check_gauss_newton() -> dict[str, bool]:
    case = constrained_edit_problems.random_slot_edit(
        constrained_edit_problems.feed_forward_setting(6, 32), 'W1', 1, 3)
    results: dict[str, bool] = {}
    for solver in (constrained_edit.EditSolver.STRUCTURED,
                   constrained_edit.EditSolver.MATRIX_FREE):
        edit = constrained_edit.gauss_newton_edit(
            solver, case.factors, case.problem, CONSTRAINT_TOLERANCE, iteration_limit=20)
        last = edit.iterations[-1].residuals
        results |= report(
            f'ffn W1 Gauss-Newton, {solver.value}',
            max(last.edit_residual, last.protected_drift) < CONSTRAINT_TOLERANCE,
            f'{len(edit.iterations)} iterations, edit residual {last.edit_residual:.1e},'
            f' protected drift {last.protected_drift:.1e}, sign changes '
            f'{[iteration.slot_output_sign_changes for iteration in edit.iterations]}')
    return results


def check_two_slots_linearised() -> dict[str, bool]:
    case = constrained_edit_problems.random_slot_edit(
        constrained_edit_problems.attention_setting(ATTENTION_SIZES), 'W^{O}', 1, 1)
    slot_names = ('W^{V}', 'W^{O}')
    misses = constrained_edit.constraint_misses(
        case.factors.model_of, case.problem, case.problem.weights)
    arguments = (case.factors.model_of, case.problem.weights, slot_names,
                 case.problem.constrained_inputs, misses)
    matrix_free = constrained_edit.matrix_free_changes(*arguments).changes
    explicit = constrained_edit.explicit_changes(*arguments).changes
    difference = max(relative_difference(matrix_free[name], explicit[name])
                     for name in slot_names)
    return report('attention W^{V} and W^{O} together, linearised',
                  difference < AGREEMENT_TOLERANCE,
                  f'matrix-free {difference:.1e} from explicit')


def cases() -> dict[str, bool]:
    attention = constrained_edit_problems.attention_setting(ATTENTION_SIZES)
    return (check_affine_slot('ffn W2 m=6 f=10', constrained_edit_problems.
                              feed_forward_setting(6, 10), 'W2', 2, 4)
            | check_affine_slot('attention W^{O}', attention, 'W^{O}', 1, 1)
            | check_affine_slot('attention W^{V}', attention, 'W^{V}', 1, 1)
            | check_gauss_newton()
            | check_two_slots_linearised())


if __name__ == '__main__':
    warnings.filterwarnings('ignore', category=FutureWarning)
    warnings.filterwarnings('ignore', category=UserWarning)
    torch.manual_seed(0)
    results = cases()
    failed = [label for label, holds in results.items() if not holds]
    print('all ok' if not failed else f'FAILED: {failed}')
    sys.exit(1 if failed else 0)
