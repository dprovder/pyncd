# Claude Opus 5.5, effort 10.
'''Checking the ablation claims of phase 4 of the inverse compiler that hold by the
structure of the models, on small random models in float64.

Each case prints one line. Every problem is a teacher problem of
`compiler_ablations`, whose target a change orthogonal to the derived protected keys
reaches exactly. The claims are these. Protected keys supplied by hand from one read
of a recurrent weight, from the first read of a weight applied twice, from the last
token of a weight read at every token, or with the bias left out of a biased
read-out, let the protected outputs drift, and the derived keys keep them to
rounding. A hand choice that spans the derived keys, the first read of a weight
read twice at one key, keeps them as well. The balanced gauge removes the
dependence of the least-norm edit on the point of the positive-scaling orbit, and
every derived generator of the suite keeps the function. A weight applied twice
has no positive-scaling generator, because a rescaling of its hidden units changes
the function. Solved with no feasibility test, a slot whose protected keys span
its key space gives a change of enormous norm from the closed form and a
compromise from least squares, where the compiler refuses with a proof. Solved by
the explicit Jacobian of every protected output, the same problems are met with a
change no larger than the key-orthogonal one, from a matrix holding a row per
protected output. ROME's update on a small random GPT-2 has rank one and leaves
every key orthogonal to `C⁻¹ k*` with its output unchanged.

The folder of this file is taken off the import path, because its `algebra`
folder would otherwise hide the package's top-level `algebra`.
'''
import math
import pathlib
import sys

FEATURE_FOLDER = pathlib.Path(__file__).resolve().parent
sys.path = [str(FEATURE_FOLDER.parent),
            *(entry for entry in sys.path
              if pathlib.Path(entry or '.').resolve() != FEATURE_FOLDER)]

import torch  # noqa: E402
import transformers  # noqa: E402

import weight_space.algebra.rank_one_memory_edits as rank_one_memory_edits  # noqa: E402
import weight_space.inverse_compiler.algebra.architecture_expressions as architecture_expressions  # noqa: E402
import weight_space.inverse_compiler.algebra.compiler_ablations as compiler_ablations  # noqa: E402
import weight_space.inverse_compiler.data_structure.solution_program as solution_program  # noqa: E402

ROUNDING_DRIFT = 1e-12
VISIBLE_DRIFT = 1e-6
EXACT_RESIDUAL = 1e-10
FUNCTION_AGREEMENT = 1e-10
ORBIT_DEPENDENCE = 1e-3
BLIND_CHANGE_NORM = 1e3
HandKeyChoice = compiler_ablations.HandKeyChoice


def report(label: str, holds: bool, detail: str) -> dict[str, bool]:
    print(f'  {"ok" if holds else "FAIL":4}  {label:62} {detail}', flush=True)
    return {label: holds}


def hand_and_derived_drift(builder: object, slot: str, protected_count: int,
                           choice: HandKeyChoice) -> tuple[compiler_ablations.SlotSolve,
                                                           compiler_ablations.SlotSolve]:
    setting = compiler_ablations.random_setting(builder())
    teacher = compiler_ablations.teacher_problem(setting, slot, protected_count)
    solves = tuple(compiler_ablations.solved_with_protected_keys(
        setting, teacher, compiler_ablations.hand_protected_keys(
            setting, slot, teacher.protected, keys))
        for keys in (choice, HandKeyChoice.DERIVED))
    return solves[0], solves[1]


def hand_keys_case(label: str, builder: object, slot: str, protected_count: int,
                   choice: HandKeyChoice, hand_drifts: bool) -> dict[str, bool]:
    hand, derived = hand_and_derived_drift(builder, slot, protected_count, choice)
    hand_holds = (hand.protected_drift > VISIBLE_DRIFT if hand_drifts
                  else hand.protected_drift < ROUNDING_DRIFT)
    holds = (hand_holds and derived.protected_drift < ROUNDING_DRIFT
             and hand.edit_residual < EXACT_RESIDUAL and derived.edit_residual < EXACT_RESIDUAL)
    return report(label, holds, f'drift with hand keys {hand.protected_drift:.1e}, with '
                                f'derived keys {derived.protected_drift:.1e}; residuals '
                                f'{hand.edit_residual:.1e} and {derived.edit_residual:.1e}')


def check_hand_keys() -> dict[str, bool]:
    return (hand_keys_case('recurrent Wrec, keys of the last read only',
                           architecture_expressions.recurrent_network, 'Wrec', 1,
                           HandKeyChoice.LAST_READ_ONLY, True)
            | hand_keys_case('weight applied twice, keys of the first read only',
                             architecture_expressions.self_composed_network, 'WT', 1,
                             HandKeyChoice.FIRST_READ_ONLY, True)
            | hand_keys_case('softmax attention W^{Q}, keys at the last token only',
                             architecture_expressions.softmax_attention, 'W^{Q}', 1,
                             HandKeyChoice.LAST_ROW_OF_EACH_READ, True)
            | hand_keys_case('residual W3, the model input in place of the stream',
                             architecture_expressions.residual_network, 'W3', 3,
                             HandKeyChoice.MODEL_INPUT, True)
            | hand_keys_case('tied T read twice at one key, first read suffices',
                             architecture_expressions.tied_network, 'WT', 3,
                             HandKeyChoice.FIRST_READ_ONLY, False))


def check_bias_left_out() -> dict[str, bool]:
    setting = compiler_ablations.random_setting(architecture_expressions.residual_network())
    teacher = compiler_ablations.teacher_problem(setting, 'W5', 3)
    unit, left_out = (compiler_ablations.read_out_with_bias_solve(
        setting, teacher, 'W5', 'b5', column) for column in compiler_ablations.BiasKeyColumn)
    holds = (unit.protected_drift < ROUNDING_DRIFT and left_out.protected_drift > VISIBLE_DRIFT
             and unit.edit_residual < EXACT_RESIDUAL and left_out.edit_residual < EXACT_RESIDUAL)
    return report('biased read-out {W5, b5}, bias left out of the keys', holds,
                  f'drift with the unit column {unit.protected_drift:.1e}, with it left out '
                  f'{left_out.protected_drift:.1e}')


def check_balanced_gauge() -> dict[str, bool]:
    results = {}
    for builder, slot in ((architecture_expressions.feed_forward_network, 'W2'),
                          (architecture_expressions.contracted_parameter_network, 'Wout')):
        setting = compiler_ablations.random_setting(builder())
        spread = compiler_ablations.orbit_spread(
            setting, compiler_ablations.teacher_problem(setting, slot, 3))
        holds = (spread.generator_count >= 1
                 and spread.function_kept_by_orbit < FUNCTION_AGREEMENT
                 and spread.plain_spread > ORBIT_DEPENDENCE
                 and spread.balanced_spread < FUNCTION_AGREEMENT)
        results |= report(f'{setting.architecture.name} {slot}: gauge removes orbit dependence',
                          holds, f'{spread.generator_count} scaling generator; unedited '
                                 f'function moves {spread.function_kept_by_orbit:.1e}; edited '
                                 f'spread {spread.plain_spread:.2e} plain, '
                                 f'{spread.balanced_spread:.1e} balanced')
    return results


def check_weight_applied_twice_has_no_scaling() -> dict[str, bool]:
    setting = compiler_ablations.random_setting(
        architecture_expressions.self_composed_network())
    generators = compiler_ablations.positive_scaling_generators(setting)
    weight = setting.weights['WT']
    generator = torch.Generator().manual_seed(4)
    scale = torch.exp(torch.randn(weight.shape[0], dtype=torch.float64, generator=generator))
    rescaled = {'WT': weight / scale[:, None] * scale[None, :]}
    model_input = setting.drawn_input(generator)
    with torch.no_grad():
        moved = float((setting.model.run(model_input, rescaled)
                       - setting.model.run(model_input, setting.weights)).abs().max())
    return report('weight applied twice: no scaling generator, rescaling moves it',
                  not generators and moved > ORBIT_DEPENDENCE,
                  f'{len(generators)} scaling generators; D⁻¹ T D moves the output by '
                  f'{moved:.2e}')


def check_blind_solves() -> dict[str, bool]:
    setting = compiler_ablations.random_setting(architecture_expressions.feed_forward_network())
    teacher = compiler_ablations.teacher_problem(
        setting, 'W2', 40, change_of_teacher=compiler_ablations.random_teacher_change)
    result = compiler_ablations.timed_compilation(teacher.problem).state.result
    closed = compiler_ablations.blind_closed_form(setting, teacher)
    stacked = compiler_ablations.blind_stacked_least_squares(setting, teacher)
    holds = (isinstance(result, solution_program.Refusal) and result.proves_infeasibility()
             and closed.change_norm > BLIND_CHANGE_NORM
             and closed.protected_drift > 1.0
             and stacked.edit_residual > VISIBLE_DRIFT
             and stacked.protected_drift > VISIBLE_DRIFT)
    return report('spanning keys: compiler proves, blind solves fail silently', holds,
                  f'blind closed form ‖Δ‖ {closed.change_norm:.1e}, drift '
                  f'{closed.protected_drift:.1e}; least squares residual '
                  f'{stacked.edit_residual:.1e}, drift {stacked.protected_drift:.1e}')


def check_explicit_jacobian() -> dict[str, bool]:
    results = {}
    for builder, slot, protected_count in (
            (architecture_expressions.feed_forward_network, 'W1', 3),
            (architecture_expressions.recurrent_network, 'Wrec', 1)):
        setting = compiler_ablations.random_setting(builder())
        teacher = compiler_ablations.teacher_problem(setting, slot, protected_count)
        dual = compiler_ablations.solved_with_protected_keys(
            setting, teacher, compiler_ablations.derived_protected_keys(
                setting, slot, teacher.protected))
        explicit = compiler_ablations.gauss_newton_by_rows(
            setting, teacher, compiler_ablations.RowSolver.EXPLICIT_JACOBIAN)
        holds = (dual.edit_residual < EXACT_RESIDUAL and explicit.edit_residual < EXACT_RESIDUAL
                 and dual.protected_drift < ROUNDING_DRIFT
                 and explicit.protected_drift < VISIBLE_DRIFT
                 and explicit.change_norm <= dual.change_norm + 1e-12
                 and explicit.largest_matrix_bytes > dual.largest_matrix_bytes)
        results |= report(f'{setting.architecture.name} {slot}: explicit Jacobian of every row',
                          holds, f'‖Δ‖ explicit {explicit.change_norm:.4f}, dual '
                                 f'{dual.change_norm:.4f}; drift {explicit.protected_drift:.1e} '
                                 f'and {dual.protected_drift:.1e}; largest matrix '
                                 f'{explicit.largest_matrix_bytes} and '
                                 f'{dual.largest_matrix_bytes} bytes')
    return results


def random_contexts(row_count: int, generator: torch.Generator,
                    vocabulary_size: int) -> rank_one_memory_edits.PaddedContexts:
    token_ids = torch.randint(0, vocabulary_size, (row_count, 6), generator=generator)
    return rank_one_memory_edits.PaddedContexts(
        token_ids=token_ids, attention_mask=torch.ones_like(token_ids),
        last_positions=torch.full((row_count,), 5), subject_positions=torch.full((row_count,), 2))


def check_rome_update_is_rank_one() -> dict[str, bool]:
    torch.manual_seed(0)
    transformers.logging.set_verbosity_error()
    vocabulary_size, layer = 40, 1
    model = transformers.GPT2LMHeadModel(transformers.GPT2Config(
        vocab_size=vocabulary_size, n_positions=16, n_embd=12, n_layer=3, n_head=2,
        bos_token_id=0, eos_token_id=0)).eval()
    generator = torch.Generator().manual_seed(1)
    contexts = rank_one_memory_edits.EditContexts(
        target=7, rewriting=random_contexts(4, generator, vocabulary_size),
        essence=random_contexts(1, generator, vocabulary_size))
    second_moment = rank_one_memory_edits.contraction_key_second_moments(
        model, (layer,), (torch.randint(0, vocabulary_size, (4, 16), generator=generator),)
    )[layer]
    edit = rank_one_memory_edits.rome_change(model, layer, contexts, second_moment, -math.inf)
    key = rank_one_memory_edits.mean_contraction_key(model, layer, contexts.rewriting)
    untouched_keys = torch.linalg.svd(torch.linalg.solve(second_moment, key)[None])[2][1:]
    untouched_change = float((untouched_keys @ edit.change).abs().max())
    rank = int(torch.linalg.matrix_rank(edit.change))
    return report('ROME: rank one, no change at keys orthogonal to C⁻¹ k*',
                  rank == 1 and untouched_change < ROUNDING_DRIFT
                  and float((key @ edit.change).norm()) > VISIBLE_DRIFT,
                  f'rank {rank}; largest output change at those keys {untouched_change:.1e}')


CHECKS = (check_hand_keys, check_bias_left_out, check_balanced_gauge,
          check_weight_applied_twice_has_no_scaling, check_blind_solves,
          check_explicit_jacobian, check_rome_update_is_rank_one)


def cases() -> dict[str, bool]:
    results: dict[str, bool] = {}
    for check in CHECKS:
        results |= check()
    return results


if __name__ == '__main__':
    torch.set_num_threads(1)
    outcome = cases()
    failed = [label for label, holds in outcome.items() if not holds]
    print('all ok' if not failed else f'{len(failed)} failed')
    sys.exit(1 if failed else 0)
