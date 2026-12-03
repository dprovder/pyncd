# Claude Opus 5.5, effort 10.
'''Checking the inverse compiler on small random models of ten architectures, with
no solver written for any of them.

Every problem goes through `compiler_passes.compile_inverse_problem`, the one entry
point of the compiler, and each case prints one line. A solvable problem takes its
target from a teacher whose changed slot differs from the weights by a change
orthogonal to every protected key of that slot, read at every read of the slot by
the unedited model, so a solution keeping every protected output exactly is known
to exist. That holds for a slot whose key depends on the slot as well, by the
induction over the reads stated in
`weight_space/inverse_compiler/registries/preservation_pullback.py`. A refused
problem is checked against the claim its refusal makes. A refusal that proves
infeasibility is checked by the rank of the keys.

The folder of this file is taken off the import path, because its `algebra`
folder would otherwise hide the package's top-level `algebra`.
'''
import pathlib
import sys

FEATURE_FOLDER = pathlib.Path(__file__).resolve().parent
sys.path = [str(FEATURE_FOLDER.parent),
            *(entry for entry in sys.path
              if pathlib.Path(entry or '.').resolve() != FEATURE_FOLDER)]

import time  # noqa: E402
from collections.abc import Callable  # noqa: E402
from dataclasses import dataclass, replace  # noqa: E402

import torch  # noqa: E402

import graphs.processing.Hypergraph2Morphism as h2m  # noqa: E402
import weight_space.algebra.solver_plan as solver_plan  # noqa: E402
import weight_space.inverse_compiler.algebra.architecture_expressions as architecture_expressions  # noqa: E402
import weight_space.inverse_compiler.algebra.expression_evaluation as expression_evaluation  # noqa: E402
import weight_space.inverse_compiler.algebra.factored_slot_step as factored_slot_step  # noqa: E402
import weight_space.inverse_compiler.algebra.problem_classification as problem_classification  # noqa: E402
import weight_space.inverse_compiler.algebra.slot_reading as slot_reading  # noqa: E402
import weight_space.inverse_compiler.algebra.solver_selection as solver_selection  # noqa: E402
import weight_space.inverse_compiler.data_structure.inverse_problem as inverse_problem  # noqa: E402
import weight_space.inverse_compiler.data_structure.solution_program as solution_program  # noqa: E402
import weight_space.inverse_compiler.processing.compiler_passes as compiler_passes  # noqa: E402

TEACHER_CHANGE_NORM = 0.05
PROTECTED_COUNT = 3
EXPOSED_DRIFT = 1e-10
SMALL_CONDITION = 1e4
ProblemClass = problem_classification.ProblemClass
Implication = solution_program.Implication


@dataclass(frozen=True, eq=False)
class RandomSetting:
    architecture: architecture_expressions.ArchitectureExpression
    model: expression_evaluation.EvaluatedModel
    weights: inverse_problem.SlotWeights
    draw_input: Callable[[torch.Generator], inverse_problem.ModelInputs]


def report(label: str, holds: bool, detail: str) -> dict[str, bool]:
    print(f'  {"ok" if holds else "FAIL":4}  {label:60} {detail}')
    return {label: holds}


def slot_shapes(setting_model: expression_evaluation.EvaluatedModel,
                sizes: dict[str, int]) -> dict[str, list[int]]:
    return {slot_reading.affine_slots.slot_name(placed.leaf.wraps.tape):
            [sizes[axis.uid._name.to_bodies()] for axis in placed.leaf.cod[0].obj.shape()]
            for placed in slot_reading.placed_leaves(setting_model.graph)
            if slot_reading.is_outer_grab(placed.leaf)}


def random_setting(architecture: architecture_expressions.ArchitectureExpression,
                   seed: int = 0) -> RandomSetting:
    model = expression_evaluation.evaluated_model(architecture.model, architecture.sizes)
    generator = torch.Generator().manual_seed(seed)
    weights = {name: torch.randn(*shape, dtype=torch.float64, generator=generator)
               / max(shape[0], 1) ** 0.5
               for name, shape in sorted(slot_shapes(model, architecture.sizes).items())}
    input_shapes = [[architecture.sizes[axis.uid._name.to_bodies()] for axis in wire.obj.shape()]
                    for wire in model.graph.dom]

    def draw_input(input_generator: torch.Generator) -> inverse_problem.ModelInputs:
        return tuple(
            torch.ones(shape, dtype=torch.float64).tril() if index == 1 and len(shape) == 2
            and shape[0] == shape[1] and len(input_shapes) == 2
            else torch.randn(*shape, dtype=torch.float64, generator=input_generator)
            for index, shape in enumerate(input_shapes))
    return RandomSetting(architecture, model, weights, draw_input)


def isolated_reading(setting: RandomSetting, slot: str) -> slot_reading.SlotReading:
    return slot_reading.slot_reading(setting.model.graph, slot)


def teacher_change(setting: RandomSetting, slot: str,
                   protected: tuple[inverse_problem.ModelInputs, ...],
                   generator: torch.Generator) -> torch.Tensor:
    '''A random change of `slot` orthogonal to its keys at every protected input.'''
    reading = isolated_reading(setting, slot)
    layout = factored_slot_step.slot_layout(reading, tuple(setting.weights[slot].shape))
    keys = factored_slot_step.stacked_key_rows(setting.model, reading, protected,
                                               setting.weights, layout.key_size())
    basis = factored_slot_step.orthonormal_protected_basis(keys, layout.key_size())
    random = torch.randn(layout.key_size(), setting.weights[slot].numel() // layout.key_size(),
                         dtype=torch.float64, generator=generator)
    change = layout.as_slot(random - basis @ (basis.T @ random))
    return change * TEACHER_CHANGE_NORM / change.norm()


def random_change(setting: RandomSetting, slot: str,
                  protected: tuple[inverse_problem.ModelInputs, ...],
                  generator: torch.Generator) -> torch.Tensor:
    '''A random change of `slot` of the teacher norm, for a slot with no pullback rule.'''
    change = torch.randn(setting.weights[slot].shape, dtype=torch.float64, generator=generator)
    return change * TEACHER_CHANGE_NORM / change.norm()


type TeacherChange = Callable[[RandomSetting, str, tuple[inverse_problem.ModelInputs, ...],
                               torch.Generator], torch.Tensor]


def teacher_problem(setting: RandomSetting, decision_slots: frozenset[str], teacher_slot: str,
                    protected_count: int = PROTECTED_COUNT, seed: int = 1,
                    change_of_teacher: TeacherChange = teacher_change
                    ) -> inverse_problem.InverseProblem:
    generator = torch.Generator().manual_seed(seed)
    protected = tuple(setting.draw_input(generator) for _ in range(protected_count))
    edit_input = setting.draw_input(generator)
    teacher = setting.weights | {teacher_slot: setting.weights[teacher_slot]
                                 + change_of_teacher(setting, teacher_slot, protected,
                                                     generator)}
    with torch.no_grad():
        target = setting.model.run(edit_input, teacher)
    return inverse_problem.InverseProblem(
        model=setting.architecture.model, decision_slots=decision_slots,
        specification=inverse_problem.Specification(
            requirements=(inverse_problem.ExactOutputEquality(inputs=(edit_input,),
                                                              targets=(target,)),),
            preservations=(inverse_problem.PreservationOnSamples(inputs=protected),)),
        sizes=setting.architecture.sizes, weights=setting.weights)


def solved_case(label: str, setting: RandomSetting, decision_slots: frozenset[str],
                teacher_slot: str, expected_class: ProblemClass,
                protected_count: int = PROTECTED_COUNT) -> dict[str, bool]:
    '''`protected_count` is kept small enough for a model reading the slot once per
    token, so that the protected keys leave the key space a direction to change in.'''
    start = time.perf_counter()
    state = compiler_passes.compile_inverse_problem(
        teacher_problem(setting, decision_slots, teacher_slot, protected_count))
    elapsed = time.perf_counter() - start
    program, verification = state.result, state.verification
    holds = (state.classification.problem_class is expected_class
             and isinstance(program, solution_program.SolutionProgram)
             and verification is not None and verification.holds)
    detail = (f'{state.classification.problem_class.name}; '
              + (program.describe() if isinstance(program, solution_program.SolutionProgram)
                 else f'refused {program.ground.name}: {program.reason[:80]}')
              + (f'; residual {verification.edit_residual:.1e}, drift '
                 f'{verification.protected_drift:.1e}' if verification else '')
              + f'; {elapsed:.1f} s')
    return report(label, holds, detail)


def change_orthogonal_to_present_keys(setting: RandomSetting, slot: str,
                                      protected: tuple[inverse_problem.ModelInputs, ...]
                                      ) -> torch.Tensor:
    '''A random change of `slot` orthogonal to the key read by every reader of the
    slot, in every iteration, at the protected inputs with the present weights.'''
    return teacher_change(setting, slot, protected, torch.Generator().manual_seed(5))


def kept_by_change_orthogonal_to_present_keys(label: str, setting: RandomSetting,
                                              slot: str) -> dict[str, bool]:
    '''The induction over the reads, measured: a random change orthogonal to every
    key computed with the present weights keeps the protected outputs, although a
    key of the slot depends on it.'''
    protected = (setting.draw_input(torch.Generator().manual_seed(9)),)
    change = change_orthogonal_to_present_keys(setting, slot, protected)
    drift = compiler_passes.largest_change(setting.model, protected, setting.weights,
                                           setting.weights | {slot: setting.weights[slot]
                                                              + change})
    reading = isolated_reading(setting, slot)
    return report(label, reading.key_reaches_slot() and drift < EXPOSED_DRIFT,
                  f'key reaches the slot {reading.key_reaches_slot()}; drift {drift:.1e} '
                  f'for a change of norm {float(change.norm()):.2f}')


def condition_of_choice(state: compiler_passes.CompilationState, slot: str) -> float:
    return dict(state.solver_choices)[slot].key_gram_condition_on_used_span


def check_feed_forward() -> dict[str, bool]:
    setting = random_setting(architecture_expressions.feed_forward_network())
    return solved_case('feed-forward {W1, W2}, teacher at W1', setting,
                       frozenset({'W1', 'W2'}), 'W1', ProblemClass.STAGED_KEY_ORTHOGONAL)


def check_feed_forward_proof() -> dict[str, bool]:
    setting = random_setting(architecture_expressions.feed_forward_network())
    problem = teacher_problem(setting, frozenset({'W2'}), 'W1', protected_count=40)
    state = compiler_passes.compile_inverse_problem(problem)
    result = state.result
    entry = state.feasibility_of('W2')
    holds = (isinstance(result, solution_program.Refusal) and result.proves_infeasibility()
             and entry.report.protected_key_rank == entry.report.key_size)
    return report('feed-forward W2 alone, keys spanning: refusal is a proof', holds,
                  f'{result.ground.name}, {result.implication.name}, protected key rank '
                  f'{entry.report.protected_key_rank} of {entry.report.key_size}')


def check_residual() -> dict[str, bool]:
    setting = random_setting(architecture_expressions.residual_network())
    return solved_case('residual network {W1, W3}, teacher at W1', setting,
                       frozenset({'W1', 'W3'}), 'W1', ProblemClass.STAGED_KEY_ORTHOGONAL)


def check_residual_bias_proof() -> dict[str, bool]:
    setting = random_setting(architecture_expressions.residual_network())
    state = compiler_passes.compile_inverse_problem(teacher_problem(setting, frozenset({'b5'}), 'W1'))
    result = state.result
    holds = (isinstance(result, solution_program.Refusal) and result.proves_infeasibility()
             and state.slot_analyses[0].pullback.key_is_unit)
    return report('residual output bias alone: refusal is a proof', holds,
                  f'{result.ground.name}, {result.implication.name}; the key of a bias is one '
                  f'at every row')


def check_softmax_attention() -> dict[str, bool]:
    setting = random_setting(architecture_expressions.softmax_attention())
    return (solved_case('softmax attention W^{V}, teacher at W^{V}', setting,
                        frozenset({'W^{V}'}), 'W^{V}', ProblemClass.LINEAR_LEAST_NORM,
                        protected_count=1)
            | solved_case('softmax attention W^{Q}, teacher at W^{Q}', setting,
                          frozenset({'W^{Q}'}), 'W^{Q}', ProblemClass.STAGED_KEY_ORTHOGONAL,
                          protected_count=1))


def check_linear_attention() -> dict[str, bool]:
    setting = random_setting(architecture_expressions.linear_attention())
    return (solved_case('linear attention WK, through the loop', setting,
                        frozenset({'WK'}), 'WK', ProblemClass.LINEAR_LEAST_NORM,
                        protected_count=1)
            | solved_case('linear attention WO, closed form after the loop', setting,
                          frozenset({'WO'}), 'WO', ProblemClass.LINEAR_LEAST_NORM,
                          protected_count=1))


def check_convolution() -> dict[str, bool]:
    setting = random_setting(architecture_expressions.windowed_convolution())
    return solved_case('convolution {W1, W2}, key read through a window', setting,
                       frozenset({'W1', 'W2'}), 'W1', ProblemClass.STAGED_KEY_ORTHOGONAL)


def check_recurrent_network() -> dict[str, bool]:
    setting = random_setting(architecture_expressions.recurrent_network())
    reading = isolated_reading(setting, 'Win')
    return (solved_case('recurrent network Win, read in every iteration', setting,
                        frozenset({'Win'}), 'Win', ProblemClass.STAGED_KEY_ORTHOGONAL,
                        protected_count=1)
            | report('recurrent network Win is read inside one loop',
                     reading.is_in_loop() and reading.is_isolated(),
                     f'{len(reading.readers)} reader in {reading.readers[0].enclosing_loops} loop')
            | solved_case('recurrent network Wrec, key reached through the state', setting,
                          frozenset({'Wrec'}), 'Wrec', ProblemClass.STAGED_KEY_ORTHOGONAL,
                          protected_count=1)
            | kept_by_change_orthogonal_to_present_keys(
                'recurrent network Wrec: orthogonal change keeps outputs', setting, 'Wrec'))


def check_tied_weights() -> dict[str, bool]:
    tied = random_setting(architecture_expressions.tied_network())
    composed = random_setting(architecture_expressions.self_composed_network())
    return (solved_case('tied network T, two readers at one key', tied,
                        frozenset({'WT'}), 'WT', ProblemClass.STAGED_KEY_ORTHOGONAL)
            | solved_case('self-composed T, second read at a key T reaches', composed,
                          frozenset({'WT'}), 'WT', ProblemClass.STAGED_KEY_ORTHOGONAL,
                          protected_count=1)
            | kept_by_change_orthogonal_to_present_keys(
                'self-composed T: orthogonal change keeps outputs', composed, 'WT'))


def least_squares_miss(setting: RandomSetting, problem: inverse_problem.InverseProblem,
                       slot: str) -> float:
    '''The relative residual of the least-squares change of `slot` for the edit
    targets and the protected outputs stacked, from the dense Jacobian of the
    evaluated expression. For outputs affine in the slot it is zero exactly when
    some change meets every row.'''
    requirement = problem.specification.requirements[0]
    protected = problem.specification.preservations[0].inputs
    points = (*requirement.inputs, *protected)

    def outputs(varied: torch.Tensor) -> torch.Tensor:
        return setting.model.outputs_at(points, setting.weights | {slot: varied})
    jacobian = torch.autograd.functional.jacobian(outputs, setting.weights[slot])
    jacobian = jacobian.reshape(jacobian.shape[0], -1)
    with torch.no_grad():
        current = outputs(setting.weights[slot])
    wanted = torch.cat([*(target.reshape(-1) for target in requirement.targets),
                        current[sum(target.numel() for target in requirement.targets):]])
    required = wanted - current
    solution = torch.linalg.lstsq(jacobian, required.unsqueeze(1)).solution
    return float((jacobian @ solution - required.unsqueeze(1)).norm() / required.norm())


def check_transformer_block() -> dict[str, bool]:
    '''The output is affine in the final gain, so the rows on the outputs decide the
    problem and their refusal is a proof, which a least-squares solve confirms.'''
    setting = random_setting(architecture_expressions.small_transformer_block())
    gain = '\\gamma^{lnf}'
    problem = teacher_problem(setting, frozenset({gain}), 'Wcfc')
    state = compiler_passes.compile_inverse_problem(problem)
    result = state.result
    miss = least_squares_miss(setting, problem, gain)
    gain_holds = (isinstance(result, solution_program.Refusal)
                  and result.ground is solution_program.RefusalGround.OUTPUT_ROWS_INFEASIBLE
                  and result.proves_infeasibility() and miss > 1e-6)
    return (solved_case('transformer block c_proj^{mlp}, biased, through ln_f', setting,
                        frozenset({'Wcproj^{mlp}'}), 'Wcproj^{mlp}',
                        ProblemClass.STAGED_KEY_ORTHOGONAL, protected_count=1)
            | report('transformer final gain, affine in the output: a proof', gain_holds,
                     f'{state.classification.problem_class.name}, {result.ground.name}, '
                     f'implication {result.implication}; least-squares relative miss '
                     f'{miss:.2e}'))


def check_unseen_composition() -> dict[str, bool]:
    composition = architecture_expressions.gated_convolution_into_linear_attention()
    setting = random_setting(replace(composition, sizes=composition.sizes | {'x': 3}))
    return (solved_case('unseen: gated conv into linear attention, Wconv', setting,
                        frozenset({'Wconv'}), 'Wconv', ProblemClass.STAGED_KEY_ORTHOGONAL,
                        protected_count=1)
            | solved_case('unseen: gated conv into linear attention, {Wgate, WV}', setting,
                          frozenset({'Wgate', 'WV'}), 'Wgate',
                          ProblemClass.STAGED_KEY_ORTHOGONAL, protected_count=1))


def check_biased_linear() -> dict[str, bool]:
    '''The weight and the bias of a biased read-out. The step of phase 1 read a slot
    through `find_slot_site`, which takes an unbiased `Linear` alone.'''
    setting = random_setting(architecture_expressions.residual_network())
    return (solved_case('residual W5, weight of a biased read-out, closed form', setting,
                        frozenset({'W5'}), 'W5', ProblemClass.LINEAR_LEAST_NORM)
            | solved_case('residual {W5, b5}, weight and bias by output rows', setting,
                          frozenset({'W5', 'b5'}), 'W5', ProblemClass.LINEAR_LEAST_NORM))


def check_einops_slot() -> dict[str, bool]:
    setting = random_setting(architecture_expressions.contracted_parameter_network())
    reading = isolated_reading(setting, 'P')
    operators = {type(reader.leaf.wraps.operator).__name__ for reader in reading.readers}
    return (report('parameter P is read by an Einops alone', operators == {'Einops'},
                   f'readers {sorted(operators)}')
            | solved_case('contracted parameter P, an Einops slot', setting,
                          frozenset({'P'}), 'P', ProblemClass.STAGED_KEY_ORTHOGONAL))


def check_spanning_keys_refusals() -> dict[str, bool]:
    '''Three protected sequences give the Elman network more key rows than the
    hidden width, so the protected keys of `Wrec` and of `Wout` span their key
    spaces and only the zero change of either is key-orthogonal. The read-out
    `Wout` writes the output, where key orthogonality is equivalent to keeping the
    protected outputs, so its refusal is a proof. The keys of `Wrec` depend on it,
    where key orthogonality is sufficient only, so its refusal makes no claim.'''
    setting = random_setting(architecture_expressions.recurrent_network())
    results = {}
    for slot, proves in (('Wout', True), ('Wrec', False)):
        state = compiler_passes.compile_inverse_problem(teacher_problem(
            setting, frozenset({slot}), slot, protected_count=PROTECTED_COUNT,
            change_of_teacher=random_change))
        result = state.result
        entry = state.feasibility_of(slot)
        holds = (isinstance(result, solution_program.Refusal)
                 and result.ground is solution_program.RefusalGround.EDIT_KEYS_IN_PROTECTED_SPAN
                 and result.proves_infeasibility() is proves
                 and entry.report.protected_key_rank == entry.report.key_size)
        results |= report(f'recurrent {slot}, protected keys spanning: '
                          f'{"a proof" if proves else "no proof"}', holds,
                          f'{result.ground.name}, implication {result.implication}; protected '
                          f'key rank {entry.report.protected_key_rank} of '
                          f'{entry.report.key_size}')
    return results


def check_key_gram_condition() -> dict[str, bool]:
    '''The condition over the used span against the condition over every singular
    value. Edit keys holding zero rows, and rows in the protected span that leave
    rounding error after projection, as on GPT-2, keep a small condition. Two used
    directions whose singular values differ by a factor of 10^5.5 are flagged.'''
    generator = torch.Generator().manual_seed(11)
    key_size = 10
    protected = torch.randn(4, key_size, dtype=torch.float64, generator=generator)
    basis = factored_slot_step.orthonormal_protected_basis(protected, key_size)
    edit_keys = torch.cat([
        torch.randn(3, 4, dtype=torch.float64, generator=generator) @ protected,
        torch.zeros(2, key_size, dtype=torch.float64),
        torch.randn(3, key_size, dtype=torch.float64, generator=generator)])
    projected = factored_slot_step.projected_off_basis(edit_keys, basis)
    every_value = torch.linalg.svdvals(projected)
    over_every_value = float(every_value.max() / every_value.min()) ** 2
    well_posed = solver_selection.key_gram_condition_on_used_span(projected, edit_keys)
    directions = torch.linalg.qr(torch.randn(key_size, 2, dtype=torch.float64,
                                             generator=generator)).Q.T
    ill_keys = torch.diag(torch.tensor([1.0, 10 ** -5.5], dtype=torch.float64)) @ directions
    ill_posed = solver_selection.key_gram_condition_on_used_span(ill_keys, ill_keys)
    unit_holds = (over_every_value > solver_selection.ILL_CONDITIONED_KEY_GRAM
                  and well_posed < SMALL_CONDITION
                  and ill_posed > solver_selection.ILL_CONDITIONED_KEY_GRAM)
    setting = random_setting(architecture_expressions.recurrent_network())
    state = compiler_passes.compile_inverse_problem(teacher_problem(
        setting, frozenset({'Wrec'}), 'Wrec', protected_count=1))
    elman = condition_of_choice(state, 'Wrec')
    slot_problem = compiler_passes.general_problem(state, 'Wrec', setting.weights)
    zero_rows = int((slot_problem.projected_edit_keys.abs().sum(dim=1) == 0).sum())
    return (report('key Gram condition over the used span', unit_holds,
                   f'zero and in-span rows: {well_posed:.1e} against {over_every_value:.1e} '
                   f'over every value; ratio 10^5.5: {ill_posed:.1e}, flagged')
            | report('recurrent Wrec: exact zero keys leave the condition small',
                     zero_rows > 0 and elman < SMALL_CONDITION,
                     f'{zero_rows} edit key row of zeros, the state before the first token; '
                     f'condition {elman:.1e}'))


def check_probability_refused() -> dict[str, bool]:
    '''The output is affine in the read-out `WO`, so the program of rows takes the
    probability bound, whose cutting planes are necessary for it, and an
    infeasible working set is a proof. When the protected keys span the key space
    only the zero change keeps the protected outputs, and the bound failing at the
    zero change confirms the proof by hand.'''
    setting = random_setting(architecture_expressions.linear_attention())
    base = teacher_problem(setting, frozenset({'WO'}), 'WO')
    edit_inputs = base.specification.requirements[0].inputs
    problem = inverse_problem.InverseProblem(
        model=base.model, decision_slots=base.decision_slots,
        specification=inverse_problem.Specification(
            requirements=(inverse_problem.ProbabilityBound(
                inputs=edit_inputs, entries=(0,), lowest_probability=0.9),),
            preservations=base.specification.preservations),
        sizes=base.sizes, weights=base.weights)
    state = compiler_passes.compile_inverse_problem(problem)
    result = state.result
    with torch.no_grad():
        present = float(torch.softmax(setting.model.run(edit_inputs[0], setting.weights)
                                      .reshape(-1), dim=0)[0])
    keys = compiler_passes.protected_keys(state, 'WO', setting.weights)
    spans = solver_plan.matrix_rank(keys) == keys.shape[1]
    holds = (isinstance(result, solution_program.Refusal)
             and result.ground is solution_program.RefusalGround.OUTPUT_ROWS_INFEASIBLE
             and result.proves_infeasibility() and spans and present < 0.9)
    return report('linear attention WO probability bound: a proof', holds,
                  f'{state.solver_class.name}, {result.ground.name}, implication '
                  f'{result.implication}; protected keys span {spans}; probability '
                  f'{present:.2e} at the zero change')


def check_classification_unchanged_by_recycle() -> dict[str, bool]:
    results = {}
    for builder, slots in ((architecture_expressions.windowed_convolution, {'W1', 'W2'}),
                           (architecture_expressions.linear_attention, {'WK', 'WO'}),
                           (architecture_expressions.recurrent_network, {'Win', 'Wrec'})):
        setting = random_setting(builder())
        problem = teacher_problem(setting, frozenset(slots), sorted(slots)[0])
        recycled = inverse_problem.InverseProblem(
            model=h2m.recycle(problem.model), decision_slots=problem.decision_slots,
            specification=problem.specification, sizes=problem.sizes, weights=problem.weights)
        first = compiler_passes.classify_problem(problem)
        second = compiler_passes.classify_problem(recycled)
        results |= report(f'{setting.architecture.name} classification unchanged by recycle',
                          first == second, first.problem_class.name)
    return results


def check_solver_selection() -> dict[str, bool]:
    small = solver_selection.SolverSizing(
        watched_count=32, edit_rows=1, passed_size=16, key_size=32, input_count=4,
        reader_writes_output=False, model_pass_seconds=1e-3,
        key_gram_condition_on_used_span=10.0)
    large = replace(small, watched_count=200_000, edit_rows=64, passed_size=768,
                    key_size=3072, memory_budget_bytes=2 * 1024 ** 3)
    output = replace(small, reader_writes_output=True)
    chosen = {label: solver_selection.select_slot_solver(sizing).chosen.solver
              for label, sizing in (('small', small), ('large', large), ('output', output))}
    ill = solver_selection.select_slot_solver(replace(small,
                                                      key_gram_condition_on_used_span=1e12))
    holds = (chosen['small'] is solver_selection.SlotSolver.DUAL_DIRECT
             and chosen['large'] is solver_selection.SlotSolver.DUAL_CONJUGATE_GRADIENT
             and chosen['output'] is solver_selection.SlotSolver.CLOSED_FORM_ROWS
             and ill.is_ill_conditioned())
    return report('solver selection by cost within the memory budget', holds,
                  ', '.join(f'{label} {solver.name}' for label, solver in chosen.items())
                  + f'; condition 1e12 flagged {ill.is_ill_conditioned()}')


def check_conjugate_gradient_step() -> dict[str, bool]:
    setting = random_setting(architecture_expressions.softmax_attention())
    problem = teacher_problem(setting, frozenset({'W^{Q}'}), 'W^{Q}', protected_count=1)
    state = compiler_passes.run_passes(problem, compiler_passes.STRUCTURAL_PASSES)
    slot_problem = compiler_passes.general_problem(state, 'W^{Q}', setting.weights)
    outcomes = {solver: factored_slot_step.general_gauss_newton_edit(
                    setting.model, slot_problem, setting.weights,
                    factored_slot_step.DualStepSettings(), solver)
                for solver in (solver_selection.SlotSolver.DUAL_DIRECT,
                               solver_selection.SlotSolver.DUAL_CONJUGATE_GRADIENT)}
    direct, gradient = outcomes.values()
    difference = float((direct.weight_change - gradient.weight_change).norm()
                       / direct.weight_change.norm())
    holds = difference < 1e-6 and gradient.residual_norms[-1] < 1e-8
    return report('attention W^{Q}: conjugate gradient step equals the direct step', holds,
                  f'relative difference {difference:.1e}, residual '
                  f'{gradient.residual_norms[-1]:.1e} after {gradient.iterations} iterations')


CHECKS = (check_feed_forward, check_feed_forward_proof, check_residual,
          check_residual_bias_proof, check_biased_linear, check_einops_slot,
          check_softmax_attention, check_linear_attention, check_convolution,
          check_recurrent_network, check_tied_weights, check_spanning_keys_refusals,
          check_transformer_block, check_unseen_composition, check_probability_refused,
          check_classification_unchanged_by_recycle, check_solver_selection,
          check_key_gram_condition, check_conjugate_gradient_step)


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
