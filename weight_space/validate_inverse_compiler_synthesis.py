# Claude Opus 5.5, effort 10.
'''Checking the specification algebra and the multi-slot synthesis of the inverse
compiler on small models, in float64.

Each case prints one line. Four models are used.

- The feed-forward network `x ↦ ReLU(x W1) W2` of `solver_tasks`, with `|m| = 16`
  and `|f| = 32`.
- A vocabulary network `x ↦ ReLU(x W1) W2` with 200 outputs, which stands for the
  unembedding of experiment 10. Its protected inputs leave four of the 32 hidden
  directions free, so an edit at `W2` acts through a small part of the key space,
  as the edit at `lm_head` did.
- A two-branch network `x ↦ x WS + ReLU(x W1) W2`, jointly affine in `WS` and `W2`.
- A chain `x ↦ x W1 W2` of two `Linear`s, multilinear in its weights.

The folder of this file is taken off the import path, because its `algebra`
folder would otherwise hide the package's top-level `algebra`.
'''
import pathlib
import sys

FEATURE_FOLDER = pathlib.Path(__file__).resolve().parent
sys.path = [str(FEATURE_FOLDER.parent),
            *(entry for entry in sys.path
              if pathlib.Path(entry or '.').resolve() != FEATURE_FOLDER)]

from collections.abc import Callable  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from enum import Enum  # noqa: E402

import torch  # noqa: E402

import construction_helpers as ch  # noqa: E402, F401
import data_structure.Category as cat  # noqa: E402
import data_structure.Operators as ops  # noqa: E402
import weight_space.algebra.solver_plan as solver_plan  # noqa: E402
import weight_space.algebra.solver_tasks as solver_tasks  # noqa: E402
import weight_space.algebra.symmetry_derivation as symmetry_derivation  # noqa: E402
import weight_space.inverse_compiler.algebra.expression_evaluation as expression_evaluation  # noqa: E402
import weight_space.inverse_compiler.algebra.multi_slot_synthesis as multi_slot_synthesis  # noqa: E402
import weight_space.inverse_compiler.algebra.specification_programs as specification_programs  # noqa: E402
import weight_space.inverse_compiler.data_structure.inverse_problem as inverse_problem  # noqa: E402
import weight_space.inverse_compiler.data_structure.output_constraint_rows as output_constraint_rows  # noqa: E402
import weight_space.inverse_compiler.data_structure.solution_program as solution_program  # noqa: E402
import weight_space.inverse_compiler.processing.compiler_passes as compiler_passes  # noqa: E402
import weight_space.inverse_compiler.processing.program_composition as program_composition  # noqa: E402
import weight_space.inverse_compiler.registries.requirement_forms as requirement_forms  # noqa: E402

FEED_FORWARD_SIZES = {'q': 1, 'm': 16, 'f': 32}
VOCABULARY_SIZES = {'q': 1, 'm': 16, 'f': 32, 'v': 200}
CHAIN_SIZES = {'q': 1, 'm': 16, 'r': 8}
VOCABULARY_PROTECTED_COUNT = 28
VOCABULARY_EDIT_COUNT = 3
TARGET_RANK = 4
RAISED_LOGIT_MARGIN = 2.0
BRANCH_PROTECTED_COUNT = 40
BRANCH_OVERSPANNED_COUNT = 50
CHAIN_PROTECTED_COUNT = 12
CHAIN_LOOSE_PROTECTED_COUNT = 6
CHAIN_EDIT_COUNT = 3
HELD_OUT_COUNT = 64
EXACT = 1e-9
FUNCTION_AGREEMENT = 1e-10
DIVERGENCE_BOUND = 1e-2
Kind = inverse_problem.RequirementKind
Form = requirement_forms.OutputConstraintForm
SolverClass = requirement_forms.SolverClass
SolverKind = solution_program.SolverKind
Ground = solution_program.RefusalGround
Implication = solution_program.Implication


def report(label: str, holds: bool, detail: str) -> dict[str, bool]:
    print(f'  {"ok" if holds else "FAIL":4}  {label:62} {detail}', flush=True)
    return {label: holds}


def vocabulary_network() -> cat.Morphism:
    return cat.RawAxis.named('q') >> (
        ops.Linear.template('m', 'f', name='1') @ ops.ReLU.template(name='ReLU')
        @ ops.Linear.template('f', 'v', name='2'))


def two_branch_network() -> cat.Morphism:
    rows, width = cat.RawAxis.named('q'), cat.RawAxis.named('m')
    state = cat.Array(cat.Reals(), (rows, width))
    return (cat.Rearrangement((0, 0), (state,))
            @ ((rows >> ops.Linear.template('m', 'm', name='S'))
               * (rows >> (ops.Linear.template('m', 'f', name='1')
                           @ ops.ReLU.template(name='ReLU')
                           @ ops.Linear.template('f', 'm', name='2'))))
            @ ops.AdditionOp.template())


def linear_chain() -> cat.Morphism:
    return cat.RawAxis.named('q') >> (ops.Linear.template('m', 'r', name='1')
                                      @ ops.Linear.template('r', 'm', name='2'))


@dataclass(frozen=True, eq=False)
class ModelSetting:
    model: cat.Morphism
    sizes: dict[str, int]
    compiled: solver_plan.ParametrisedModel
    weights: inverse_problem.SlotWeights

    def output(self, rows: torch.Tensor, weights: inverse_problem.SlotWeights) -> torch.Tensor:
        with torch.no_grad():
            return self.compiled.output_at((rows,), self.compiled_weights(weights))

    def compiled_weights(self, weights: inverse_problem.SlotWeights
                         ) -> inverse_problem.SlotWeights:
        '''`weights` in the order the model compiled by `torch_compile` takes them.'''
        return {name: weights[name] for name in self.compiled.slot_names()}

    def rows(self, count: int, generator: torch.Generator) -> torch.Tensor:
        return torch.randn(count, self.sizes['m'], dtype=torch.float64, generator=generator)

    def problem(self, decision_slots: set[str],
                requirements: tuple[inverse_problem.Requirement, ...],
                preservations: tuple[inverse_problem.Preservation, ...],
                weights: inverse_problem.SlotWeights | None = None,
                objective: inverse_problem.Objective = inverse_problem.Objective.LEAST_CHANGE_NORM
                ) -> inverse_problem.InverseProblem:
        return inverse_problem.InverseProblem(
            model=self.model, decision_slots=frozenset(decision_slots),
            specification=inverse_problem.Specification(
                requirements=requirements, preservations=preservations, objective=objective),
            sizes=self.sizes, weights=self.weights if weights is None else weights)


def model_setting(model: cat.Morphism, sizes: dict[str, int], seed: int) -> ModelSetting:
    compiled = solver_plan.compile_parametrised_model(model, sizes)
    generator = torch.Generator().manual_seed(seed)
    weights = {}
    for name, wire in compiled.flat.slot_wires:
        shape = solver_tasks.shape_of(wire.obj, sizes)
        weights[name] = torch.randn(*shape, dtype=torch.float64,
                                    generator=generator) / shape[0] ** 0.5
    return ModelSetting(model=model, sizes=sizes, compiled=compiled, weights=weights)


def change_norm(before: inverse_problem.SlotWeights,
                after: inverse_problem.SlotWeights) -> float:
    return float(sum(float((after[name] - before[name]).pow(2).sum())
                     for name in before)) ** 0.5


def program_and_state(problem: inverse_problem.InverseProblem
                      ) -> compiler_passes.CompilationState:
    return compiler_passes.compile_inverse_problem(problem)


def solver_kinds(state: compiler_passes.CompilationState) -> list[SolverKind]:
    result = state.result
    return ([step.solver for step in result.steps]
            if isinstance(result, solution_program.SolutionProgram) else [])


def summary(state: compiler_passes.CompilationState) -> str:
    result = state.result
    if isinstance(result, solution_program.Refusal):
        return (f'refused {result.ground.name}, implication '
                f'{None if result.implication is None else result.implication.name}, '
                f'proof {result.proves_infeasibility()}')
    report_values = state.verification
    return (f'{result.describe()}; residual {report_values.edit_residual:.1e}, drift '
            f'{report_values.protected_drift:.1e}, ‖Δθ‖ {report_values.change_norm:.3f}')


# ==========================================================================
# Section 6: the specification kinds.
# ==========================================================================
EXPECTED_FORMS = {
    Kind.EXACT_OUTPUT_EQUALITY: (Form.AFFINE_EQUALITY, SolverClass.LEAST_NORM_LINEAR_SYSTEM),
    Kind.PARTIAL_OUTPUT_CONSTRAINT: (Form.AFFINE_EQUALITY,
                                     SolverClass.LEAST_NORM_LINEAR_SYSTEM),
    Kind.RANKING_MARGIN: (Form.AFFINE_INEQUALITY,
                          SolverClass.STRICTLY_CONVEX_QUADRATIC_PROGRAM),
    Kind.PROBABILITY: (Form.CONVEX_INEQUALITY, SolverClass.CONVEX_PROGRAM_BY_CUTTING_PLANES),
    Kind.DISTRIBUTIONAL_SIMILARITY: (Form.CONVEX_INEQUALITY,
                                     SolverClass.CONVEX_PROGRAM_BY_CUTTING_PLANES),
    Kind.INVARIANCE_OR_EQUIVARIANCE: (Form.AFFINE_EQUALITY,
                                      SolverClass.LEAST_NORM_LINEAR_SYSTEM),
    Kind.PRESERVATION_ON_SAMPLES: (Form.AFFINE_EQUALITY, SolverClass.LEAST_NORM_LINEAR_SYSTEM),
    Kind.PRESERVATION_ON_DOMAIN: (Form.DOMAIN_AFFINE_EQUALITY,
                                  SolverClass.KEY_ORTHOGONAL_PROJECTION)}


def one_of_each_kind() -> tuple[object, ...]:
    rows = torch.zeros(1, 4, dtype=torch.float64)
    target = torch.zeros(1, 4, dtype=torch.float64)
    return (
        inverse_problem.ExactOutputEquality(inputs=((rows,),), targets=(target,)),
        inverse_problem.PartialOutputConstraint(inputs=((rows,),),
                                                selected_entries=(torch.tensor([0]),),
                                                targets=(target[0, :1],)),
        inverse_problem.RankingMargin(inputs=((rows,),), preferred_entries=(0,),
                                      competing_entries=(torch.arange(4),), margin=1.0),
        inverse_problem.ProbabilityBound(inputs=((rows,),), entries=(0,),
                                         lowest_probability=0.5),
        inverse_problem.DistributionalSimilarity(inputs=((rows,),),
                                                 reference_distributions=(target[0] + 0.25,),
                                                 largest_divergence=0.1),
        inverse_problem.Equivariance(inputs=((rows,),), input_action=lambda inputs: inputs,
                                     output_action=lambda output: output),
        inverse_problem.PreservationOnSamples(inputs=((rows,),)),
        inverse_problem.PreservationOnDomain(domain_basis=torch.eye(4, dtype=torch.float64),
                                             rows_per_input=1, witness_count=2))


def check_forms_and_solver_classes() -> dict[str, bool]:
    results = {}
    for entry in one_of_each_kind():
        form = requirement_forms.form_of(entry).form
        affine_class = requirement_forms.solver_class_of((form,), True)
        nonlinear_class = requirement_forms.solver_class_of((form,), False)
        expected_form, expected_class = EXPECTED_FORMS[entry.kind]
        results |= report(
            f'{entry.kind.value}: form and solver class',
            form is expected_form and affine_class is expected_class
            and nonlinear_class is SolverClass.LOCAL_SEQUENTIAL_QUADRATIC_PROGRAMS,
            f'{form.name}; affine {affine_class.name}; nonlinear {nonlinear_class.name}')
    conjunction = requirement_forms.solver_class_of(
        (Form.AFFINE_EQUALITY, Form.AFFINE_INEQUALITY, Form.CONVEX_INEQUALITY), True)
    return results | report('conjunction takes the most general class',
                            conjunction is SolverClass.CONVEX_PROGRAM_BY_CUTTING_PLANES,
                            conjunction.name)


def check_conjunction_implications() -> dict[str, bool]:
    meet = output_constraint_rows.conjunction_implication
    cases = {(Implication.EQUIVALENT, Implication.EQUIVALENT): Implication.EQUIVALENT,
             (Implication.EQUIVALENT, Implication.SUFFICIENT): Implication.SUFFICIENT,
             (Implication.EQUIVALENT, Implication.NECESSARY): Implication.NECESSARY,
             (Implication.SUFFICIENT, Implication.NECESSARY): None,
             (Implication.NECESSARY, Implication.FIRST_ORDER): Implication.FIRST_ORDER}
    holds = all(meet(pair) is expected for pair, expected in cases.items())
    return report('implication of a conjunction', holds,
                  '; '.join(f'{first.name} and {second.name} give '
                            f'{None if meet((first, second)) is None else meet((first, second)).name}'
                            for first, second in cases))


@dataclass(frozen=True, eq=False)
class VocabularySetting:
    setting: ModelSetting
    edit_rows: tuple[torch.Tensor, ...]
    target_entries: tuple[int, ...]
    protected: inverse_problem.PreservationOnSamples
    held_out: torch.Tensor


def vocabulary_setting() -> VocabularySetting:
    setting = model_setting(vocabulary_network(), VOCABULARY_SIZES, 3)
    generator = torch.Generator().manual_seed(4)
    edit_rows = tuple(setting.rows(1, generator) for _ in range(VOCABULARY_EDIT_COUNT))
    targets = tuple(int(setting.output(rows, setting.weights)[0].argsort(descending=True)[
        TARGET_RANK]) for rows in edit_rows)
    return VocabularySetting(
        setting=setting, edit_rows=edit_rows, target_entries=targets,
        protected=inverse_problem.PreservationOnSamples(
            inputs=((setting.rows(VOCABULARY_PROTECTED_COUNT, generator),),)),
        held_out=setting.rows(HELD_OUT_COUNT, generator))


def raised_targets(vocabulary: VocabularySetting) -> tuple[torch.Tensor, ...]:
    '''The present outputs with the target entry raised to the largest entry plus
    `RAISED_LOGIT_MARGIN`, the whole-vocabulary target of experiments 9 and 10.'''
    targets = []
    for rows, entry in zip(vocabulary.edit_rows, vocabulary.target_entries):
        output = vocabulary.setting.output(rows, vocabulary.setting.weights).clone()
        output[0, entry] = output.max() + RAISED_LOGIT_MARGIN
        targets.append(output)
    return tuple(targets)


def whole_target_probability(vocabulary: VocabularySetting) -> float:
    '''The smallest probability the whole-vocabulary target gives its entry, so
    that the probability bound asks for no more than the whole target reaches.'''
    return min(float(torch.softmax(target[0], dim=0)[entry])
               for target, entry in zip(raised_targets(vocabulary),
                                        vocabulary.target_entries))


def vocabulary_requirement(vocabulary: VocabularySetting,
                           kind: Kind) -> inverse_problem.Requirement:
    inputs = tuple((rows,) for rows in vocabulary.edit_rows)
    match kind:
        case Kind.EXACT_OUTPUT_EQUALITY:
            return inverse_problem.ExactOutputEquality(inputs=inputs,
                                                       targets=raised_targets(vocabulary))
        case Kind.RANKING_MARGIN:
            return inverse_problem.RankingMargin(
                inputs=inputs, preferred_entries=vocabulary.target_entries,
                competing_entries=tuple(torch.arange(VOCABULARY_SIZES['v'])
                                        for _ in inputs),
                margin=RAISED_LOGIT_MARGIN)
        case Kind.PROBABILITY:
            return inverse_problem.ProbabilityBound(
                inputs=inputs, entries=vocabulary.target_entries,
                lowest_probability=whole_target_probability(vocabulary))
    raise ValueError(f'no vocabulary requirement of kind {kind}')


def held_out_divergence(vocabulary: VocabularySetting,
                        edited: inverse_problem.SlotWeights) -> float:
    before = torch.log_softmax(vocabulary.setting.output(vocabulary.held_out,
                                                         vocabulary.setting.weights), dim=1)
    after = torch.log_softmax(vocabulary.setting.output(vocabulary.held_out, edited), dim=1)
    return float((before.exp() * (before - after)).sum(dim=1).mean())


def check_margin_removes_whole_vocabulary_cost() -> dict[str, bool]:
    '''The small counterpart of the failure of experiment 10: the whole-vocabulary
    target asks every other output to stay where it is, which the margin does not.'''
    vocabulary = vocabulary_setting()
    results, norms = {}, {}
    for kind in (Kind.EXACT_OUTPUT_EQUALITY, Kind.RANKING_MARGIN, Kind.PROBABILITY):
        state = program_and_state(vocabulary.setting.problem(
            {'W2'}, (vocabulary_requirement(vocabulary, kind),), (vocabulary.protected,)))
        edited = state.result.execute(vocabulary.setting.weights)
        norms[kind] = state.verification.change_norm
        is_top = all(int(vocabulary.setting.output(rows, edited)[0].argmax()) == entry
                     for rows, entry in zip(vocabulary.edit_rows, vocabulary.target_entries))
        evidence = ''
        if kind is not Kind.EXACT_OUTPUT_EQUALITY:
            solved = compiler_passes.solved_rows(
                state, vocabulary.setting.weights,
                compiler_passes.protection_strategy_of(state))
            evidence = (f', active rows {solved.solve.active_counts}, working '
                        f'{solved.solve.working_rows} of {solved.solve.total_rows}')
        results |= report(
            f'vocabulary W2 under {kind.value}',
            state.verification.holds and is_top,
            f'{state.solver_class.name}; ‖ΔW2‖ {norms[kind]:.3f}, drift '
            f'{state.verification.protected_drift:.1e}, held-out KL '
            f'{held_out_divergence(vocabulary, edited):.1e}{evidence}')
    return results | report(
        'margin and probability edits are smaller than the whole target',
        norms[Kind.RANKING_MARGIN] < norms[Kind.EXACT_OUTPUT_EQUALITY]
        and norms[Kind.PROBABILITY] < norms[Kind.EXACT_OUTPUT_EQUALITY],
        f'whole target {norms[Kind.EXACT_OUTPUT_EQUALITY]:.3f}, margin '
        f'{norms[Kind.RANKING_MARGIN]:.3f}, probability {norms[Kind.PROBABILITY]:.3f}')


def check_partial_output_constraint() -> dict[str, bool]:
    setting = model_setting(solver_tasks.feed_forward_network(), FEED_FORWARD_SIZES, 5)
    generator = torch.Generator().manual_seed(6)
    rows = setting.rows(2, generator)
    current = setting.output(rows, setting.weights)
    selected = torch.tensor([1, 5, 20])
    changed = current.reshape(-1)[selected] + 1.0
    whole = current.reshape(-1).clone()
    whole[selected] = changed
    protected = inverse_problem.PreservationOnSamples(inputs=((setting.rows(8, generator),),))
    partial = program_and_state(setting.problem({'W2'}, (
        inverse_problem.PartialOutputConstraint(inputs=((rows,),), selected_entries=(selected,),
                                                targets=(changed,)),), (protected,)))
    exact = program_and_state(setting.problem({'W2'}, (
        inverse_problem.ExactOutputEquality(inputs=((rows,),),
                                            targets=(whole.reshape(current.shape),)),),
                                              (protected,)))
    return report('partial constraint solved with a smaller change than the whole output',
                  partial.verification.holds and exact.verification.holds
                  and partial.verification.change_norm < exact.verification.change_norm,
                  f'{partial.solver_class.name}; partial ‖ΔW2‖ '
                  f'{partial.verification.change_norm:.3f}, whole output '
                  f'{exact.verification.change_norm:.3f}')


def check_equivariance_requirement() -> dict[str, bool]:
    setting = model_setting(solver_tasks.feed_forward_network(), FEED_FORWARD_SIZES, 7)
    generator = torch.Generator().manual_seed(8)
    order = torch.randperm(FEED_FORWARD_SIZES['m'], generator=generator)
    requirement = inverse_problem.Equivariance(
        inputs=((setting.rows(1, generator),),),
        input_action=lambda inputs: (inputs[0][:, order],),
        output_action=lambda output: output[..., order])
    state = program_and_state(setting.problem(
        {'W2'}, (requirement,),
        (inverse_problem.PreservationOnSamples(inputs=((setting.rows(4, generator),),)),)))
    return report('equivariance under an input permutation solved', state.verification.holds,
                  f'{state.solver_class.name}; {summary(state)}')


def check_divergence_preservation() -> dict[str, bool]:
    '''Exact preservation at 40 inputs whose hidden codes span every hidden
    direction leaves `W2` no change, and a bound on the divergence there leaves it
    some.'''
    setting = model_setting(solver_tasks.feed_forward_network(), FEED_FORWARD_SIZES, 9)
    generator = torch.Generator().manual_seed(10)
    rows = setting.rows(1, generator)
    protected_rows = setting.rows(BRANCH_PROTECTED_COUNT, generator)
    entry = int(setting.output(rows, setting.weights)[0].argsort()[0])
    margin = inverse_problem.RankingMargin(inputs=((rows,),), preferred_entries=(entry,),
                                           competing_entries=(torch.arange(16),), margin=0.5)
    exact = program_and_state(setting.problem(
        {'W2'}, (margin,), (inverse_problem.PreservationOnSamples(inputs=((protected_rows,),)),)))
    reference = torch.softmax(setting.output(protected_rows, setting.weights), dim=1)
    soft = program_and_state(setting.problem({'W2'}, (margin,), (
        inverse_problem.DistributionalSimilarity(
            inputs=tuple((row.unsqueeze(0),) for row in protected_rows),
            reference_distributions=tuple(reference),
            largest_divergence=DIVERGENCE_BOUND),)))
    return report('divergence bound in place of exact preservation',
                  isinstance(exact.result, solution_program.Refusal)
                  and exact.result.proves_infeasibility() and soft.verification.holds,
                  f'exact: {summary(exact)}; divergence ≤ {DIVERGENCE_BOUND}: '
                  f'{soft.solver_class.name}, {summary(soft)}')


# ==========================================================================
# Section 5, problem 1: a joint edit where no single slot has one.
# ==========================================================================
def branch_problem(protected_count: int, slots: set[str]
                   ) -> tuple[ModelSetting, inverse_problem.InverseProblem]:
    setting = model_setting(two_branch_network(), FEED_FORWARD_SIZES, 11)
    generator = torch.Generator().manual_seed(12)
    rows = setting.rows(2, generator)
    current = setting.output(rows, setting.weights)
    requirement = inverse_problem.ExactOutputEquality(
        inputs=((rows,),),
        targets=(current + torch.randn(current.shape, dtype=torch.float64,
                                       generator=generator),))
    return setting, setting.problem(slots, (requirement,), (
        inverse_problem.PreservationOnSamples(
            inputs=((setting.rows(protected_count, generator),),)),))


def stacked_closed_form(setting: ModelSetting,
                        problem: inverse_problem.InverseProblem) -> dict[str, torch.Tensor]:
    '''The joint edit written by hand: the two keys stacked into one, `[x, h]`, and
    the closed form of experiment 1 applied to the stacked weight `[WS; W2]`.'''
    requirement = problem.specification.requirements[0]
    (rows,), target = requirement.inputs[0], requirement.targets[0]
    (protected,) = problem.specification.preservations[0].inputs[0]
    weights = setting.weights

    def stacked_keys(inputs: torch.Tensor) -> torch.Tensor:
        return torch.cat([inputs, torch.relu(inputs @ weights['W1'])], dim=1)
    edit_keys, protected_keys = stacked_keys(rows), stacked_keys(protected)
    basis = torch.linalg.svd(protected_keys, full_matrices=False).Vh.T
    projected = edit_keys - edit_keys @ basis @ basis.T
    change = projected.T @ torch.linalg.solve(projected @ edit_keys.T,
                                              target - setting.output(rows, weights))
    width = FEED_FORWARD_SIZES['m']
    return {'WS': change[:width], 'W2': change[width:]}


def check_joint_slots_where_single_slots_fail() -> dict[str, bool]:
    results = {}
    singles = {}
    for slot in ('WS', 'W2'):
        _, problem = branch_problem(BRANCH_PROTECTED_COUNT, {slot})
        singles[slot] = program_and_state(problem)
        results |= report(f'branch {slot} alone refused, a proof',
                          isinstance(singles[slot].result, solution_program.Refusal)
                          and singles[slot].result.proves_infeasibility(),
                          summary(singles[slot]))
    setting, problem = branch_problem(BRANCH_PROTECTED_COUNT, {'WS', 'W2'})
    joint = program_and_state(problem)
    by_hand = stacked_closed_form(setting, problem)
    edited = joint.result.execute(setting.weights)
    agreement = max(float((edited[slot] - setting.weights[slot] - by_hand[slot]).abs().max())
                    for slot in by_hand)
    results |= report(
        'branch {WS, W2} recognised jointly affine and solved jointly',
        joint.classification.joint_dependence.dependence.value == 'jointly affine'
        and solver_kinds(joint) == [SolverKind.LEAST_NORM_OUTPUT_ROWS]
        and joint.verification.holds and agreement < EXACT,
        f'{summary(joint)}; differs from the stacked closed form by hand by {agreement:.1e}')
    per_slot = compiler_passes.output_rows_program(
        joint, specification_programs.ProtectionStrategy.KEY_ORTHOGONAL)
    return results | report(
        'per-slot key orthogonality refused, not a proof',
        isinstance(per_slot, solution_program.Refusal)
        and per_slot.implication is Implication.SUFFICIENT
        and not per_slot.proves_infeasibility(),
        f'{per_slot.ground.name}, implication {per_slot.implication.name}, the joint '
        f'solution above exists')


# ==========================================================================
# Section 5, problem 2: sequential edits that interfere.
# ==========================================================================
def check_sequential_interference() -> dict[str, bool]:
    setting = model_setting(solver_tasks.feed_forward_network(), FEED_FORWARD_SIZES, 13)
    generator = torch.Generator().manual_seed(14)

    def edit_of(rows: torch.Tensor) -> inverse_problem.ExactOutputEquality:
        current = setting.output(rows, setting.weights)
        return inverse_problem.ExactOutputEquality(
            inputs=((rows,),), targets=(current + torch.randn(current.shape, dtype=torch.float64,
                                                              generator=generator),))
    first_rows, second_rows = setting.rows(2, generator), setting.rows(2, generator)
    protected = inverse_problem.PreservationOnSamples(inputs=((setting.rows(8, generator),),))
    first = setting.problem({'W2'}, (edit_of(first_rows),), (protected,))
    first_edited = program_and_state(first).result.execute(setting.weights)
    second = setting.problem({'W2'}, (edit_of(second_rows),), (protected,),
                             weights=first_edited)
    composition = program_composition.compose_in_sequence(first, second)
    both = program_and_state(second).result.execute(first_edited)
    measured = (setting.output(first_rows, both)
                - first.specification.requirements[0].targets[0])
    prediction_error = float((measured - composition.prediction.predicted_residual).abs().max())
    conjunction = composition.conjunction
    first_kept = float((setting.output(first_rows, conjunction.result.execute(setting.weights))
                        - first.specification.requirements[0].targets[0]).abs().max())
    protecting = setting.problem({'W2'}, second.specification.requirements, (
        protected, inverse_problem.PreservationOnSamples(inputs=((first_rows,),))),
        weights=first_edited)
    by_hand = program_and_state(protecting).result.execute(first_edited)
    return (report('second edit predicted to disturb the first, as measured',
                   not composition.prediction.preserves_first and prediction_error < EXACT,
                   f'measured residual on first {float(measured.abs().max()):.2e}, prediction '
                   f'error {prediction_error:.1e}')
            | report('conjunction compiled and keeps both edits',
                     composition.strategy is program_composition.CompositionStrategy.CONJUNCTION
                     and conjunction.verification.holds and first_kept < EXACT,
                     f'{summary(conjunction)}; second edit protecting the first by hand ‖Δθ‖ '
                     f'{change_norm(setting.weights, by_hand):.3f}'))


# ==========================================================================
# Section 5, problem 3: symmetries, a balanced gauge and redundant directions.
# ==========================================================================
def hidden_transformed(weights: inverse_problem.SlotWeights,
                       hidden_map: torch.Tensor) -> inverse_problem.SlotWeights:
    return {'W1': weights['W1'] @ hidden_map,
            'W2': torch.linalg.solve(hidden_map, weights['W2'])}


def check_balanced_gauge() -> dict[str, bool]:
    setting = model_setting(solver_tasks.feed_forward_network(), FEED_FORWARD_SIZES, 15)
    generator = torch.Generator().manual_seed(16)
    rows = setting.rows(2, generator)
    current = setting.output(rows, setting.weights)
    requirement = inverse_problem.ExactOutputEquality(
        inputs=((rows,),), targets=(current + torch.randn(current.shape, dtype=torch.float64,
                                                          generator=generator),))
    protected = inverse_problem.PreservationOnSamples(inputs=((setting.rows(8, generator),),))
    held_out = setting.rows(HELD_OUT_COUNT, generator)
    scaling = torch.diag(torch.exp(torch.randn(FEED_FORWARD_SIZES['f'], dtype=torch.float64,
                                               generator=generator)))
    permutation = torch.eye(FEED_FORWARD_SIZES['f'], dtype=torch.float64)[
        torch.randperm(FEED_FORWARD_SIZES['f'], generator=generator)]

    def edited_function(weights: inverse_problem.SlotWeights,
                        objective: inverse_problem.Objective) -> tuple[torch.Tensor, list]:
        state = program_and_state(setting.problem({'W2'}, (requirement,), (protected,),
                                                  weights=weights, objective=objective))
        return setting.output(held_out, state.result.execute(weights)), solver_kinds(state)

    differences, kinds = {}, {}
    for objective in inverse_problem.Objective:
        reference, kinds[objective] = edited_function(setting.weights, objective)
        differences[objective] = max(
            float((edited_function(hidden_transformed(setting.weights, hidden_map),
                                   objective)[0] - reference).abs().max())
            for hidden_map in (scaling, permutation))
    generators = symmetry_derivation.derive_symmetries(
        expression_evaluation.evaluated_model(setting.model, setting.sizes).graph)
    fix = multi_slot_synthesis.balanced_gauge(setting.weights, generators)
    by_hand_scale = (setting.weights['W2'].pow(2).sum(dim=1)
                     / setting.weights['W1'].pow(2).sum(dim=0)).pow(0.25)
    by_hand_difference = float((fix.canonical['W1'] - setting.weights['W1'] * by_hand_scale)
                               .abs().max())
    plain = inverse_problem.Objective.LEAST_CHANGE_NORM
    balanced = inverse_problem.Objective.LEAST_CHANGE_NORM_IN_BALANCED_GAUGE
    return (report('plain least norm depends on the point of the scaling orbit',
                   differences[plain] > 1e-3,
                   f'largest held-out difference {differences[plain]:.2e}')
            | report('balanced gauge gives one edited function per orbit',
                     differences[balanced] < FUNCTION_AGREEMENT
                     and kinds[balanced][0] is SolverKind.BALANCED_GAUGE
                     and fix.generator_count == 1 and by_hand_difference < EXACT,
                     f'largest held-out difference {differences[balanced]:.1e} over a scaling '
                     f'and a permutation; balanced point differs from the one by hand by '
                     f'{by_hand_difference:.1e}'))


def check_symmetry_directions_quotiented() -> dict[str, bool]:
    '''The derived scaling generator gives a direction `(W1 diag(a), -diag(a) W2)`
    of `{W1, W2}` that changes no output. The least-norm linearised step lies in
    the row space of the Jacobian, so it has no component along that direction.'''
    setting = model_setting(solver_tasks.feed_forward_network(), FEED_FORWARD_SIZES, 17)
    generator = torch.Generator().manual_seed(18)
    points = ((setting.rows(6, generator),),)
    weights = setting.compiled_weights(setting.weights)
    jacobian = torch.cat([torch.autograd.functional.jacobian(
        lambda varied, slot=slot: setting.compiled.outputs_at(points, weights | {slot: varied}),
        weights[slot]).reshape(-1, weights[slot].numel()) for slot in ('W1', 'W2')], dim=1)
    residual = torch.randn(jacobian.shape[0], dtype=torch.float64, generator=generator)
    step = jacobian.T @ torch.linalg.lstsq(jacobian @ jacobian.T, residual).solution
    worst_output_change, worst_component = 0.0, 0.0
    for unit in range(FEED_FORWARD_SIZES['f']):
        direction = torch.cat([(weights['W1'][:, unit:unit + 1] * (
            torch.arange(FEED_FORWARD_SIZES['f']) == unit)).reshape(-1),
            -(weights['W2'] * (torch.arange(FEED_FORWARD_SIZES['f']) == unit).unsqueeze(1)
              .double()).reshape(-1)])
        direction = direction / direction.norm()
        worst_output_change = max(worst_output_change, float((jacobian @ direction).abs().max()))
        worst_component = max(worst_component, abs(float(direction @ step)) / float(step.norm()))
    return report('scaling directions change no output and carry no step',
                  worst_output_change < EXACT and worst_component < EXACT,
                  f'largest output change along a direction {worst_output_change:.1e}, largest '
                  f'relative component of the step {worst_component:.1e}')


# ==========================================================================
# Section 5, problem 4: a change of variables to the product of a chain.
# ==========================================================================
@dataclass(frozen=True, eq=False)
class ChainProblem:
    setting: ModelSetting
    edit_rows: torch.Tensor
    targets: torch.Tensor
    protected_rows: torch.Tensor
    teacher: inverse_problem.SlotWeights

    def problem(self, slots: set[str]) -> inverse_problem.InverseProblem:
        return self.setting.problem(slots, (inverse_problem.ExactOutputEquality(
            inputs=((self.edit_rows,),), targets=(self.targets,)),), (
            inverse_problem.PreservationOnSamples(inputs=((self.protected_rows,),)),))


class ChainTargets(Enum):
    FIRST_FACTOR_TEACHER = 'a teacher (W1 + A, W2) with A orthogonal to the protected inputs'
    BOTH_FACTORS_TEACHER = ('a teacher (W1 + A, W2 + B) with B also orthogonal to the '
                            'protected hidden rows x W1')
    RANDOM = 'the present outputs plus a random change'


def chain_problem(protected_count: int, targets: ChainTargets) -> ChainProblem:
    '''A teacher keeps every protected output, so it shows that a solution exists.
    Random targets carry no such witness.'''
    setting = model_setting(linear_chain(), CHAIN_SIZES, 19)
    generator = torch.Generator().manual_seed(20)
    protected_rows = setting.rows(protected_count, generator)
    edit_rows = setting.rows(CHAIN_EDIT_COUNT, generator)
    weights = setting.weights

    def orthogonal_to(rows: torch.Tensor, shape: tuple[int, int]) -> torch.Tensor:
        basis = torch.linalg.svd(rows, full_matrices=False).Vh
        change = torch.randn(*shape, dtype=torch.float64, generator=generator)
        return change - basis.T @ (basis @ change)
    teacher = {'W1': weights['W1'] + orthogonal_to(protected_rows, tuple(weights['W1'].shape))}
    teacher['W2'] = weights['W2'] + (
        orthogonal_to(protected_rows @ weights['W1'], tuple(weights['W2'].shape))
        if targets is ChainTargets.BOTH_FACTORS_TEACHER else 0.0)
    wanted = setting.output(edit_rows, teacher)
    if targets is ChainTargets.RANDOM:
        wanted = setting.output(edit_rows, weights) + torch.randn(
            wanted.shape, dtype=torch.float64, generator=generator)
    return ChainProblem(setting=setting, edit_rows=edit_rows, targets=wanted,
                        protected_rows=protected_rows, teacher=teacher)


def check_product_slot() -> dict[str, bool]:
    chain = chain_problem(CHAIN_PROTECTED_COUNT, ChainTargets.FIRST_FACTOR_TEACHER)
    states = {tuple(sorted(slots)): program_and_state(chain.problem(slots))
              for slots in ({'W1'}, {'W2'}, {'W1', 'W2'})}
    joint = states[('W1', 'W2')]
    weights = chain.setting.weights
    product_change = joint.result.execute(weights)
    keys, protected = chain.edit_rows, chain.protected_rows
    basis = torch.linalg.svd(protected, full_matrices=False).Vh.T
    projected = keys - keys @ basis @ basis.T
    by_hand = projected.T @ torch.linalg.solve(
        projected @ keys.T, chain.targets - chain.setting.output(keys, weights))
    product_difference = float((product_change['W1'] @ product_change['W2']
                                - weights['W1'] @ weights['W2'] - by_hand).abs().max())
    sequential = states[('W2',)].result
    return (report('chain {W1, W2} recognised as a product slot and solved in it',
                   solver_kinds(joint) == [SolverKind.PRODUCT_SLOT_CLOSED_FORM]
                   and joint.classification.joint_dependence.dependence.value == 'multilinear'
                   and joint.verification.holds and product_difference < EXACT,
                   f'{summary(joint)}; ‖ΔM‖ by hand {float(by_hand.norm()):.3f}, product '
                   f'differs from it by {product_difference:.1e}')
            | report('chain single slots: W1 solved, W2 refused with a proof',
                     states[('W1',)].verification is not None
                     and states[('W1',)].verification.holds
                     and isinstance(sequential, solution_program.Refusal)
                     and sequential.proves_infeasibility(),
                     f'W1: {summary(states[("W1",)])}; W2: {summary(states[("W2",)])}; '
                     f'teacher ‖Δθ‖ {change_norm(weights, chain.teacher):.3f}'))


# ==========================================================================
# Section 5, problem 5: refusals and what each one claims.
# ==========================================================================
def check_refusals() -> dict[str, bool]:
    results = {}
    _, problem = branch_problem(BRANCH_OVERSPANNED_COUNT, {'WS', 'W2'})
    state = program_and_state(problem)
    results |= report('branch jointly over-protected refused, a proof',
                      isinstance(state.result, solution_program.Refusal)
                      and state.result.ground is Ground.OUTPUT_ROWS_INFEASIBLE
                      and state.result.implication is Implication.EQUIVALENT,
                      summary(state))
    vocabulary = vocabulary_setting()
    spanning = inverse_problem.PreservationOnSamples(
        inputs=((vocabulary.setting.rows(40, torch.Generator().manual_seed(21)),),))
    for kind, implication in ((Kind.RANKING_MARGIN, Implication.EQUIVALENT),
                              (Kind.PROBABILITY, Implication.NECESSARY)):
        state = program_and_state(vocabulary.setting.problem(
            {'W2'}, (vocabulary_requirement(vocabulary, kind),), (spanning,)))
        results |= report(f'vocabulary W2 {kind.value} with keys spanned refused, a proof',
                          isinstance(state.result, solution_program.Refusal)
                          and state.result.implication is implication
                          and state.result.proves_infeasibility(), summary(state))
    over = chain_problem(CHAIN_SIZES['m'], ChainTargets.RANDOM)
    state = program_and_state(over.problem({'W1', 'W2'}))
    results |= report('chain with protected inputs spanning refused, a proof',
                      isinstance(state.result, solution_program.Refusal)
                      and state.result.implication is Implication.NECESSARY
                      and state.result.proves_infeasibility(), summary(state))
    loose = chain_problem(CHAIN_LOOSE_PROTECTED_COUNT, ChainTargets.BOTH_FACTORS_TEACHER)
    state = program_and_state(loose.problem({'W1', 'W2'}))
    results |= report('chain whose product exceeds the hidden rank refused, no proof',
                      isinstance(state.result, solution_program.Refusal)
                      and state.result.ground is Ground.PRODUCT_RANK_EXCEEDED
                      and not state.result.proves_infeasibility(),
                      f'{summary(state)}; the teacher meets every requirement with ‖Δθ‖ '
                      f'{change_norm(loose.setting.weights, loose.teacher):.3f}')
    state = program_and_state(vocabulary.setting.problem(
        {'W1'}, (vocabulary_requirement(vocabulary, Kind.RANKING_MARGIN),),
        (vocabulary.protected,)))
    return results | report('margin on outputs nonlinear in W1 refused, no proof',
                            isinstance(state.result, solution_program.Refusal)
                            and state.result.ground is Ground.NO_SOLVER_FOR_PROBLEM_CLASS
                            and not state.result.proves_infeasibility(), summary(state))


CHECKS: tuple[Callable[[], dict[str, bool]], ...] = (
    check_forms_and_solver_classes, check_conjunction_implications,
    check_margin_removes_whole_vocabulary_cost, check_partial_output_constraint,
    check_equivariance_requirement, check_divergence_preservation,
    check_joint_slots_where_single_slots_fail, check_sequential_interference,
    check_balanced_gauge, check_symmetry_directions_quotiented, check_product_slot,
    check_refusals)


def main() -> None:
    torch.set_num_threads(1)
    results = {}
    for check in CHECKS:
        results |= check()
    if all(results.values()):
        print('all ok')
        return
    print(f'{sum(not holds for holds in results.values())} failed')
    sys.exit(1)


if __name__ == '__main__':
    main()
