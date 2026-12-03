# Claude Opus 5.5, effort 10.
'''Checking the inverse compiler on a small feed-forward network and on attention.

Each case prints one line. The feed-forward network is `x ↦ ReLU(x W1) W2` with
`|m| = 16` and `|f| = 32`. The protected inputs of the infeasible problems lie in
a twelve-dimensional subspace `D` of the sixteen input dimensions, so their hidden
ReLU codes span every hidden direction while `W1` keeps four free input
directions. The targets of those problems are the outputs of a teacher whose
`W1` differs by a change orthogonal to `D`, so a solution that keeps every
protected output is known to exist.

The folder of this file is taken off the import path, because its `algebra`
folder would otherwise hide the package's top-level `algebra`.
'''
import pathlib
import sys

FEATURE_FOLDER = pathlib.Path(__file__).resolve().parent
sys.path = [str(FEATURE_FOLDER.parent),
            *(entry for entry in sys.path
              if pathlib.Path(entry or '.').resolve() != FEATURE_FOLDER)]

from dataclasses import dataclass  # noqa: E402

import torch  # noqa: E402

import graphs.processing.Hypergraph2Morphism as h2m  # noqa: E402
import notebooks.classic.attention_is_all_you_need as attention_is_all_you_need  # noqa: E402
import weight_space.algebra.solver_execution as solver_execution  # noqa: E402
import weight_space.algebra.solver_plan as solver_plan  # noqa: E402
import weight_space.algebra.solver_tasks as solver_tasks  # noqa: E402
import weight_space.inverse_compiler.algebra.factored_slot_step as factored_slot_step  # noqa: E402
import weight_space.inverse_compiler.algebra.problem_classification as problem_classification  # noqa: E402
import weight_space.inverse_compiler.data_structure.inverse_problem as inverse_problem  # noqa: E402
import weight_space.inverse_compiler.data_structure.solution_program as solution_program  # noqa: E402
import weight_space.inverse_compiler.processing.compiler_passes as compiler_passes  # noqa: E402

SIZES = {'q': 1, 'm': 16, 'f': 32}
SUBSPACE_SIZE = 12
PROTECTED_COUNT = 40
REACHABLE_TEACHER_CHANGE_NORM = 0.05
UNIT_SWITCHING_TEACHER_CHANGE_NORM = 2.0
HELD_OUT_COUNT = 64
SCALING_DIFFERENCE = 1e-3
EQUIVARIANCE_TOLERANCE = 1e-10
STEP_AGREEMENT = 1e-6
ATTENTION_SIZES = {'x': 3, 'm': 12, 'h': 2, 'k': 4}
ProblemClass = problem_classification.ProblemClass
SolverKind = solution_program.SolverKind


@dataclass(frozen=True, eq=False)
class FeedForwardSetting:
    weights: inverse_problem.SlotWeights
    subspace: torch.Tensor
    protected_in_subspace: inverse_problem.ModelInputs
    edit_inputs: tuple[inverse_problem.ModelInputs, ...]
    teacher_targets: tuple[torch.Tensor, ...]


def report(label: str, holds: bool, detail: str) -> dict[str, bool]:
    print(f'  {"ok" if holds else "FAIL":4}  {label:58} {detail}')
    return {label: holds}


def random_rows(count: int, generator: torch.Generator) -> torch.Tensor:
    return torch.randn(count, SIZES['m'], dtype=torch.float64, generator=generator)


def feed_forward_output(weights: inverse_problem.SlotWeights,
                        rows: torch.Tensor) -> torch.Tensor:
    return torch.relu(rows @ weights['W1']) @ weights['W2']


def feed_forward_setting(
        teacher_change_norm: float = REACHABLE_TEACHER_CHANGE_NORM) -> FeedForwardSetting:
    generator = torch.Generator().manual_seed(0)
    weights = {
        'W1': torch.randn(SIZES['m'], SIZES['f'], dtype=torch.float64,
                          generator=generator) / SIZES['m'] ** 0.5,
        'W2': torch.randn(SIZES['f'], SIZES['m'], dtype=torch.float64,
                          generator=generator) / SIZES['f'] ** 0.5}
    subspace = torch.linalg.qr(torch.randn(SIZES['m'], SUBSPACE_SIZE, dtype=torch.float64,
                                           generator=generator)).Q.T
    protected = torch.randn(PROTECTED_COUNT, SUBSPACE_SIZE, dtype=torch.float64,
                            generator=generator) @ subspace
    off_subspace = (torch.eye(SIZES['m'], dtype=torch.float64) - subspace.T @ subspace)
    teacher_change = off_subspace @ torch.randn(SIZES['m'], SIZES['f'], dtype=torch.float64,
                                                generator=generator)
    teacher = weights | {'W1': weights['W1'] + teacher_change * teacher_change_norm
                         / teacher_change.norm()}
    edit_rows = random_rows(2, generator)
    return FeedForwardSetting(
        weights=weights, subspace=subspace, protected_in_subspace=(protected,),
        edit_inputs=((edit_rows,),),
        teacher_targets=(feed_forward_output(teacher, edit_rows),))


def feed_forward_problem(decision_slots: frozenset[str],
                         requirements: tuple[inverse_problem.Requirement, ...],
                         preservations: tuple[inverse_problem.Preservation, ...],
                         weights: inverse_problem.SlotWeights,
                         model: object = None) -> inverse_problem.InverseProblem:
    return inverse_problem.InverseProblem(
        model=model if model is not None else solver_tasks.feed_forward_network(),
        decision_slots=decision_slots,
        specification=inverse_problem.Specification(requirements=requirements,
                                                    preservations=preservations),
        sizes=SIZES, weights=weights)


def check_feasible_closed_form() -> dict[str, bool]:
    setting = feed_forward_setting()
    generator = torch.Generator().manual_seed(1)
    edit_rows = random_rows(2, generator)
    current = feed_forward_output(setting.weights, edit_rows)
    problem = feed_forward_problem(
        frozenset({'W2'}),
        (inverse_problem.ExactOutputEquality(
            inputs=((edit_rows,),),
            targets=(current + torch.randn(current.shape, dtype=torch.float64,
                                           generator=generator),)),),
        (inverse_problem.PreservationOnSamples(inputs=((random_rows(8, generator),),)),),
        setting.weights)
    state = compiler_passes.compile_inverse_problem(problem)
    program, verification = state.result, state.verification
    holds = (state.classification.problem_class is ProblemClass.LINEAR_LEAST_NORM
             and isinstance(program, solution_program.SolutionProgram)
             and [step.solver for step in program.steps]
             == [SolverKind.CLOSED_FORM_KEY_NULL_SPACE]
             and verification.holds)
    return report('ffn W2 closed form solved end to end', holds,
                  f'{state.classification.problem_class.name}; {program.describe()}; edit '
                  f'residual {verification.edit_residual:.1e}, protected drift '
                  f'{verification.protected_drift:.1e}')


def infeasible_requirements(setting: FeedForwardSetting) -> tuple[
        inverse_problem.Requirement, ...]:
    return (inverse_problem.ExactOutputEquality(inputs=setting.edit_inputs,
                                                targets=setting.teacher_targets),)


def check_staged_program() -> dict[str, bool]:
    setting = feed_forward_setting()
    problem = feed_forward_problem(
        frozenset({'W1', 'W2'}), infeasible_requirements(setting),
        (inverse_problem.PreservationOnSamples(inputs=(setting.protected_in_subspace,)),),
        setting.weights)
    state = compiler_passes.compile_inverse_problem(problem)
    program, verification = state.result, state.verification
    holds = (state.classification.problem_class is ProblemClass.STAGED_KEY_ORTHOGONAL
             and isinstance(program, solution_program.SolutionProgram)
             and [step.solver for step in program.steps]
             == [SolverKind.FACTORED_PROJECTED_GAUSS_NEWTON,
                 SolverKind.CLOSED_FORM_CORRECTION]
             and verification.holds)
    return report('ffn {W1, W2} staged program solved end to end', holds,
                  f'{state.classification.problem_class.name}; {program.describe()}; edit '
                  f'residual {verification.edit_residual:.1e}, protected drift '
                  f'{verification.protected_drift:.1e}')


def check_local_guarantee_reported() -> dict[str, bool]:
    setting = feed_forward_setting(UNIT_SWITCHING_TEACHER_CHANGE_NORM)
    problem = feed_forward_problem(
        frozenset({'W1', 'W2'}), infeasible_requirements(setting),
        (inverse_problem.PreservationOnSamples(inputs=(setting.protected_in_subspace,)),),
        setting.weights)
    state = compiler_passes.compile_inverse_problem(problem)
    verification = state.verification
    target_scope = state.result.guarantees[1].scope
    holds = (target_scope is solution_program.GuaranteeScope.LOCAL_CONVERGENCE
             and not verification.holds
             and verification.edit_residual > compiler_passes.VERIFIED_EDIT_RESIDUAL
             and verification.protected_drift <= compiler_passes.VERIFIED_DRIFT)
    return report('target needing a unit switched on: miss reported, drift kept', holds,
                  f'target guarantee {target_scope.name}; edit residual '
                  f'{verification.edit_residual:.1e}, protected drift '
                  f'{verification.protected_drift:.1e}')


def check_dual_step_equals_primal_step() -> dict[str, bool]:
    '''The dual step of the compiler, taken on the evaluated expression, against the
    primal step of experiment 8, taken on the model compiled by `torch_compile`.'''
    setting = feed_forward_setting()
    preservation = inverse_problem.PreservationOnSamples(
        inputs=(setting.protected_in_subspace,))
    requirement = infeasible_requirements(setting)[0]
    state = compiler_passes.run_passes(
        feed_forward_problem(frozenset({'W1', 'W2'}), (requirement,), (preservation,),
                             setting.weights), compiler_passes.ALL_PASSES[:5])
    problem = compiler_passes.general_problem(state, 'W1', setting.weights)
    coefficients = problem.zero_coefficients()
    dual_step = problem.slot_change(factored_slot_step.gauss_newton_coefficients(
        factored_slot_step.general_watched_jacobian(state.model, problem, setting.weights,
                                                    coefficients),
        problem.key_gram(),
        factored_slot_step.general_watched_residual(state.model, problem, setting.weights,
                                                    coefficients),
        solver_execution.GAUSS_NEWTON_DAMPING))
    compiled = solver_plan.compile_parametrised_model(solver_tasks.feed_forward_network(),
                                                      SIZES)
    weights = {name: setting.weights[name] for name in compiled.slot_names()}
    request = solver_plan.EditRequest(edit_inputs=requirement.inputs,
                                      edit_targets=requirement.targets,
                                      protected_inputs=preservation.inputs)
    primal_step = solver_execution.gauss_newton_direction(
        solver_plan.edit_jacobian(compiled, 'W1', request, weights),
        solver_plan.free_input_basis(compiled, 'W1', preservation.inputs, weights),
        solver_plan.edit_residual(compiled, request, weights))
    difference = float((dual_step.reshape(-1) - primal_step).norm() / primal_step.norm())
    return report('factored dual step equals the experiment-8 primal step',
                  difference < STEP_AGREEMENT, f'relative difference {difference:.1e}')


def check_infeasible_refusal() -> dict[str, bool]:
    setting = feed_forward_setting()
    problem = feed_forward_problem(
        frozenset({'W2'}), infeasible_requirements(setting),
        (inverse_problem.PreservationOnSamples(inputs=(setting.protected_in_subspace,)),),
        setting.weights)
    state = compiler_passes.compile_inverse_problem(problem)
    refusal = state.result
    holds = (isinstance(refusal, solution_program.Refusal)
             and refusal.ground is solution_program.RefusalGround.EDIT_KEYS_IN_PROTECTED_SPAN
             and refusal.proves_infeasibility())
    return report('ffn W2 alone refused, with a proof', holds,
                  f'{refusal.ground.name}, {refusal.implication.name}, evidence '
                  f'{dict(refusal.evidence)}')


def domain_preservation(setting: FeedForwardSetting) -> inverse_problem.PreservationOnDomain:
    return inverse_problem.PreservationOnDomain(
        domain_basis=setting.subspace, rows_per_input=4, witness_count=10)


def check_domain_refusal() -> dict[str, bool]:
    setting = feed_forward_setting()
    problem = feed_forward_problem(
        frozenset({'W2'}), infeasible_requirements(setting),
        (domain_preservation(setting),), setting.weights)
    refusal = compiler_passes.compile_inverse_problem(problem).result
    holds = (isinstance(refusal, solution_program.Refusal)
             and refusal.ground is solution_program.RefusalGround.DOMAIN_KEYS_SPAN_KEY_SPACE
             and refusal.proves_infeasibility())
    return report('ffn W2 under preservation on a subspace refused', holds,
                  f'{refusal.ground.name}, domain key rank '
                  f'{dict(refusal.evidence).get("domain key rank")}')


def check_domain_program() -> dict[str, bool]:
    setting = feed_forward_setting()
    problem = feed_forward_problem(
        frozenset({'W1'}), infeasible_requirements(setting),
        (domain_preservation(setting),), setting.weights)
    state = compiler_passes.compile_inverse_problem(problem)
    program, verification = state.result, state.verification
    holds = (isinstance(program, solution_program.SolutionProgram)
             and program.guarantees[0].scope
             is solution_program.GuaranteeScope.WHOLE_DOMAIN_EXACT
             and verification.holds)
    return report('ffn W1 under preservation on a subspace solved', holds,
                  f'{program.describe()}; guarantee {program.guarantees[0].scope.name}; '
                  f'drift at fresh domain points {verification.domain_drift:.1e}, edit '
                  f'residual {verification.edit_residual:.1e}')


def check_probability_refusal() -> dict[str, bool]:
    setting = feed_forward_setting()
    problem = feed_forward_problem(
        frozenset({'W2'}),
        (inverse_problem.ProbabilityBound(inputs=setting.edit_inputs, entries=(3,),
                                          lowest_probability=0.9),),
        (inverse_problem.PreservationOnSamples(inputs=(setting.protected_in_subspace,)),),
        setting.weights)
    state = compiler_passes.compile_inverse_problem(problem)
    refusal = state.result
    holds = (state.classification.problem_class is ProblemClass.CONVEX_IN_SLOTS
             and isinstance(refusal, solution_program.Refusal)
             and refusal.ground is solution_program.RefusalGround.OUTPUT_ROWS_INFEASIBLE
             and refusal.proves_infeasibility())
    return report('probability bound at W2 with keys spanned refused, a proof', holds,
                  f'{state.classification.problem_class.name}, {refusal.ground.name}, '
                  f'proof {refusal.proves_infeasibility()}')


def check_recycled_classification() -> dict[str, bool]:
    setting = feed_forward_setting()
    model = solver_tasks.feed_forward_network()
    requirements = infeasible_requirements(setting)
    preservations = (inverse_problem.PreservationOnSamples(
        inputs=(setting.protected_in_subspace,)),)
    results = {}
    for slots in (frozenset({'W1'}), frozenset({'W2'}), frozenset({'W1', 'W2'})):
        original = compiler_passes.classify_problem(feed_forward_problem(
            slots, requirements, preservations, setting.weights, model))
        recycled = compiler_passes.classify_problem(feed_forward_problem(
            slots, requirements, preservations, setting.weights, h2m.recycle(model)))
        results |= report(f'ffn {sorted(slots)} classification unchanged by recycle',
                          original == recycled, original.problem_class.name)
    return results


def check_attention_classification() -> dict[str, bool]:
    model = attention_is_all_you_need.encoder_self_attention()
    requirements = (inverse_problem.ExactOutputEquality(inputs=(), targets=()),)
    expected = {'W^{O}': ProblemClass.LINEAR_LEAST_NORM,
                'W^{V}': ProblemClass.LINEAR_LEAST_NORM,
                'W^{Q}': ProblemClass.STAGED_KEY_ORTHOGONAL}
    results = {}
    for slot, problem_class in expected.items():
        classifications = [compiler_passes.classify_problem(inverse_problem.InverseProblem(
            model=candidate, decision_slots=frozenset({slot}),
            specification=inverse_problem.Specification(requirements=requirements,
                                                        preservations=()),
            sizes=ATTENTION_SIZES, weights={}))
            for candidate in (model, h2m.recycle(model))]
        analysis = classifications[0].analysis_of(slot)
        results |= report(
            f'attention {slot} classified, and unchanged by recycle',
            classifications[0].problem_class is problem_class
            and classifications[0] == classifications[1],
            f'{classifications[0].problem_class.name}, symmetry actions '
            f'{len(analysis.symmetry_actions)}, key is model input '
            f'{analysis.key_is_model_input}')
    return results


def hidden_transformed(weights: inverse_problem.SlotWeights,
                       hidden_map: torch.Tensor) -> inverse_problem.SlotWeights:
    '''`W1 g` and `g⁻¹ W2` for an invertible `g` on the hidden units.'''
    return {'W1': weights['W1'] @ hidden_map,
            'W2': torch.linalg.solve(hidden_map, weights['W2'])}


def edited_held_out_outputs(weights: inverse_problem.SlotWeights,
                            requirement: inverse_problem.ExactOutputEquality,
                            protected: inverse_problem.ModelInputs,
                            held_out: torch.Tensor) -> tuple[torch.Tensor, ...]:
    state = compiler_passes.compile_inverse_problem(feed_forward_problem(
        frozenset({'W2'}), (requirement,),
        (inverse_problem.PreservationOnSamples(inputs=(protected,)),), weights))
    return (feed_forward_output(state.result.execute(weights), held_out),
            torch.tensor(state.feasibility[0].report.projected_rank))


def check_symmetry_equivalence() -> dict[str, bool]:
    setting = feed_forward_setting()
    generator = torch.Generator().manual_seed(2)
    edit_rows = random_rows(2, generator)
    current = feed_forward_output(setting.weights, edit_rows)
    requirement = inverse_problem.ExactOutputEquality(
        inputs=((edit_rows,),),
        targets=(current + torch.randn(current.shape, dtype=torch.float64,
                                       generator=generator),))
    protected = (random_rows(8, generator),)
    held_out = random_rows(HELD_OUT_COUNT, generator)
    reference, reference_rank = edited_held_out_outputs(setting.weights, requirement,
                                                        protected, held_out)
    permutation = torch.eye(SIZES['f'], dtype=torch.float64)[
        torch.randperm(SIZES['f'], generator=generator)]
    scaling = torch.diag(torch.exp(torch.randn(SIZES['f'], dtype=torch.float64,
                                               generator=generator)))
    permuted, permuted_rank = edited_held_out_outputs(
        hidden_transformed(setting.weights, permutation), requirement, protected, held_out)
    scaled, scaled_rank = edited_held_out_outputs(
        hidden_transformed(setting.weights, scaling), requirement, protected, held_out)
    permutation_difference = float((permuted - reference).abs().max())
    scaling_difference = float((scaled - reference).abs().max())
    return (report('permuted hidden units give the same edited function',
                   permutation_difference < EQUIVARIANCE_TOLERANCE
                   and permuted_rank == reference_rank,
                   f'largest held-out difference {permutation_difference:.1e}')
            | report('scaled hidden units give another least-norm edit',
                     scaling_difference > SCALING_DIFFERENCE and scaled_rank == reference_rank,
                     f'largest held-out difference {scaling_difference:.2e}, same projected '
                     f'rank {int(scaled_rank)}'))


def check_pass_semantics() -> dict[str, bool]:
    semantics = [compiler_pass.semantics for compiler_pass in compiler_passes.ALL_PASSES]
    return report('seven passes declare their semantics', len(semantics) == 7,
                  ', '.join(entry.name for entry in semantics))


def main() -> None:
    torch.manual_seed(0)
    results = {}
    for check in (check_feasible_closed_form, check_staged_program,
                  check_local_guarantee_reported, check_dual_step_equals_primal_step,
                  check_infeasible_refusal, check_domain_refusal, check_domain_program,
                  check_probability_refusal, check_recycled_classification,
                  check_attention_classification, check_symmetry_equivalence,
                  check_pass_semantics):
        results |= check()
    if all(results.values()):
        print('all ok')
        return
    print(f'{sum(not holds for holds in results.values())} failed')
    sys.exit(1)


if __name__ == '__main__':
    main()
