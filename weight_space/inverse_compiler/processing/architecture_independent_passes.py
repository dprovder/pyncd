# Claude Opus 5.5, effort 10.
'''The seven passes of the inverse compiler for any expression whose operators have
rules, with no solver written for an architecture.

`compiler_passes` compiles a model through `torch_compile` and reads each slot
through `structured_jacobian.find_slot_site`, so it takes one unbiased `Linear` per
slot, no convolution window and no loop. The passes here keep its semantics and its
types, `ProblemClassification`, `SolutionProgram` and `Refusal`, and replace what
those assumptions fixed.

1. Dependence reads the degree of the output through loops with
   `slot_reading.wire_degrees_through_loops`.
2. Symmetry runs `symmetry_derivation` and records why when it refuses the graph.
3. Structured differentiation pulls preservation back through every reader of a
   slot with `slot_reading.slot_reading`.
4. Feasibility evaluates the expression with `expression_evaluation` and reads the
   keys from the Kronecker factors of
   `weight_space/inverse_compiler/registries/slot_derivative_structure.py`.
5. Reformulation is `problem_classification.problem_class_of`, unchanged.
6. Solver selection ranks the isolated slots by one linearised step and chooses the
   solver of each by `solver_selection.select_slot_solver`.
7. Verification evaluates the edited expression.

Which slots to try first is a heuristic, held in `candidate_order` and kept apart
from the operator rules.

The note is `obsidian/06-practice/research/Compositional Inverse Compiler.md`.
'''
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

import torch

import weight_space.algebra.joint_slot_degree as joint_slot_degree
import weight_space.algebra.solver_execution as solver_execution
import weight_space.algebra.solver_plan as solver_plan
import weight_space.inverse_compiler.algebra.expression_evaluation as expression_evaluation
import weight_space.inverse_compiler.algebra.factored_slot_step as factored_slot_step
import weight_space.inverse_compiler.algebra.problem_classification as problem_classification
import weight_space.inverse_compiler.algebra.slot_reading as slot_reading
import weight_space.inverse_compiler.algebra.solver_selection as solver_selection
import weight_space.inverse_compiler.data_structure.inverse_problem as inverse_problem
import weight_space.inverse_compiler.data_structure.solution_program as solution_program
import weight_space.inverse_compiler.processing.compiler_passes as compiler_passes
import weight_space.inverse_compiler.registries.requirement_forms as requirement_forms

Implication = solution_program.Implication
Source = solution_program.AssumptionSource
Scope = solution_program.GuaranteeScope
PassSemantics = compiler_passes.PassSemantics
WITNESS_SEED = 0
FRESH_DOMAIN_SEED = 1
CONSISTENT_RELATIVE_RESIDUAL = 1e-8
UNCHANGED_RELATIVE_RESIDUAL = 1.0 - 1e-6
VERIFIED_EDIT_RESIDUAL = 1e-8
VERIFIED_DRIFT = 1e-10


@dataclass(frozen=True, eq=False)
class SlotFeasibility:
    '''`report` is the rank test of the keys of an isolated slot, `target_consistency`
    the relative part of the required result change out of reach at a slot whose
    reader writes the output, and `domain_key_rank` the rank of the keys over a
    protected domain.'''
    slot_name: str
    report: solver_plan.FeasibilityReport
    target_consistency: float | None
    domain_key_rank: int | None


@dataclass(frozen=True, eq=False)
class GeneralState:
    problem: inverse_problem.InverseProblem
    model: expression_evaluation.EvaluatedModel | None = None
    dependence: problem_classification.JointDependenceSummary | None = None
    symmetry_actions: dict[str, tuple[problem_classification.SymmetryAction, ...]] | None = None
    symmetry_refusal: str | None = None
    readings: tuple[slot_reading.SlotReading, ...] = ()
    slot_analyses: tuple[problem_classification.SlotAnalysis, ...] = ()
    feasibility: tuple[SlotFeasibility, ...] = ()
    classification: problem_classification.ProblemClassification | None = None
    solver_choices: tuple[tuple[str, solver_selection.SolverChoice], ...] = ()
    result: solution_program.CompilationResult | None = None
    verification: compiler_passes.VerificationReport | None = None
    records: tuple[compiler_passes.PassRecord, ...] = ()

    def recorded(self, name: str, semantics: compiler_passes.PassSemantics, summary: str,
                 **changes: object) -> 'GeneralState':
        return replace(self, **changes, records=(*self.records, compiler_passes.PassRecord(
            name=name, semantics=semantics, summary=summary)))

    def reading_of(self, slot_name: str) -> slot_reading.SlotReading:
        return next(reading for reading in self.readings if reading.slot_name == slot_name)

    def analysis_of(self, slot_name: str) -> problem_classification.SlotAnalysis:
        return next(analysis for analysis in self.slot_analyses
                    if analysis.slot_name == slot_name)

    def feasibility_of(self, slot_name: str) -> SlotFeasibility | None:
        return next((entry for entry in self.feasibility if entry.slot_name == slot_name),
                    None)

    def is_refused(self) -> bool:
        return isinstance(self.result, solution_program.Refusal)


def edit_requirements(problem: inverse_problem.InverseProblem
                      ) -> tuple[inverse_problem.ExactOutputEquality
                                 | inverse_problem.PartialOutputConstraint, ...]:
    return tuple(requirement for requirement in problem.specification.requirements
                 if isinstance(requirement, (inverse_problem.ExactOutputEquality,
                                             inverse_problem.PartialOutputConstraint)))


def watched_requirement(problem: inverse_problem.InverseProblem
                        ) -> factored_slot_step.WatchedRequirement:
    parts = []
    for requirement in edit_requirements(problem):
        match requirement:
            case inverse_problem.ExactOutputEquality():
                parts.append(factored_slot_step.every_entry(requirement))
            case inverse_problem.PartialOutputConstraint():
                parts.append(factored_slot_step.WatchedRequirement(
                    inputs=requirement.inputs, watched_entries=requirement.selected_entries,
                    targets=requirement.targets))
    return factored_slot_step.merged_watched(parts)


def key_size_of(state: GeneralState, slot_name: str) -> int:
    reading = state.reading_of(slot_name)
    return factored_slot_step.slot_layout(
        reading, tuple(state.problem.weights[slot_name].shape)).key_size()


def domain_keys(state: GeneralState, slot_name: str,
                domain: inverse_problem.PreservationOnDomain,
                weights: inverse_problem.SlotWeights) -> torch.Tensor:
    if state.analysis_of(slot_name).key_is_model_input:
        return domain.domain_basis
    return factored_slot_step.stacked_key_rows(
        state.model, state.reading_of(slot_name),
        domain.witnesses(torch.Generator().manual_seed(WITNESS_SEED)), weights,
        key_size_of(state, slot_name))


def protected_keys(state: GeneralState, slot_name: str,
                   weights: inverse_problem.SlotWeights) -> torch.Tensor:
    key_size = key_size_of(state, slot_name)
    rows = []
    for preservation in state.problem.specification.preservations:
        match preservation:
            case inverse_problem.PreservationOnSamples(inputs=inputs):
                rows.append(factored_slot_step.stacked_key_rows(
                    state.model, state.reading_of(slot_name), inputs, weights, key_size))
            case inverse_problem.PreservationOnDomain():
                rows.append(domain_keys(state, slot_name, preservation, weights))
    dtype = weights[slot_name].dtype
    return torch.cat(rows) if rows else torch.zeros(0, key_size, dtype=dtype)


def general_problem(state: GeneralState, slot_name: str,
                    weights: inverse_problem.SlotWeights) -> factored_slot_step.GeneralSlotProblem:
    return factored_slot_step.general_slot_problem(
        state.model, state.reading_of(slot_name), watched_requirement(state.problem),
        protected_keys(state, slot_name, weights), weights)


@dataclass(frozen=True, eq=False)
class RowSolve:
    change: torch.Tensor
    relative_unreached: float


def closed_form_rows(state: GeneralState, slot_name: str,
                     weights: inverse_problem.SlotWeights) -> RowSolve:
    '''The least-norm change of a slot whose one reader writes the whole watched
    output, orthogonal to the protected keys. The required change of each row of the
    reader's result is the transpose of the output's arrangement applied to the
    output miss, read by one reverse pass through an offset.'''
    problem = general_problem(state, slot_name, weights)
    required = factored_slot_step.transposed_jacobian_product(
        state.model, problem, weights,
        factored_slot_step.general_watched_residual(
            state.model, problem, weights,
            torch.zeros(problem.projected_edit_keys.shape[0], problem.free_size(),
                        dtype=weights[slot_name].dtype)))
    edit_keys = torch.cat([factors.key_rows() for factors in problem.edit_factors])
    change = solver_execution.projected_least_norm_solution(
        problem.projected_edit_keys, edit_keys, required)
    required_norm = float(required.norm())
    return RowSolve(
        change=problem.layout.as_slot(change),
        relative_unreached=(float((required - edit_keys @ change).norm()) / required_norm
                            if required_norm > 0 else 0.0))


def dependence_pass(state: GeneralState) -> GeneralState:
    model = expression_evaluation.evaluated_model(state.problem.model, state.problem.sizes)
    classification = slot_reading.output_classification(model.graph,
                                                        state.problem.decision_slots)
    dependence = problem_classification.JointDependenceSummary(
        dependence=classification.dependence, total_degree=classification.total_degree,
        cross_terms=classification.cross_terms)
    return state.recorded(
        '1. dependence and joint degree', PassSemantics.WITHIN_ALGEBRA,
        f'output {dependence.dependence.value} in the decision slots, total degree '
        f'{dependence.total_degree}', model=model, dependence=dependence)


def symmetry_pass(state: GeneralState) -> GeneralState:
    graph = state.model.graph
    try:
        actions = problem_classification.symmetry_actions_by_slot(
            problem_classification.ParametrisedGraph(graph=graph, leaves=(),
                                                     output=graph.cod[0]))
        refusal = None
    except Exception as error:
        actions, refusal = {}, f'{type(error).__name__}: {error}'
    return state.recorded(
        '2. symmetry', PassSemantics.WITHIN_ALGEBRA,
        (f'{sum(len(entries) for entries in actions.values())} slot actions' if refusal is None
         else f'no generator derived: {refusal[:120]}'),
        symmetry_actions=actions, symmetry_refusal=refusal)


def structured_derivative_pass(state: GeneralState) -> GeneralState:
    graph = state.model.graph
    readings = tuple(slot_reading.slot_reading(graph, slot)
                     for slot in sorted(state.problem.decision_slots))
    analyses = tuple(slot_reading.slot_analysis(graph, reading, state.problem.decision_slots,
                                                state.symmetry_actions)
                     for reading in readings)
    return state.recorded(
        '3. structured differentiation', PassSemantics.EXTENDS_ALGEBRA,
        f'isolated decision slots {[reading.slot_name for reading in readings if reading.is_isolated()]}',
        readings=readings, slot_analyses=analyses)


def feasibility_pass(state: GeneralState) -> GeneralState:
    weights = state.problem.weights
    watched = watched_requirement(state.problem)
    entries = []
    for analysis in state.slot_analyses:
        if not analysis.is_isolated() or not watched.inputs:
            continue
        key_size = key_size_of(state, analysis.slot_name)
        edit_keys = factored_slot_step.stacked_key_rows(
            state.model, state.reading_of(analysis.slot_name), watched.inputs, weights,
            key_size)
        report = compiler_passes.key_feasibility(
            edit_keys, protected_keys(state, analysis.slot_name, weights), analysis.slot_name)
        consistency = None
        if (analysis.is_affine_at_output and analysis.downstream_is_identity
                and all(isinstance(requirement, inverse_problem.ExactOutputEquality)
                        for requirement in edit_requirements(state.problem))):
            consistency = closed_form_rows(state, analysis.slot_name, weights).relative_unreached
        domains = [preservation for preservation in state.problem.specification.preservations
                   if isinstance(preservation, inverse_problem.PreservationOnDomain)]
        domain_rank = (solver_plan.matrix_rank(torch.cat([
            domain_keys(state, analysis.slot_name, domain, weights) for domain in domains]))
            if domains else None)
        entries.append(SlotFeasibility(analysis.slot_name, report, consistency, domain_rank))
    return state.recorded(
        '4. feasibility and conditioning', PassSemantics.SEPARATE_REPRESENTATION,
        '; '.join(f'{entry.slot_name}: {entry.report.reason()}' for entry in entries),
        feasibility=tuple(entries))


def reformulation_pass(state: GeneralState) -> GeneralState:
    specification = state.problem.specification
    forms = tuple(requirement_forms.form_of(requirement).form
                  for requirement in specification.requirements)
    classification = problem_classification.ProblemClassification(
        decision_slots=tuple(sorted(state.problem.decision_slots)),
        joint_dependence=state.dependence, slot_analyses=state.slot_analyses,
        requirement_forms=forms,
        preservation_forms=tuple(requirement_forms.form_of(preservation).form
                                 for preservation in specification.preservations),
        problem_class=problem_classification.problem_class_of(
            state.dependence, state.slot_analyses, forms))
    return state.recorded('5. reformulation', PassSemantics.SEPARATE_REPRESENTATION,
                          classification.problem_class.name, classification=classification)


def candidate_order(state: GeneralState) -> tuple[problem_classification.SlotAnalysis, ...]:
    '''The intervention heuristic: every isolated decision slot whose key no other
    decision slot reaches, a slot whose reader is read by fewer operations first,
    then by name. Nothing in it is an operator rule.'''
    return tuple(sorted((analysis for analysis in state.slot_analyses
                         if analysis.is_isolated() and not analysis.key_reached_by),
                        key=lambda analysis: (analysis.reader_count, analysis.slot_name)))


def measured_pass_seconds(state: GeneralState, weights: inverse_problem.SlotWeights) -> float:
    model_inputs = watched_requirement(state.problem).inputs[0]
    start = time.perf_counter()
    with torch.no_grad():
        state.model.run(model_inputs, weights)
    return time.perf_counter() - start


def solver_choice_for(state: GeneralState, problem: factored_slot_step.GeneralSlotProblem,
                      pass_seconds: float, reader_writes_output: bool
                      ) -> solver_selection.SolverChoice:
    return solver_selection.select_slot_solver(solver_selection.SolverSizing(
        watched_count=sum(len(entries) for entries in problem.requirement.watched_entries),
        edit_rows=problem.projected_edit_keys.shape[0], passed_size=problem.free_size(),
        key_size=problem.layout.key_size(), input_count=len(problem.requirement.inputs),
        reader_writes_output=reader_writes_output, model_pass_seconds=pass_seconds,
        key_gram_condition=solver_selection.key_gram_condition(problem.projected_edit_keys)))


def common_assumptions(state: GeneralState) -> tuple[solution_program.Assumption, ...]:
    return (
        solution_program.Assumption(
            f'the joint degree of the output in {sorted(state.problem.decision_slots)} is '
            f'{state.dependence.dependence.value}, an upper bound from the degree rules read '
            f'through every loop', Source.EXPRESSION_RULE),
        solution_program.Assumption(
            'each changed slot is read only by operations whose pullback rule holds, against '
            'keys the slot does not reach, and every reader contracts the same positions',
            Source.EXPRESSION_RULE),
        solution_program.Assumption(
            'the derivative of each reader in the slot is the Kronecker factor K ⊗ I read '
            'off its signature by position', Source.EXPRESSION_RULE),
        solution_program.Assumption(
            'the least-norm solutions and the rank tests are ordinary linear algebra on the '
            'stacked keys', Source.LINEAR_ALGEBRA),
        solution_program.Assumption(
            f'a singular value below {solver_plan.FEASIBILITY_RELATIVE_TOLERANCE} times the '
            f'largest edit key counts as zero', Source.NUMERICAL_OBSERVATION),
        solution_program.Assumption('the targets and the protected inputs are given',
                                    Source.SUPPLIED_SPECIFICATION))


def preservation_scope(state: GeneralState, slot_names: Sequence[str]) -> solution_program.GuaranteeScope:
    preservations = state.problem.specification.preservations
    is_whole_domain = bool(preservations) and all(
        isinstance(preservation, inverse_problem.PreservationOnDomain)
        for preservation in preservations) and all(
        state.analysis_of(slot_name).key_is_model_input for slot_name in slot_names)
    return Scope.WHOLE_DOMAIN_EXACT if is_whole_domain else Scope.SAMPLED_INPUTS_EXACT


def symmetry_limits(state: GeneralState, slot_names: Sequence[str]) -> tuple[str, ...]:
    if state.symmetry_refusal is not None:
        return (f'no symmetry was derived ({state.symmetry_refusal[:80]}), so whether the '
                f'least-norm edit depends on the representative of an orbit is unknown',)
    limits = []
    for slot_name in slot_names:
        kinds = sorted({kind for kind, _, _ in state.symmetry_actions.get(slot_name, ())
                        if kind not in compiler_passes.NORM_PRESERVING_KINDS})
        if kinds:
            limits.append(f'the derived {", ".join(kinds)} symmetry acts on {slot_name} and '
                          f'does not preserve the norm')
    return tuple(limits)


def closed_form_program(state: GeneralState,
                        output: problem_classification.SlotAnalysis) -> solution_program.SolutionProgram:
    def execute(weights: inverse_problem.SlotWeights) -> inverse_problem.SlotWeights:
        solve = closed_form_rows(state, output.slot_name, weights)
        return weights | {output.slot_name: weights[output.slot_name] + solve.change}
    return solution_program.SolutionProgram(
        steps=(solution_program.ProgramStep(
            output.slot_name, solution_program.SolverKind.CLOSED_FORM_KEY_NULL_SPACE,
            f'the one reader of {output.slot_name} writes the output, so keeping a protected '
            f'output is keeping its result there'),),
        assumptions=common_assumptions(state),
        guarantees=(
            solution_program.Guarantee('every protected output is unchanged',
                                       preservation_scope(state, (output.slot_name,)),
                                       Implication.EQUIVALENT),
            solution_program.Guarantee(
                'every edit output reaches its target with the least norm of all changes of '
                'the slot that keep the protected outputs', Scope.SAMPLED_INPUTS_EXACT,
                Implication.EQUIVALENT)),
        limits=('one model output', *symmetry_limits(state, (output.slot_name,))),
        execute=execute)


def staged_program(state: GeneralState, upstream: str,
                   choice: solver_selection.SolverChoice,
                   output: problem_classification.SlotAnalysis | None,
                   compared: str) -> solution_program.SolutionProgram:
    corrected = (output is not None and output.slot_name != upstream
                 and output.slot_name in state.problem.decision_slots)

    def execute(weights: inverse_problem.SlotWeights) -> inverse_problem.SlotWeights:
        problem = general_problem(state, upstream, weights)
        outcome = factored_slot_step.general_gauss_newton_edit(
            state.model, problem, weights, factored_slot_step.DualStepSettings(),
            choice.chosen.solver)
        stepped = weights | {upstream: weights[upstream] + outcome.weight_change}
        if not corrected:
            return stepped
        solve = closed_form_rows(state, output.slot_name, stepped)
        return stepped | {output.slot_name: stepped[output.slot_name] + solve.change}

    steps = [solution_program.ProgramStep(
        upstream, solution_program.SolverKind.FACTORED_PROJECTED_GAUSS_NEWTON,
        f'{upstream} is isolated and its linearised step leaves the smallest residual '
        f'({compared}); the step is solved by {choice.chosen.solver.name}, estimated '
        f'{choice.chosen.seconds:.2e} s')]
    if corrected:
        steps.append(solution_program.ProgramStep(
            output.slot_name, solution_program.SolverKind.CLOSED_FORM_CORRECTION,
            'the correction fits the same outputs with keys read after the first step'))
    in_loop = state.reading_of(upstream).is_in_loop()
    tied = len(state.reading_of(upstream).readers) > 1
    limits = ['no claim of least norm over the decision slots together',
              'a unit that the target needs to switch on cannot be reached by linearisation',
              *symmetry_limits(state, [step.slot_name for step in steps])]
    if choice.is_ill_conditioned():
        limits.append(f'the projected edit keys have a Gram condition number of '
                      f'{choice.key_gram_condition:.1e}')
    if in_loop or tied:
        limits.append(f'{upstream} is read {"inside a loop" if in_loop else ""}'
                      f'{" and " if in_loop and tied else ""}{"by several operations" if tied else ""}, '
                      f'so its change keeps the result of every occurrence, which is a '
                      f'stronger condition than keeping the output')
    return solution_program.SolutionProgram(
        steps=tuple(steps),
        assumptions=(*common_assumptions(state), solution_program.Assumption(
            f'{upstream} is chosen among the isolated slots by the residual of one '
            f'linearised step', Source.NUMERICAL_OBSERVATION)),
        guarantees=(
            solution_program.Guarantee(
                'every protected output is unchanged to every order',
                preservation_scope(state, [step.slot_name for step in steps]),
                Implication.SUFFICIENT),
            solution_program.Guarantee(
                'every edit output reaches its target when the iteration converges',
                Scope.LOCAL_CONVERGENCE, Implication.FIRST_ORDER)),
        limits=tuple(limits), execute=execute)


def refusal_for_unsupported(state: GeneralState) -> solution_program.Refusal | None:
    classification = state.classification
    unsupported = sorted({entry.kind.value for entry in (
        *state.problem.specification.requirements, *state.problem.specification.preservations)
        if not isinstance(entry, (inverse_problem.ExactOutputEquality,
                                  inverse_problem.PartialOutputConstraint,
                                  inverse_problem.PreservationOnSamples,
                                  inverse_problem.PreservationOnDomain))})
    if classification.problem_class in (problem_classification.ProblemClass.CONVEX_IN_SLOTS,
                                        problem_classification.ProblemClass.NONCONVEX) or unsupported:
        return solution_program.Refusal(
            solution_program.RefusalGround.NO_SOLVER_FOR_PROBLEM_CLASS,
            f'the problem is {classification.problem_class.value}, and no solver here takes '
            f'{unsupported}', None)
    if classification.problem_class is problem_classification.ProblemClass.NO_ISOLATED_SLOT:
        return solution_program.Refusal(
            solution_program.RefusalGround.NO_ISOLATED_DECISION_SLOT,
            '; '.join(f'{analysis.slot_name}: {analysis.pullback_refusal}'
                      for analysis in classification.slot_analyses), None)
    return None


def output_slot_result(state: GeneralState, output: problem_classification.SlotAnalysis
                       ) -> solution_program.CompilationResult | None:
    entry = state.feasibility_of(output.slot_name)
    if entry is None or entry.target_consistency is None:
        return None
    is_only_slot = state.classification.decision_slots == (output.slot_name,)
    evidence = (('protected key rank', float(entry.report.protected_key_rank)),
                ('key size', float(entry.report.key_size)),
                ('projected rank', float(entry.report.projected_rank)),
                ('relative unreached change', entry.target_consistency))
    if (entry.domain_key_rank == entry.report.key_size and not output.key_is_model_input
            and is_only_slot):
        return solution_program.Refusal(
            solution_program.RefusalGround.DOMAIN_KEYS_SPAN_KEY_SPACE,
            f'keys of {output.slot_name} at points of the protected domain span all '
            f'{entry.report.key_size} directions, so only the zero change keeps every output '
            f'on the domain', Implication.EQUIVALENT,
            (('domain key rank', float(entry.domain_key_rank)), *evidence))
    if entry.target_consistency <= CONSISTENT_RELATIVE_RESIDUAL:
        return closed_form_program(state, output)
    if is_only_slot:
        return solution_program.Refusal(
            solution_program.RefusalGround.EDIT_KEYS_IN_PROTECTED_SPAN,
            f'{entry.report.reason()}; a change of {output.slot_name} that keeps every '
            f'protected output reaches {1 - entry.target_consistency:.2e} of the required '
            f'change', Implication.EQUIVALENT, evidence)
    return None


def select_general_solution(state: GeneralState) -> tuple[
        solution_program.CompilationResult, tuple[tuple[str, solver_selection.SolverChoice], ...]]:
    refusal = refusal_for_unsupported(state)
    if refusal is not None:
        return refusal, ()
    output = state.classification.affine_output_slot()
    if output is not None:
        result = output_slot_result(state, output)
        if result is not None:
            return result, ()
    weights = state.problem.weights
    pass_seconds = measured_pass_seconds(state, weights)
    candidates, choices = [], []
    for analysis in candidate_order(state):
        problem = general_problem(state, analysis.slot_name, weights)
        if problem.free_dimension() == 0:
            continue
        choice = solver_choice_for(state, problem, pass_seconds,
                                   analysis.downstream_is_identity)
        choices.append((analysis.slot_name, choice))
        if choice.chosen is None:
            continue
        candidates.append(factored_slot_step.general_linearised_candidate(
            state.model, problem, weights))
    usable = sorted((candidate for candidate in candidates
                     if candidate.relative_linearised_residual < UNCHANGED_RELATIVE_RESIDUAL),
                    key=factored_slot_step.LinearisedCandidate.ordering_key)
    if not usable:
        return solution_program.Refusal(
            solution_program.RefusalGround.EDIT_KEYS_IN_PROTECTED_SPAN,
            f'no isolated slot changes the edit outputs with a change orthogonal to its '
            f'protected keys within the memory budget '
            f'({[candidate.slot_name for candidate in candidates]})',
            Implication.SUFFICIENT), tuple(choices)
    compared = ', '.join(f'{candidate.slot_name} residual '
                         f'{candidate.relative_linearised_residual:.1e}'
                         for candidate in candidates)
    chosen = usable[0].slot_name
    return staged_program(state, chosen, dict(choices)[chosen], output, compared), tuple(choices)


def solver_selection_pass(state: GeneralState) -> GeneralState:
    result, choices = select_general_solution(state)
    summary = (result.describe() if isinstance(result, solution_program.SolutionProgram)
               else f'refused: {result.ground.name}')
    return state.recorded('6. solver selection and composition',
                          PassSemantics.SEPARATE_REPRESENTATION, summary, result=result,
                          solver_choices=choices)


def largest_change(model: expression_evaluation.EvaluatedModel,
                   inputs: Sequence[inverse_problem.ModelInputs],
                   before: inverse_problem.SlotWeights,
                   after: inverse_problem.SlotWeights) -> float:
    if not inputs:
        return 0.0
    with torch.no_grad():
        return float((model.outputs_at(inputs, after) - model.outputs_at(inputs, before)
                      ).abs().max())


def measured(state: GeneralState,
             edited: inverse_problem.SlotWeights) -> compiler_passes.VerificationReport:
    original = state.problem.weights
    watched = watched_requirement(state.problem)
    with torch.no_grad():
        edit_residual = max((float((target.reshape(-1) - state.model.run(
            model_inputs, edited).reshape(-1)[entries]).abs().max())
            for model_inputs, entries, target in zip(
                watched.inputs, watched.watched_entries, watched.targets)), default=0.0)
    sampled = [model_inputs for preservation in state.problem.specification.preservations
               if isinstance(preservation, inverse_problem.PreservationOnSamples)
               for model_inputs in preservation.inputs]
    domains = [preservation for preservation in state.problem.specification.preservations
               if isinstance(preservation, inverse_problem.PreservationOnDomain)]
    domain_drift = (max(largest_change(
        state.model, domain.witnesses(torch.Generator().manual_seed(FRESH_DOMAIN_SEED)),
        original, edited) for domain in domains) if domains else None)
    protected_drift = largest_change(state.model, sampled, original, edited)
    return compiler_passes.VerificationReport(
        edit_residual=edit_residual, protected_drift=protected_drift, domain_drift=domain_drift,
        change_norm=float(sum((edited[name] - original[name]).pow(2).sum()
                              for name in original)) ** 0.5,
        holds=(edit_residual <= VERIFIED_EDIT_RESIDUAL and protected_drift <= VERIFIED_DRIFT
               and (domain_drift is None or domain_drift <= VERIFIED_DRIFT)))


def verification_pass(state: GeneralState) -> GeneralState:
    report = measured(state, state.result.execute(state.problem.weights))
    return state.recorded(
        '7. verification', PassSemantics.SEPARATE_REPRESENTATION,
        f'edit residual {report.edit_residual:.1e}, protected drift '
        f'{report.protected_drift:.1e}, domain drift {report.domain_drift}',
        verification=report)


STRUCTURAL_PASSES = (dependence_pass, symmetry_pass, structured_derivative_pass,
                     reformulation_pass)
ALL_PASSES = (dependence_pass, symmetry_pass, structured_derivative_pass, feasibility_pass,
              reformulation_pass, solver_selection_pass, verification_pass)


type GeneralPass = Callable[[GeneralState], GeneralState]


def run_general_passes(problem: inverse_problem.InverseProblem,
                       passes: Sequence[GeneralPass] = ALL_PASSES) -> GeneralState:
    state = GeneralState(problem=problem)
    for compiler_pass in passes:
        if state.is_refused():
            break
        state = compiler_pass(state)
    return state


def classify_general_problem(problem: inverse_problem.InverseProblem
                             ) -> problem_classification.ProblemClassification:
    return run_general_passes(problem, STRUCTURAL_PASSES).classification
