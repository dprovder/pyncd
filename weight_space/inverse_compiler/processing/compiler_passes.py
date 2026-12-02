# Claude Opus 5.5, effort 10.
'''The seven passes of the inverse compiler, the state handed from one to the next,
and the pipeline that runs them.

A pass is an object with a name, a `PassSemantics` and a `run` method that returns
a new `CompilationState`. The first, second, third and fifth passes read the
expression and the kinds of the requirements alone, and `classify_problem` runs
those four. The fourth, sixth and seventh read the weights and the inputs named
by the specification, and `compile_inverse_problem` runs all seven. A pass that
finds the state already holding a refusal returns it unchanged.

The solvers of phase 1 are those of experiments 1, 8 and 10 of 2026-12-02: the
closed-form edit orthogonal to the protected keys at the affine output slot, and
the projected Gauss–Newton step of
`weight_space.inverse_compiler.algebra.factored_slot_step` at an upstream slot
followed by the closed-form correction. Phase 3 adds three. Outputs jointly affine
in the decision slots, under any conjunction of requirement kinds, go to
`weight_space.inverse_compiler.algebra.specification_programs`, which derives a
linear system, a quadratic program or a cutting-plane program from the forms. A
chain of `Linear` weights whose product is a slot goes to the closed form in the
product, factored back. The objective of least norm in the balanced gauge wraps
any program so that it runs at the balanced point of every positive-scaling orbit.

The note is `obsidian/06-practice/research/Compositional Inverse Compiler.md`.
'''
from collections.abc import Sequence
from dataclasses import dataclass, replace
from enum import Enum
from typing import Protocol

import torch

import weight_space.algebra.joint_slot_degree as joint_slot_degree
import weight_space.algebra.solver_execution as solver_execution
import weight_space.algebra.solver_plan as solver_plan
import weight_space.algebra.structured_jacobian as structured_jacobian
import weight_space.algebra.symmetry_derivation as symmetry_derivation
import weight_space.inverse_compiler.algebra.factored_slot_step as factored_slot_step
import weight_space.inverse_compiler.algebra.least_norm_programs as least_norm_programs
import weight_space.inverse_compiler.algebra.multi_slot_synthesis as multi_slot_synthesis
import weight_space.inverse_compiler.algebra.problem_classification as problem_classification
import weight_space.inverse_compiler.algebra.specification_programs as specification_programs
import weight_space.inverse_compiler.data_structure.inverse_problem as inverse_problem
import weight_space.inverse_compiler.data_structure.solution_program as solution_program
import weight_space.inverse_compiler.registries.requirement_forms as requirement_forms
import weight_space.registries.symmetry_rules as symmetry_rules

UNCHANGED_RELATIVE_RESIDUAL = 1.0 - 1e-6
CONSISTENT_RELATIVE_RESIDUAL = 1e-8
VERIFIED_EDIT_RESIDUAL = 1e-8
VERIFIED_DRIFT = 1e-10
VERIFIED_CONVEX_VIOLATION = 1e-6
WITNESS_SEED = 0
FRESH_DOMAIN_SEED = 1
NORM_PRESERVING_KINDS = (symmetry_rules.GroupKind.PERMUTATION.value,
                         symmetry_rules.GroupKind.ORTHOGONAL.value)

Implication = solution_program.Implication
Source = solution_program.AssumptionSource
Scope = solution_program.GuaranteeScope
SolverKind = solution_program.SolverKind
Ground = solution_program.RefusalGround
Strategy = specification_programs.ProtectionStrategy
SolverClass = requirement_forms.SolverClass


class PassSemantics(Enum):
    WITHIN_ALGEBRA = 'a transformation within the algebra of the expression'
    EXTENDS_ALGEBRA = 'an extension of the algebra by a new registry of rules'
    SEPARATE_REPRESENTATION = 'a separate representation of the optimisation problem'


@dataclass(frozen=True)
class PassRecord:
    name: str
    semantics: PassSemantics
    summary: str


@dataclass(frozen=True, eq=False)
class KeyFeasibility:
    '''The keys of an isolated decision slot. `target_consistency` is the part of
    the required change of the slot result left outside the reach of the
    key-orthogonal changes, relative to the required change, and is measured at
    the affine output slot alone. `domain_key_rank` is the rank of the keys over
    the protected domain, exact when the key is the model input and a lower bound
    from witnesses otherwise.'''
    slot_name: str
    report: solver_plan.FeasibilityReport
    target_consistency: float | None
    domain_key_rank: int | None


@dataclass(frozen=True)
class VerificationReport:
    edit_residual: float
    protected_drift: float
    domain_drift: float | None
    change_norm: float
    holds: bool


@dataclass(frozen=True, eq=False)
class CompilationState:
    problem: inverse_problem.InverseProblem
    parametrised: problem_classification.ParametrisedGraph | None = None
    dependence: problem_classification.JointDependenceSummary | None = None
    symmetry_actions: dict[str, tuple[problem_classification.SymmetryAction, ...]] | None = None
    slot_analyses: tuple[problem_classification.SlotAnalysis, ...] | None = None
    classification: problem_classification.ProblemClassification | None = None
    solver_class: requirement_forms.SolverClass | None = None
    compiled: solver_plan.ParametrisedModel | None = None
    feasibility: tuple[KeyFeasibility, ...] = ()
    result: solution_program.CompilationResult | None = None
    verification: VerificationReport | None = None
    records: tuple[PassRecord, ...] = ()

    def recorded(self, compiler_pass: 'CompilerPass', summary: str,
                 **changes: object) -> 'CompilationState':
        return replace(self, **changes, records=(*self.records, PassRecord(
            name=compiler_pass.name, semantics=compiler_pass.semantics, summary=summary)))

    def is_refused(self) -> bool:
        return isinstance(self.result, solution_program.Refusal)

    def analysis_of(self, slot_name: str) -> problem_classification.SlotAnalysis:
        return next(analysis for analysis in self.slot_analyses
                    if analysis.slot_name == slot_name)

    def feasibility_of(self, slot_name: str) -> KeyFeasibility | None:
        return next((entry for entry in self.feasibility if entry.slot_name == slot_name),
                    None)


class CompilerPass(Protocol):
    name: str
    semantics: PassSemantics

    def run(self, state: CompilationState) -> CompilationState: ...


def ordered_weights(compiled: solver_plan.ParametrisedModel,
                    weights: inverse_problem.SlotWeights) -> inverse_problem.SlotWeights:
    return {name: weights[name] for name in compiled.slot_names()}


def edit_requirements(
        problem: inverse_problem.InverseProblem) -> tuple[inverse_problem.ExactOutputEquality, ...]:
    return tuple(requirement for requirement in problem.specification.requirements
                 if isinstance(requirement, inverse_problem.ExactOutputEquality))


def edit_inputs_and_targets(problem: inverse_problem.InverseProblem) -> tuple[
        tuple[inverse_problem.ModelInputs, ...], tuple[torch.Tensor, ...]]:
    requirements = edit_requirements(problem)
    return (tuple(model_inputs for requirement in requirements
                  for model_inputs in requirement.inputs),
            tuple(target for requirement in requirements for target in requirement.targets))


def protected_keys(state: CompilationState, slot_name: str,
                   weights: inverse_problem.SlotWeights) -> torch.Tensor:
    '''The keys of `slot_name` at every protected input, with the domain basis in
    place of the keys over a domain when the key is the model input.'''
    analysis = state.analysis_of(slot_name)
    rows = []
    for preservation in state.problem.specification.preservations:
        match preservation:
            case inverse_problem.PreservationOnSamples(inputs=inputs):
                rows.append(solver_plan.slot_keys(state.compiled, slot_name, inputs, weights))
            case inverse_problem.PreservationOnDomain() if analysis.key_is_model_input:
                rows.append(preservation.domain_basis)
            case inverse_problem.PreservationOnDomain():
                rows.append(solver_plan.slot_keys(
                    state.compiled, slot_name,
                    preservation.witnesses(torch.Generator().manual_seed(WITNESS_SEED)),
                    weights))
    key_size = int(torch.tensor(
        weights[slot_name].shape[:state.compiled.factors[slot_name].site.input_rank]).prod())
    return (torch.cat(rows) if rows
            else torch.zeros(0, key_size, dtype=weights[slot_name].dtype))


def domain_key_rank(state: CompilationState, slot_name: str,
                    weights: inverse_problem.SlotWeights) -> int | None:
    domains = [preservation for preservation in state.problem.specification.preservations
               if isinstance(preservation, inverse_problem.PreservationOnDomain)]
    if not domains:
        return None
    analysis = state.analysis_of(slot_name)
    keys = torch.cat([
        domain.domain_basis if analysis.key_is_model_input
        else solver_plan.slot_keys(state.compiled, slot_name,
                                   domain.witnesses(torch.Generator().manual_seed(WITNESS_SEED)),
                                   weights)
        for domain in domains])
    return solver_plan.matrix_rank(keys)


def key_feasibility(edit_keys: torch.Tensor, protected: torch.Tensor,
                    slot_name: str) -> solver_plan.FeasibilityReport:
    basis = factored_slot_step.orthonormal_protected_basis(protected, edit_keys.shape[1])
    projected = edit_keys - edit_keys @ basis @ basis.T
    projected_values = torch.linalg.svdvals(projected)
    edit_scale = float(torch.linalg.svdvals(edit_keys).max())
    relative_smallest = float(projected_values.min()) / edit_scale
    projected_rank = int((projected_values
                          > solver_plan.FEASIBILITY_RELATIVE_TOLERANCE * edit_scale).sum())
    is_feasible = (projected_rank == edit_keys.shape[0]
                   and relative_smallest > solver_plan.FEASIBILITY_RELATIVE_TOLERANCE)
    return solver_plan.FeasibilityReport(
        slot_name=slot_name,
        feasibility=(solver_plan.Feasibility.FEASIBLE if is_feasible
                     else solver_plan.Feasibility.INFEASIBLE),
        edit_key_count=edit_keys.shape[0], key_size=edit_keys.shape[1],
        protected_key_rank=basis.shape[1],
        joint_key_rank=solver_plan.matrix_rank(torch.cat([protected, edit_keys])),
        projected_rank=projected_rank, relative_smallest_projected_value=relative_smallest)


@dataclass(frozen=True, eq=False)
class ClosedFormSolve:
    change: torch.Tensor
    required_change: torch.Tensor
    reached_change: torch.Tensor

    def relative_unreached(self) -> float:
        required = float(self.required_change.norm())
        return (float((self.required_change - self.reached_change).norm()) / required
                if required > 0 else 0.0)


def closed_form_solve(state: CompilationState, slot_name: str,
                      weights: inverse_problem.SlotWeights) -> ClosedFormSolve:
    '''The least-norm change of the affine output slot that is orthogonal to its
    protected keys and moves the edit outputs as close to their targets as such a
    change can, from `solver_execution.projected_least_norm_solution`.'''
    inputs, targets = edit_inputs_and_targets(state.problem)
    solver_plan.check_row_layout(state.compiled, slot_name, inputs[0], weights)
    edit_keys = solver_plan.slot_keys(state.compiled, slot_name, inputs, weights)
    basis = factored_slot_step.orthonormal_protected_basis(
        protected_keys(state, slot_name, weights), edit_keys.shape[1])
    projected = edit_keys - edit_keys @ basis @ basis.T
    required = (solver_execution.target_rows(targets, edit_keys)
                - solver_plan.slot_output_rows(state.compiled.outputs_at(inputs, weights),
                                               edit_keys))
    change = solver_execution.projected_least_norm_solution(projected, edit_keys, required)
    return ClosedFormSolve(change=change.reshape(weights[slot_name].shape),
                           required_change=required, reached_change=edit_keys @ change)


@dataclass(frozen=True)
class DependencePass:
    name: str = '1. dependence and joint degree'
    semantics: PassSemantics = PassSemantics.WITHIN_ALGEBRA

    def run(self, state: CompilationState) -> CompilationState:
        parametrised = problem_classification.parametrised_graph(state.problem.model)
        dependence = problem_classification.joint_dependence_of(
            parametrised, state.problem.decision_slots)
        return state.recorded(
            self, f'output {dependence.dependence.value} in the decision slots, total '
                  f'degree {dependence.total_degree}',
            parametrised=parametrised, dependence=dependence)


@dataclass(frozen=True)
class SymmetryPass:
    name: str = '2. symmetry'
    semantics: PassSemantics = PassSemantics.WITHIN_ALGEBRA

    def run(self, state: CompilationState) -> CompilationState:
        actions = problem_classification.symmetry_actions_by_slot(state.parametrised)
        return state.recorded(
            self, f'{sum(len(entries) for entries in actions.values())} slot actions of '
                  f'derived generators', symmetry_actions=actions)


@dataclass(frozen=True)
class StructuredDerivativePass:
    name: str = '3. structured differentiation'
    semantics: PassSemantics = PassSemantics.EXTENDS_ALGEBRA

    def run(self, state: CompilationState) -> CompilationState:
        analyses = tuple(problem_classification.analyse_slot(
            state.parametrised, slot, state.problem.decision_slots, state.symmetry_actions)
            for slot in sorted(state.problem.decision_slots))
        isolated = [analysis.slot_name for analysis in analyses if analysis.is_isolated()]
        return state.recorded(self, f'isolated decision slots {isolated}',
                              slot_analyses=analyses)


@dataclass(frozen=True)
class FeasibilityPass:
    name: str = '4. feasibility and conditioning'
    semantics: PassSemantics = PassSemantics.SEPARATE_REPRESENTATION

    def run(self, state: CompilationState) -> CompilationState:
        flat = structured_jacobian.flatten_parametrised_model(state.problem.model)
        compiled = solver_plan.ParametrisedModel(
            flat=flat, classifications={},
            factors={analysis.slot_name: structured_jacobian.compile_slot_factors(
                flat, analysis.slot_name, state.problem.sizes)
                for analysis in state.slot_analyses if analysis.is_isolated()})
        if not compiled.factors:
            return state.recorded(self, 'no isolated decision slot to compile',
                                  compiled=compiled)
        compiled_state = replace(state, compiled=compiled)
        weights = ordered_weights(compiled, state.problem.weights)
        inputs, _ = edit_inputs_and_targets(state.problem)
        entries = []
        for analysis in state.slot_analyses:
            if not analysis.is_isolated() or not inputs:
                continue
            edit_keys = solver_plan.slot_keys(compiled, analysis.slot_name, inputs, weights)
            report = key_feasibility(
                edit_keys, protected_keys(compiled_state, analysis.slot_name, weights),
                analysis.slot_name)
            consistency = None
            if analysis.is_affine_at_output and analysis.downstream_is_identity:
                consistency = closed_form_solve(
                    compiled_state, analysis.slot_name, weights).relative_unreached()
            entries.append(KeyFeasibility(
                slot_name=analysis.slot_name, report=report, target_consistency=consistency,
                domain_key_rank=domain_key_rank(compiled_state, analysis.slot_name, weights)))
        return state.recorded(
            self, '; '.join(f'{entry.slot_name}: {entry.report.reason()}' for entry in entries),
            compiled=compiled, feasibility=tuple(entries))


@dataclass(frozen=True)
class ReformulationPass:
    name: str = '5. reformulation'
    semantics: PassSemantics = PassSemantics.SEPARATE_REPRESENTATION

    def run(self, state: CompilationState) -> CompilationState:
        specification = state.problem.specification
        forms = tuple(requirement_forms.form_of(requirement).form
                      for requirement in specification.requirements)
        classification = problem_classification.ProblemClassification(
            decision_slots=tuple(sorted(state.problem.decision_slots)),
            joint_dependence=state.dependence,
            slot_analyses=state.slot_analyses,
            requirement_forms=forms,
            preservation_forms=tuple(requirement_forms.form_of(preservation).form
                                     for preservation in specification.preservations),
            problem_class=problem_classification.problem_class_of(
                state.dependence, state.slot_analyses, forms))
        solver_class = requirement_forms.solver_class_of(
            (*forms, *classification.preservation_forms), is_jointly_affine(state))
        return state.recorded(self, f'{classification.problem_class.name}, '
                                    f'{solver_class.name}',
                              classification=classification, solver_class=solver_class)


def common_assumptions(state: CompilationState) -> tuple[solution_program.Assumption, ...]:
    return (
        solution_program.Assumption(
            f'the joint degree of the output in {sorted(state.problem.decision_slots)} is '
            f'{state.dependence.dependence.value}, an upper bound from the degree rules',
            Source.EXPRESSION_RULE),
        solution_program.Assumption(
            'each changed slot is read by one Linear at operand 0, against a key the slot '
            'does not reach', Source.EXPRESSION_RULE),
        solution_program.Assumption(
            'the least-norm solutions and the rank tests are those of ordinary linear '
            'algebra on the stacked keys', Source.LINEAR_ALGEBRA),
        solution_program.Assumption(
            f'a singular value below {solver_plan.FEASIBILITY_RELATIVE_TOLERANCE} times the '
            f'largest edit key counts as zero, and the rows of a slot result are read '
            f'broadcast positions first, which is checked at run time',
            Source.NUMERICAL_OBSERVATION),
        solution_program.Assumption(
            'the targets, the protected inputs and the protected domain are given',
            Source.SUPPLIED_SPECIFICATION))


def symmetry_limits(state: CompilationState, slot_names: Sequence[str]) -> tuple[str, ...]:
    limits = []
    for slot_name in slot_names:
        kinds = sorted({kind for kind, _, _ in state.symmetry_actions.get(slot_name, ())
                        if kind not in NORM_PRESERVING_KINDS})
        if kinds:
            limits.append(
                f'the derived {", ".join(kinds)} symmetry acts on {slot_name} and does not '
                f'preserve the norm, so two weight settings of one orbit give two different '
                f'least-norm edits and two different edited functions')
    return tuple(limits)


def preservation_scope(state: CompilationState, slot_name: str) -> solution_program.GuaranteeScope:
    analysis = state.analysis_of(slot_name)
    preservations = state.problem.specification.preservations
    is_whole_domain = bool(preservations) and analysis.key_is_model_input and all(
        isinstance(preservation, inverse_problem.PreservationOnDomain)
        for preservation in preservations)
    return Scope.WHOLE_DOMAIN_EXACT if is_whole_domain else Scope.SAMPLED_INPUTS_EXACT


def weakest_scope(state: CompilationState,
                  slot_names: Sequence[str]) -> solution_program.GuaranteeScope:
    scopes = {preservation_scope(state, slot_name) for slot_name in slot_names}
    return (Scope.WHOLE_DOMAIN_EXACT if scopes == {Scope.WHOLE_DOMAIN_EXACT}
            else Scope.SAMPLED_INPUTS_EXACT)


def closed_form_program(state: CompilationState,
                        output: problem_classification.SlotAnalysis) -> solution_program.SolutionProgram:
    def execute(weights: inverse_problem.SlotWeights) -> inverse_problem.SlotWeights:
        ordered = ordered_weights(state.compiled, weights)
        solve = closed_form_solve(state, output.slot_name, ordered)
        return ordered | {output.slot_name: ordered[output.slot_name] + solve.change}
    return solution_program.SolutionProgram(
        steps=(solution_program.ProgramStep(
            output.slot_name, solution_program.SolverKind.CLOSED_FORM_KEY_NULL_SPACE,
            f'{output.slot_name} writes the output through a Linear, so keeping the output '
            f'at a protected input is keeping its result there, which the key-orthogonal '
            f'change does exactly'),),
        assumptions=common_assumptions(state),
        guarantees=(
            solution_program.Guarantee(
                'every protected output is unchanged', preservation_scope(state, output.slot_name),
                Implication.EQUIVALENT),
            solution_program.Guarantee(
                'every edit output reaches its target, and the change has the least norm of '
                'all changes of the slot that do so', Scope.SAMPLED_INPUTS_EXACT,
                Implication.EQUIVALENT)),
        limits=('one model output', 'a Linear without a bias',
                *symmetry_limits(state, (output.slot_name,))),
        execute=execute)


def staged_program(state: CompilationState, upstream: str,
                   output: problem_classification.SlotAnalysis | None,
                   candidates: Sequence[factored_slot_step.LinearisedCandidate]
                   ) -> solution_program.SolutionProgram:
    inputs, targets = edit_inputs_and_targets(state.problem)
    watched = factored_slot_step.merged_watched(
        [factored_slot_step.every_entry(requirement)
         for requirement in edit_requirements(state.problem)])
    corrected = output is not None and output.slot_name in state.problem.decision_slots

    def execute(weights: inverse_problem.SlotWeights) -> inverse_problem.SlotWeights:
        ordered = ordered_weights(state.compiled, weights)
        problem = factored_slot_step.factored_slot_problem(
            state.compiled, upstream, watched, protected_keys(state, upstream, ordered),
            ordered)
        outcome = factored_slot_step.gauss_newton_slot_edit(
            state.compiled, problem, ordered, factored_slot_step.GaussNewtonSettings())
        stepped = ordered | {upstream: ordered[upstream] + outcome.weight_change}
        if not corrected:
            return stepped
        solve = closed_form_solve(state, output.slot_name, stepped)
        return stepped | {output.slot_name: stepped[output.slot_name] + solve.change}

    compared = ', '.join(f'{candidate.slot_name} residual '
                         f'{candidate.relative_linearised_residual:.1e} predicted ‖ΔW‖ '
                         f'{candidate.predicted_change_norm:.2f}' for candidate in candidates)
    steps = [solution_program.ProgramStep(
        upstream, solution_program.SolverKind.FACTORED_PROJECTED_GAUSS_NEWTON,
        f'the output is nonlinear in {upstream}, whose key it does not reach; the '
        f'linearised step leaves the smallest residual ({compared})')]
    if corrected:
        steps.append(solution_program.ProgramStep(
            output.slot_name, solution_program.SolverKind.CLOSED_FORM_CORRECTION,
            f'the correction fits the same outputs as the step at {upstream}, with keys read '
            f'after that step, which leaves the protected keys unchanged'))
    return solution_program.SolutionProgram(
        steps=tuple(steps),
        assumptions=(*common_assumptions(state), solution_program.Assumption(
            f'{upstream} is chosen among the isolated slots by the residual of one '
            f'linearised step', Source.NUMERICAL_OBSERVATION)),
        guarantees=(
            solution_program.Guarantee(
                'every protected output is unchanged to every order, because each step '
                'changes a slot orthogonally to its protected keys and no later step reads '
                'a protected key that an earlier step changed',
                weakest_scope(state, [step.slot_name for step in steps]),
                Implication.SUFFICIENT),
            solution_program.Guarantee(
                'every edit output reaches its target when the iteration converges',
                Scope.LOCAL_CONVERGENCE, Implication.FIRST_ORDER)),
        limits=('one model output', 'a Linear without a bias',
                'no claim of least norm over the decision slots together',
                'a unit that the target needs to switch on cannot be reached by '
                'linearisation',
                *symmetry_limits(state, [step.slot_name for step in steps])),
        execute=execute)


def is_jointly_affine(state: CompilationState) -> bool:
    return state.dependence.dependence in (joint_slot_degree.JointDependence.JOINTLY_AFFINE,
                                           joint_slot_degree.JointDependence.CONSTANT)


PHASE_ONE_KINDS = (inverse_problem.ExactOutputEquality, inverse_problem.PreservationOnSamples,
                   inverse_problem.PreservationOnDomain)


def needs_output_rows(state: CompilationState) -> bool:
    '''Whether a jointly affine problem leaves the closed form of phase 1: more
    than one decision slot, no slot writing the output, or a kind of requirement
    other than exact equality and preservation.'''
    specification = state.problem.specification
    output = state.classification.affine_output_slot()
    return (len(state.problem.decision_slots) > 1 or output is None
            or not all(isinstance(entry, PHASE_ONE_KINDS) for entry in (
                *specification.requirements, *specification.preservations)))


def absorbed_keys(state: CompilationState, slot_name: str, strategy: Strategy,
                  weights: inverse_problem.SlotWeights) -> torch.Tensor | None:
    '''The keys a slot's change is made orthogonal to: those over every protected
    domain, and those at the protected samples when the strategy writes them as
    keys.'''
    analysis = state.analysis_of(slot_name)
    rows = []
    for preservation in state.problem.specification.preservations:
        match preservation:
            case inverse_problem.PreservationOnSamples(inputs=inputs) if (
                    strategy is Strategy.KEY_ORTHOGONAL):
                rows.append(solver_plan.slot_keys(state.compiled, slot_name, inputs, weights))
            case inverse_problem.PreservationOnDomain() if analysis.key_is_model_input:
                rows.append(preservation.domain_basis)
            case inverse_problem.PreservationOnDomain():
                rows.append(solver_plan.slot_keys(
                    state.compiled, slot_name, requirement_forms.domain_witnesses(preservation),
                    weights))
    return torch.cat(rows).double() if rows else None


def protection_implication(state: CompilationState, strategy: Strategy) -> Implication:
    '''How the protection written into the slot maps relates to the preservation
    requirements. Rows on the outputs are equivalent for jointly affine outputs.
    Keys are equivalent for one slot whose `Linear` writes the output, with a
    domain read at the model input. Keys of several slots, each kept alone, are
    sufficient, and keys of a domain read at witnesses are necessary.'''
    preservations = state.problem.specification.preservations
    slots = sorted(state.problem.decision_slots)
    by_keys = [preservation for preservation in preservations
               if isinstance(preservation, inverse_problem.PreservationOnDomain)
               or (isinstance(preservation, inverse_problem.PreservationOnSamples)
                   and strategy is Strategy.KEY_ORTHOGONAL)]
    if not by_keys:
        return Implication.EQUIVALENT
    if any(isinstance(preservation, inverse_problem.PreservationOnDomain)
           and not state.analysis_of(slot).key_is_model_input
           for preservation in by_keys for slot in slots):
        return Implication.NECESSARY
    only = state.analysis_of(slots[0])
    if len(slots) == 1 and only.is_affine_at_output and only.downstream_is_identity:
        return Implication.EQUIVALENT
    return Implication.SUFFICIENT


def row_entries(state: CompilationState, strategy: Strategy) -> tuple[object, ...]:
    specification = state.problem.specification
    return (*specification.requirements,
            *(preservation for preservation in specification.preservations
              if specification_programs.is_written_as_rows(preservation, strategy)))


def solved_rows(state: CompilationState, weights: inverse_problem.SlotWeights,
                strategy: Strategy) -> specification_programs.SpecificationSolve:
    layout = specification_programs.layout_of(state.compiled, weights,
                                              row_entries(state, strategy))
    forms = [specification_programs.SlotMapForm(
        slot_name=slot,
        writes_output=(state.analysis_of(slot).is_affine_at_output
                       and state.analysis_of(slot).downstream_is_identity),
        protected_keys=absorbed_keys(state, slot, strategy, weights))
        for slot in sorted(state.problem.decision_slots)]
    return specification_programs.solve_specification(
        layout, specification_programs.decision_slot_maps(state.compiled, weights, layout,
                                                          forms),
        protection_implication(state, strategy))


SOLVER_KIND_OF_CLASS = {
    SolverClass.LEAST_NORM_LINEAR_SYSTEM: SolverKind.LEAST_NORM_OUTPUT_ROWS,
    SolverClass.KEY_ORTHOGONAL_PROJECTION: SolverKind.LEAST_NORM_OUTPUT_ROWS,
    SolverClass.STRICTLY_CONVEX_QUADRATIC_PROGRAM: SolverKind.ACTIVE_SET_QUADRATIC_PROGRAM,
    SolverClass.CONVEX_PROGRAM_BY_CUTTING_PLANES: SolverKind.CUTTING_PLANE_PROGRAM}


def solve_evidence(solved: specification_programs.SpecificationSolve
                   ) -> tuple[tuple[str, float], ...]:
    return (('largest row violation', solved.solve.largest_violation),
            ('remaining convex violation', solved.remaining_violation),
            ('working rows', float(solved.solve.working_rows)),
            ('total rows', float(solved.solve.total_rows)),
            ('cut rounds', float(solved.cut_rounds)),
            *((f'active {label}', float(count))
              for label, count in sorted(solved.solve.active_counts.items())))


def rows_refusal(solved: specification_programs.SpecificationSolve,
                 reason: str) -> solution_program.Refusal:
    if not solved.solve.is_feasible:
        return solution_program.Refusal(
            Ground.OUTPUT_ROWS_INFEASIBLE,
            f'{reason}: a working set of {solved.solve.working_rows} of '
            f'{solved.solve.total_rows} rows is violated by '
            f'{solved.solve.largest_violation:.2e} at its least-norm solution',
            solved.implication, solve_evidence(solved))
    return solution_program.Refusal(
        Ground.PROGRAM_NOT_CONVERGED,
        f'{reason}: the convex constraints are still violated by '
        f'{solved.remaining_violation:.2e} after {solved.cut_rounds} rounds of cuts',
        None, solve_evidence(solved))


def protection_strategy_of(state: CompilationState) -> Strategy:
    '''Key orthogonality for one slot whose `Linear` writes the output, where it is
    equivalent to the preservation and needs one row per key in place of one per
    protected output, and rows on the outputs otherwise.'''
    output = state.classification.affine_output_slot()
    if output is not None and state.problem.decision_slots == {output.slot_name}:
        return Strategy.KEY_ORTHOGONAL
    return Strategy.OUTPUT_ROWS


def output_rows_program(state: CompilationState, strategy: Strategy | None = None
                        ) -> solution_program.CompilationResult:
    '''The least-norm change of every decision slot together under the rows of every
    requirement, which is the parallel composition of the slots through the sum
    of their dual normal matrices.'''
    chosen = protection_strategy_of(state) if strategy is None else strategy
    slots = sorted(state.problem.decision_slots)
    weights = ordered_weights(state.compiled, state.problem.weights)
    solved = solved_rows(state, weights, chosen)
    if not solved.is_solved():
        return rows_refusal(solved, f'the {solved.solver_class.value} over {slots}')

    def execute(given: inverse_problem.SlotWeights) -> inverse_problem.SlotWeights:
        ordered = ordered_weights(state.compiled, given)
        changes = solved_rows(state, ordered, chosen).changes
        return ordered | {slot: ordered[slot] + changes[slot] for slot in slots}

    is_cut = solved.solver_class is SolverClass.CONVEX_PROGRAM_BY_CUTTING_PLANES
    protection = protection_implication(state, chosen)
    return solution_program.SolutionProgram(
        steps=(solution_program.ProgramStep(
            ', '.join(slots), SOLVER_KIND_OF_CLASS[solved.solver_class],
            f'the output is {state.dependence.dependence.value} in {slots}, so the rows of '
            f'every requirement are {solved.solver_class.value}; '
            f'{solved.solve.working_rows} of {solved.solve.total_rows} rows were needed and '
            f'{sum(solved.solve.active_counts.values())} are active'),),
        assumptions=(
            solution_program.Assumption(
                f'the output is {state.dependence.dependence.value} in {slots}, so the '
                f'derivative of the outputs in each slot is the same at every weight',
                Source.EXPRESSION_RULE),
            solution_program.Assumption(
                'the derivative of each slot is read by torch from the compiled '
                'expression, or as the key tensored with the identity where the slot\'s '
                'Linear writes the output', Source.LINEAR_ALGEBRA),
            solution_program.Assumption(
                f'a row holds when it is violated by at most '
                f'{least_norm_programs.FEASIBILITY_RELATIVE_TOLERANCE} times one plus the '
                f'largest bound', Source.NUMERICAL_OBSERVATION),
            solution_program.Assumption(
                'the requirements and the protected inputs are given',
                Source.SUPPLIED_SPECIFICATION)),
        guarantees=(
            solution_program.Guarantee(
                'every requirement holds at its points' + (
                    f', each convex one to {specification_programs.CONVEX_TOLERANCE}'
                    if is_cut else ''),
                Scope.SAMPLED_INPUTS_EXACT, Implication.EQUIVALENT),
            solution_program.Guarantee(
                f'every protected output is kept: {chosen.value}',
                (Scope.WHOLE_DOMAIN_EXACT if any(
                    isinstance(preservation, inverse_problem.PreservationOnDomain)
                    for preservation in state.problem.specification.preservations)
                 and protection is Implication.EQUIVALENT else Scope.SAMPLED_INPUTS_EXACT),
                protection),
            solution_program.Guarantee(
                f'the change has the least norm over {slots} together among the changes '
                f'meeting the rows', Scope.SAMPLED_INPUTS_EXACT,
                solved.implication or Implication.FIRST_ORDER)),
        limits=('one model output',
                *(('the least norm holds up to the convex tolerance, since every cut '
                   'contains the feasible set',) if is_cut else ()),
                *symmetry_limits(state, slots)),
        execute=execute)


def product_slot_of(state: CompilationState) -> joint_slot_degree.ProductSlot | None:
    '''The product slot of the chain of `Linear`s ending at the output, when its
    weights are the decision slots and each is a matrix.'''
    try:
        product = joint_slot_degree.product_slot_of_linear_chain(
            state.parametrised.graph, state.parametrised.output)
    except joint_slot_degree.NotALinearChain:
        return None
    if (frozenset(product.slot_names) != state.problem.decision_slots
            or len(product.slot_names) != 2
            or any(state.problem.weights[name].dim() != 2 for name in product.slot_names)):
        return None
    return product


@dataclass(frozen=True, eq=False)
class ProductSolve:
    solved: specification_programs.SpecificationSolve
    factored: multi_slot_synthesis.FactoredProduct | None


def solved_product(state: CompilationState, product: joint_slot_degree.ProductSlot,
                   weights: inverse_problem.SlotWeights) -> ProductSolve:
    '''The least-norm change `ΔM` of the product `M = W1 W2`, whose key is the key
    of the first `Linear` and whose result is the output, and its factors.'''
    first, second = product.slot_names
    layout = specification_programs.layout_of(state.compiled, weights,
                                              row_entries(state, Strategy.KEY_ORTHOGONAL))
    protected = absorbed_keys(state, first, Strategy.KEY_ORTHOGONAL, weights)
    keys = solver_plan.slot_keys(state.compiled, first, layout.points, weights).double()
    basis = specification_programs.orthonormal_basis(protected)
    projected = specification_programs.projected_off(keys, basis)
    shape = (weights[first].shape[0], weights[second].shape[1])
    slot_map = least_norm_programs.key_kronecker_slot_map(
        'product', keys, projected, shape[1], shape)
    solved = specification_programs.solve_specification(layout, (slot_map,),
                                                         Implication.EQUIVALENT)
    if not solved.is_solved():
        return ProductSolve(solved=solved, factored=None)
    return ProductSolve(solved=solved, factored=multi_slot_synthesis.factored_product(
        weights[first].double(), weights[second].double(), solved.changes['product']))


def product_slot_program(state: CompilationState, product: joint_slot_degree.ProductSlot
                         ) -> solution_program.CompilationResult:
    '''The joint problem over the weights of a chain, which is multilinear in them,
    solved in their product, in which the output is affine. Dropping the rank
    bound of the product relaxes the problem, so the product problem is necessary
    for the joint one, and equivalent to it when the solution has a rank within
    the hidden size.'''
    first, second = product.slot_names
    weights = ordered_weights(state.compiled, state.problem.weights)
    outcome = solved_product(state, product, weights)
    if outcome.factored is None:
        refusal = rows_refusal(outcome.solved, f'the product of {first} and {second}')
        return replace(refusal, implication=(
            None if refusal.implication is None else Implication.NECESSARY))
    factored = outcome.factored
    if not factored.is_exact():
        return solution_program.Refusal(
            Ground.PRODUCT_RANK_EXCEEDED,
            f'the least-norm product has rank {factored.product_rank}, above the hidden size '
            f'{factored.hidden_size}, so no factors of the chain give it; a product of lower '
            f'rank may meet the requirements, and no rule here decides it',
            None, (('product rank', float(factored.product_rank)),
                   ('hidden size', float(factored.hidden_size))))

    def execute(given: inverse_problem.SlotWeights) -> inverse_problem.SlotWeights:
        ordered = ordered_weights(state.compiled, given)
        factors = solved_product(state, product, ordered).factored
        return ordered | {first: factors.first.to(ordered[first].dtype),
                          second: factors.second.to(ordered[second].dtype)}

    return solution_program.SolutionProgram(
        steps=(solution_program.ProgramStep(
            f'{first} {second}', SolverKind.PRODUCT_SLOT_CLOSED_FORM,
            f'the output is multilinear in {first} and {second}, which form a chain of '
            f'Linear weights, and affine in their product; the product is changed by the '
            f'closed form and split back by {factored.choice.value}'),),
        assumptions=(
            solution_program.Assumption(
                f'the output is the product of the key of {first} with {first} {second}, '
                f'read from the chain by product_slot_of_linear_chain', Source.EXPRESSION_RULE),
            solution_program.Assumption(
                f'the rank of the product is at most the hidden size '
                f'{factored.hidden_size}, checked at a relative singular value of '
                f'{multi_slot_synthesis.RANK_RELATIVE_TOLERANCE}',
                Source.NUMERICAL_OBSERVATION)),
        guarantees=(
            solution_program.Guarantee(
                'every requirement holds at its points and every protected output is kept',
                weakest_scope(state, [first]), Implication.EQUIVALENT),
            solution_program.Guarantee(
                'the product change has the least norm of all product changes meeting the '
                'rows, so no pair of factors meets them with a smaller change of the product',
                Scope.SAMPLED_INPUTS_EXACT, Implication.EQUIVALENT)),
        limits=('the change of the factors is not the least-norm change of the factors',
                'one model output', 'a chain of two Linear weights without a bias'),
        execute=execute)


def balanced_gauge_program(state: CompilationState, inner: solution_program.SolutionProgram
                           ) -> solution_program.SolutionProgram:
    '''`inner` run at the balanced point of every positive-scaling orbit of the
    derived generators, with the change carried back to the given weights.'''
    generators = symmetry_derivation.derive_symmetries(state.parametrised.graph)
    slots = sorted(state.problem.decision_slots)

    def execute(given: inverse_problem.SlotWeights) -> inverse_problem.SlotWeights:
        ordered = ordered_weights(state.compiled, given)
        fix = multi_slot_synthesis.balanced_gauge(ordered, generators)
        edited = inner.execute(fix.canonical)
        return ordered | {slot: ordered[slot] + fix.carried_back(
            slot, edited[slot] - fix.canonical[slot]) for slot in slots}

    return replace(
        inner,
        steps=(solution_program.ProgramStep(
            ', '.join(slots), SolverKind.BALANCED_GAUGE,
            'a derived positive-scaling symmetry acts on a decision slot, and the balanced '
            'point is the one point of each orbit at which the scaled norms agree'),
            *inner.steps),
        guarantees=(*inner.guarantees, solution_program.Guarantee(
            'the edited function is the same from every point of the positive-scaling '
            'orbit of the weights', Scope.SAMPLED_INPUTS_EXACT, Implication.EQUIVALENT)),
        limits=tuple(limit for limit in inner.limits if 'does not preserve' not in limit),
        execute=execute)


def select_solution(state: CompilationState) -> solution_program.CompilationResult:
    classification = state.classification
    problem_class = classification.problem_class
    unsupported = sorted({entry.kind.value for entry in (
        *state.problem.specification.requirements, *state.problem.specification.preservations)
        if not isinstance(entry, (inverse_problem.ExactOutputEquality,
                                  inverse_problem.PreservationOnSamples,
                                  inverse_problem.PreservationOnDomain))})
    product = product_slot_of(state)
    if product is not None:
        return product_slot_program(state, product)
    if is_jointly_affine(state) and needs_output_rows(state):
        return output_rows_program(state)
    if problem_class in (problem_classification.ProblemClass.CONVEX_IN_SLOTS,
                         problem_classification.ProblemClass.NONCONVEX) or unsupported:
        return solution_program.Refusal(
            solution_program.RefusalGround.NO_SOLVER_FOR_PROBLEM_CLASS,
            f'the problem is {problem_class.value}, and no solver here takes {unsupported}',
            None)
    if problem_class is problem_classification.ProblemClass.NO_ISOLATED_SLOT:
        return solution_program.Refusal(
            solution_program.RefusalGround.NO_ISOLATED_DECISION_SLOT,
            '; '.join(f'{analysis.slot_name}: {analysis.pullback_refusal}'
                      for analysis in classification.slot_analyses), None)
    output = classification.affine_output_slot()
    if output is not None:
        entry = state.feasibility_of(output.slot_name)
        is_only_slot = classification.decision_slots == (output.slot_name,)
        evidence = (('protected key rank', float(entry.report.protected_key_rank)),
                    ('key size', float(entry.report.key_size)),
                    ('projected rank', float(entry.report.projected_rank)),
                    ('relative unreached change', entry.target_consistency))
        if (entry.domain_key_rank == entry.report.key_size and not output.key_is_model_input
                and is_only_slot):
            return solution_program.Refusal(
                solution_program.RefusalGround.DOMAIN_KEYS_SPAN_KEY_SPACE,
                f'keys of {output.slot_name} at points of the protected domain span all '
                f'{entry.report.key_size} directions, so only the zero change keeps every '
                f'output on the domain, and the zero change leaves the edit outputs where '
                f'they are', Implication.EQUIVALENT,
                (('domain key rank', float(entry.domain_key_rank)), *evidence))
        if entry.target_consistency <= CONSISTENT_RELATIVE_RESIDUAL:
            return closed_form_program(state, output)
        if is_only_slot:
            return solution_program.Refusal(
                solution_program.RefusalGround.EDIT_KEYS_IN_PROTECTED_SPAN,
                f'{entry.report.reason()}; a change of {output.slot_name} that keeps every '
                f'protected output reaches {1 - entry.target_consistency:.2e} of the '
                f'required change', Implication.EQUIVALENT, evidence)
    weights = ordered_weights(state.compiled, state.problem.weights)
    watched = factored_slot_step.merged_watched(
        [factored_slot_step.every_entry(requirement)
         for requirement in edit_requirements(state.problem)])
    candidates = [factored_slot_step.linearised_candidate(
        state.compiled, factored_slot_step.factored_slot_problem(
            state.compiled, analysis.slot_name, watched,
            protected_keys(state, analysis.slot_name, weights), weights), weights)
        for analysis in classification.upstream_slots() if not analysis.key_reached_by]
    usable = sorted((candidate for candidate in candidates
                     if candidate.null_dimension > 0
                     and candidate.relative_linearised_residual < UNCHANGED_RELATIVE_RESIDUAL),
                    key=factored_slot_step.LinearisedCandidate.ordering_key)
    if not usable:
        return solution_program.Refusal(
            solution_program.RefusalGround.EDIT_KEYS_IN_PROTECTED_SPAN,
            f'no isolated upstream slot changes the edit outputs with a change orthogonal '
            f'to its protected keys ({[candidate.slot_name for candidate in candidates]})',
            Implication.SUFFICIENT)
    return staged_program(state, usable[0].slot_name, output, candidates)


@dataclass(frozen=True)
class SolverSelectionPass:
    name: str = '6. solver selection and composition'
    semantics: PassSemantics = PassSemantics.SEPARATE_REPRESENTATION

    def run(self, state: CompilationState) -> CompilationState:
        result = select_solution(state)
        if (isinstance(result, solution_program.SolutionProgram)
                and state.problem.specification.objective
                is inverse_problem.Objective.LEAST_CHANGE_NORM_IN_BALANCED_GAUGE):
            result = balanced_gauge_program(state, result)
        summary = (result.describe() if isinstance(result, solution_program.SolutionProgram)
                   else f'refused: {result.ground.name}')
        return state.recorded(self, summary, result=result)


def largest_change(compiled: solver_plan.ParametrisedModel,
                   inputs: Sequence[inverse_problem.ModelInputs],
                   before: inverse_problem.SlotWeights,
                   after: inverse_problem.SlotWeights) -> float:
    if not inputs:
        return 0.0
    return float((compiled.outputs_at(inputs, after)
                  - compiled.outputs_at(inputs, before)).abs().max())


def requirement_violations(state: CompilationState, edited: inverse_problem.SlotWeights
                           ) -> tuple[tuple[object, float], ...]:
    '''The violation of every requirement, and of every preservation other than over
    samples and over a domain, by the model at `edited`, read by running it.'''
    specification = state.problem.specification
    entries = (*specification.requirements,
               *(preservation for preservation in specification.preservations
                 if not isinstance(preservation, (inverse_problem.PreservationOnSamples,
                                                  inverse_problem.PreservationOnDomain))))
    if not entries:
        return ()
    layout = specification_programs.layout_of(
        state.compiled, ordered_weights(state.compiled, state.problem.weights), entries)
    return tuple(zip(entries, specification_programs.entry_violations(
        state.compiled, layout, edited)))


def measured(state: CompilationState,
             edited: inverse_problem.SlotWeights) -> VerificationReport:
    compiled = state.compiled
    original = ordered_weights(compiled, state.problem.weights)
    violations = requirement_violations(state, edited)
    edit_residual = max((violation for _, violation in violations), default=0.0)
    requirements_hold = all(
        violation <= (VERIFIED_CONVEX_VIOLATION if requirement_forms.rule_of(entry).is_cut
                      else VERIFIED_EDIT_RESIDUAL) for entry, violation in violations)
    sampled = [model_inputs for preservation in state.problem.specification.preservations
               if isinstance(preservation, inverse_problem.PreservationOnSamples)
               for model_inputs in preservation.inputs]
    domains = [preservation for preservation in state.problem.specification.preservations
               if isinstance(preservation, inverse_problem.PreservationOnDomain)]
    domain_drift = (max(largest_change(
        compiled, domain.witnesses(torch.Generator().manual_seed(FRESH_DOMAIN_SEED)),
        original, edited) for domain in domains) if domains else None)
    protected_drift = largest_change(compiled, sampled, original, edited)
    return VerificationReport(
        edit_residual=edit_residual, protected_drift=protected_drift,
        domain_drift=domain_drift,
        change_norm=float(sum((edited[name] - original[name]).pow(2).sum()
                              for name in original)) ** 0.5,
        holds=(requirements_hold and protected_drift <= VERIFIED_DRIFT
               and (domain_drift is None or domain_drift <= VERIFIED_DRIFT)))


@dataclass(frozen=True)
class VerificationPass:
    name: str = '7. verification'
    semantics: PassSemantics = PassSemantics.SEPARATE_REPRESENTATION

    def run(self, state: CompilationState) -> CompilationState:
        report = measured(state, state.result.execute(state.problem.weights))
        return state.recorded(
            self, f'edit residual {report.edit_residual:.1e}, protected drift '
                  f'{report.protected_drift:.1e}, domain drift {report.domain_drift}',
            verification=report)


STRUCTURAL_PASSES: tuple[CompilerPass, ...] = (
    DependencePass(), SymmetryPass(), StructuredDerivativePass(), ReformulationPass())
ALL_PASSES: tuple[CompilerPass, ...] = (
    DependencePass(), SymmetryPass(), StructuredDerivativePass(), FeasibilityPass(),
    ReformulationPass(), SolverSelectionPass(), VerificationPass())


def run_passes(problem: inverse_problem.InverseProblem,
               passes: Sequence[CompilerPass]) -> CompilationState:
    state = CompilationState(problem=problem)
    for compiler_pass in passes:
        if state.is_refused():
            break
        state = compiler_pass.run(state)
    return state


def classify_problem(
        problem: inverse_problem.InverseProblem) -> problem_classification.ProblemClassification:
    return run_passes(problem, STRUCTURAL_PASSES).classification


def compile_inverse_problem(problem: inverse_problem.InverseProblem) -> CompilationState:
    return run_passes(problem, ALL_PASSES)
