# Claude Opus 5.5, effort 10.
'''The mathematical form of each kind of requirement, one rule per requirement
class.

Each rule states four things about its requirement.

- The feasible set, as a constraint on the model outputs `z` at the evaluation
  points of the requirement, with nothing said of the parameters.
- The evaluation points, the model inputs at which `z` is read.
- The rows of linear constraints on the change `Δz` that a solver reads, from
  `weight_space.inverse_compiler.data_structure.output_constraint_rows`. An affine
  requirement gives the same rows at every point and they are equivalent to it. A
  convex requirement gives a cut at the current outputs, a linearisation that
  contains the feasible set and is therefore necessary for it.
- The violation, the amount by which given outputs fail the requirement.

The problem class follows from the forms together with the joint degree of the
outputs in the decision slots, which `weight_space.algebra.joint_slot_degree`
derives, and `solver_class_of` states it. Rows of several requirements are
stacked to form their conjunction, and
`output_constraint_rows.conjunction_implication` gives the implication of the
stack.

The note is `obsidian/06-practice/research/Compositional Inverse Compiler.md`.
'''
import math
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum

import torch

import weight_space.inverse_compiler.data_structure.inverse_problem as inverse_problem
import weight_space.inverse_compiler.data_structure.output_constraint_rows as output_constraint_rows

Rows = output_constraint_rows.ConstraintRows
Sense = output_constraint_rows.ConstraintSense
Implication = output_constraint_rows.Implication
type PointOutputs = tuple[torch.Tensor, ...]


class OutputConstraintForm(Enum):
    AFFINE_EQUALITY = 'finitely many affine equalities in the outputs'
    AFFINE_INEQUALITY = 'finitely many affine inequalities in the outputs'
    CONVEX_INEQUALITY = 'finitely many convex inequalities in the outputs'
    DOMAIN_AFFINE_EQUALITY = 'an affine equality at every input of a domain'


class SolverClass(Enum):
    LEAST_NORM_LINEAR_SYSTEM = ('the least-norm solution of a linear system, solved in '
                                'the dual normal matrix')
    STRICTLY_CONVEX_QUADRATIC_PROGRAM = ('a quadratic program with a strictly convex '
                                         'objective and affine constraints')
    CONVEX_PROGRAM_BY_CUTTING_PLANES = ('a convex program, solved as a sequence of '
                                        'quadratic programs on cuts that contain the '
                                        'feasible set')
    KEY_ORTHOGONAL_PROJECTION = ('a projection of each slot off the keys of the '
                                 'domain, which the pullback rule makes exact')
    LOCAL_SEQUENTIAL_QUADRATIC_PROGRAMS = ('a sequence of quadratic programs on '
                                           'linearised constraints, with a local '
                                           'guarantee only')


@dataclass(frozen=True)
class RequirementForm:
    form: OutputConstraintForm
    statement: str


@dataclass(frozen=True)
class RequirementRule:
    '''`rows(requirement, original, current)` states the rows in the change of the
    outputs from `original`, with indices into the concatenation of the
    flattened outputs at the points of the requirement. `current` is where a
    cut is taken. `violation` is zero when the requirement holds at `current`.'''
    form: Callable[[object], RequirementForm]
    points: Callable[[object], tuple[inverse_problem.ModelInputs, ...]]
    rows: Callable[[object, PointOutputs, PointOutputs], tuple[Rows, ...]]
    violation: Callable[[object, PointOutputs, PointOutputs], float]
    is_cut: bool = False


REQUIREMENT_RULES: dict[type, RequirementRule] = {}


class NoRequirementFormRule(Exception):
    '''A requirement class that no registered rule describes.'''


def register_requirement_rule(requirement_type: type,
                              rule: RequirementRule) -> RequirementRule:
    REQUIREMENT_RULES[requirement_type] = rule
    return rule


def rule_of(requirement: object) -> RequirementRule:
    rule = REQUIREMENT_RULES.get(type(requirement))
    if rule is None:
        raise NoRequirementFormRule(
            f'no requirement form rule for {type(requirement).__qualname__}')
    return rule


def form_of(requirement: object) -> RequirementForm:
    return rule_of(requirement).form(requirement)


def solver_class_of(forms: tuple[OutputConstraintForm, ...],
                    is_jointly_affine: bool) -> SolverClass:
    '''The class of the conjunction of requirements of the given forms. A convex
    constraint on outputs affine in the slots is convex in the slots, and the
    same constraint on nonlinear outputs is in general not, so a nonlinear
    output makes every conjunction local.'''
    if not is_jointly_affine:
        return SolverClass.LOCAL_SEQUENTIAL_QUADRATIC_PROGRAMS
    if OutputConstraintForm.CONVEX_INEQUALITY in forms:
        return SolverClass.CONVEX_PROGRAM_BY_CUTTING_PLANES
    if OutputConstraintForm.AFFINE_INEQUALITY in forms:
        return SolverClass.STRICTLY_CONVEX_QUADRATIC_PROGRAM
    if forms and all(form is OutputConstraintForm.DOMAIN_AFFINE_EQUALITY for form in forms):
        return SolverClass.KEY_ORTHOGONAL_PROJECTION
    return SolverClass.LEAST_NORM_LINEAR_SYSTEM


def offsets_of(outputs: PointOutputs) -> list[int]:
    starts = [0]
    for output in outputs:
        starts.append(starts[-1] + output.numel())
    return starts


def flat(outputs: PointOutputs) -> torch.Tensor:
    return torch.cat([output.reshape(-1) for output in outputs])


def every_entry_rows(outputs: PointOutputs, bounds: torch.Tensor,
                     label: str) -> tuple[Rows, ...]:
    return (output_constraint_rows.entry_rows(
        torch.arange(bounds.numel()), bounds, Sense.EQUAL, Implication.EQUIVALENT, label),)


def largest_gap(values: torch.Tensor) -> float:
    return float(values.abs().max()) if values.numel() else 0.0


def exact_rows(requirement: inverse_problem.ExactOutputEquality, original: PointOutputs,
               current: PointOutputs) -> tuple[Rows, ...]:
    return every_entry_rows(original, flat(requirement.targets) - flat(original),
                            'exact output equality')


register_requirement_rule(inverse_problem.ExactOutputEquality, RequirementRule(
    form=lambda requirement: RequirementForm(
        OutputConstraintForm.AFFINE_EQUALITY,
        f'z(x) = t at {len(requirement.inputs)} inputs'),
    points=lambda requirement: requirement.inputs,
    rows=exact_rows,
    violation=lambda requirement, original, current: largest_gap(
        flat(requirement.targets) - flat(current))))


def selected_indices(requirement: inverse_problem.PartialOutputConstraint,
                     outputs: PointOutputs) -> torch.Tensor:
    starts = offsets_of(outputs)
    return torch.cat([entries.reshape(-1) + start
                      for entries, start in zip(requirement.selected_entries, starts)])


def partial_rows(requirement: inverse_problem.PartialOutputConstraint,
                 original: PointOutputs, current: PointOutputs) -> tuple[Rows, ...]:
    indices = selected_indices(requirement, original)
    return (output_constraint_rows.entry_rows(
        indices, flat(requirement.targets) - flat(original)[indices], Sense.EQUAL,
        Implication.EQUIVALENT, 'partial output constraint'),)


register_requirement_rule(inverse_problem.PartialOutputConstraint, RequirementRule(
    form=lambda requirement: RequirementForm(
        OutputConstraintForm.AFFINE_EQUALITY,
        f'S z(x) = t for a selection S at {len(requirement.inputs)} inputs'),
    points=lambda requirement: requirement.inputs,
    rows=partial_rows,
    violation=lambda requirement, original, current: largest_gap(
        flat(requirement.targets) - flat(current)[selected_indices(requirement, current)])))


def margin_pairs(requirement: inverse_problem.RankingMargin,
                 outputs: PointOutputs) -> tuple[torch.Tensor, torch.Tensor]:
    '''The flat indices of the preferred and of the competing entry of every
    pair, in the stacked outputs of the requirement.'''
    starts = offsets_of(outputs)
    preferred, competing = [], []
    for start, entry, competitors in zip(starts, requirement.preferred_entries,
                                         requirement.competing_entries):
        competitors = competitors.reshape(-1)
        competitors = competitors[competitors != entry]
        preferred.append(torch.full_like(competitors, entry + start))
        competing.append(competitors + start)
    return torch.cat(preferred), torch.cat(competing)


def margin_rows(requirement: inverse_problem.RankingMargin, original: PointOutputs,
                current: PointOutputs) -> tuple[Rows, ...]:
    preferred, competing = margin_pairs(requirement, original)
    values = flat(original)
    return (Rows(
        indices=torch.stack([preferred, competing], dim=1),
        coefficients=torch.tensor([1.0, -1.0], dtype=values.dtype).expand(
            preferred.numel(), 2).contiguous(),
        bounds=requirement.margin - (values[preferred] - values[competing]),
        sense=Sense.AT_LEAST, implication=Implication.EQUIVALENT,
        label='ranking margin'),)


def margin_violation(requirement: inverse_problem.RankingMargin, original: PointOutputs,
                     current: PointOutputs) -> float:
    preferred, competing = margin_pairs(requirement, current)
    values = flat(current)
    gaps = requirement.margin - (values[preferred] - values[competing])
    return float(gaps.clamp(min=0.0).max()) if gaps.numel() else 0.0


register_requirement_rule(inverse_problem.RankingMargin, RequirementRule(
    form=lambda requirement: RequirementForm(
        OutputConstraintForm.AFFINE_INEQUALITY,
        f'z_a(x) - z_b(x) >= {requirement.margin} for each competitor b'),
    points=lambda requirement: requirement.inputs,
    rows=margin_rows,
    violation=margin_violation))


@dataclass(frozen=True)
class ConvexOutputFunction:
    '''`value(z)` and `gradient(z)` of a convex function of the flattened output
    at one point.'''
    value: Callable[[torch.Tensor], float]
    gradient: Callable[[torch.Tensor], torch.Tensor]


def negative_log_probability(entry: int) -> ConvexOutputFunction:
    '''`logsumexp(z) - z_a`, whose gradient is `softmax(z) - e_a`.'''
    def gradient(values: torch.Tensor) -> torch.Tensor:
        result = torch.softmax(values, dim=0)
        result[entry] -= 1.0
        return result
    return ConvexOutputFunction(
        value=lambda values: float(torch.logsumexp(values, dim=0) - values[entry]),
        gradient=gradient)


def divergence_from(reference: torch.Tensor) -> ConvexOutputFunction:
    '''`KL(p ‖ softmax(z)) = Σ p log p - p·z + logsumexp(z)`, for a distribution `p`
    summing to one, whose gradient is `softmax(z) - p`.'''
    reference = reference.reshape(-1)
    negative_entropy = float(torch.special.xlogy(reference, reference).sum())
    return ConvexOutputFunction(
        value=lambda values: (negative_entropy - float(reference @ values)
                              + float(torch.logsumexp(values, dim=0))),
        gradient=lambda values: torch.softmax(values, dim=0) - reference)


def convex_cut_rows(functions: tuple[ConvexOutputFunction, ...], largest_values: float,
                    original: PointOutputs, current: PointOutputs,
                    label: str) -> tuple[Rows, ...]:
    '''The cut `f(z_c) + g·(z - z_c) <= c` of each violated `f(z) <= c` at the
    current outputs `z_c`, written in `Δz = z - z_o` as `-g·Δz >= f(z_c) - c -
    g·(z_c - z_o)`. A convex function lies above its tangent, so every cut
    contains the feasible set.'''
    starts = offsets_of(original)
    indices, coefficients, bounds = [], [], []
    for function, start, before, now in zip(functions, starts, original, current):
        before, now = before.reshape(-1), now.reshape(-1)
        value = function.value(now)
        if value <= largest_values:
            continue
        gradient = function.gradient(now)
        indices.append(torch.arange(now.numel()) + start)
        coefficients.append(-gradient)
        bounds.append(value - largest_values - float(gradient @ (now - before)))
    if not bounds:
        return ()
    return (Rows(indices=torch.stack(indices), coefficients=torch.stack(coefficients),
                 bounds=torch.tensor(bounds, dtype=original[0].dtype), sense=Sense.AT_LEAST,
                 implication=Implication.NECESSARY, label=label),)


def convex_violation(functions: tuple[ConvexOutputFunction, ...], largest_value: float,
                     current: PointOutputs) -> float:
    return max((max(function.value(now.reshape(-1)) - largest_value, 0.0)
                for function, now in zip(functions, current)), default=0.0)


def probability_functions(
        requirement: inverse_problem.ProbabilityBound) -> tuple[ConvexOutputFunction, ...]:
    return tuple(negative_log_probability(entry) for entry in requirement.entries)


register_requirement_rule(inverse_problem.ProbabilityBound, RequirementRule(
    form=lambda requirement: RequirementForm(
        OutputConstraintForm.CONVEX_INEQUALITY,
        f'logsumexp(z(x)) - z_a(x) <= -log {requirement.lowest_probability}, whose left '
        f'side is convex in z'),
    points=lambda requirement: requirement.inputs,
    rows=lambda requirement, original, current: convex_cut_rows(
        probability_functions(requirement), -math.log(requirement.lowest_probability),
        original, current, 'probability bound cut'),
    violation=lambda requirement, original, current: convex_violation(
        probability_functions(requirement), -math.log(requirement.lowest_probability),
        current),
    is_cut=True))


def divergence_functions(
        requirement: inverse_problem.DistributionalSimilarity
) -> tuple[ConvexOutputFunction, ...]:
    return tuple(divergence_from(reference)
                 for reference in requirement.reference_distributions)


register_requirement_rule(inverse_problem.DistributionalSimilarity, RequirementRule(
    form=lambda requirement: RequirementForm(
        OutputConstraintForm.CONVEX_INEQUALITY,
        f'logsumexp(z(x)) - p·z(x) - H(p) <= {requirement.largest_divergence}, whose left '
        f'side is convex in z'),
    points=lambda requirement: requirement.inputs,
    rows=lambda requirement, original, current: convex_cut_rows(
        divergence_functions(requirement), requirement.largest_divergence, original,
        current, 'divergence bound cut'),
    violation=lambda requirement, original, current: convex_violation(
        divergence_functions(requirement), requirement.largest_divergence, current),
    is_cut=True))


def output_action_matrix(requirement: inverse_problem.Equivariance,
                         output: torch.Tensor) -> torch.Tensor:
    '''`ρ(g)` as a matrix on the flattened output, read by applying the output
    action to each basis vector. The action is assumed linear.'''
    basis = torch.eye(output.numel(), dtype=output.dtype)
    return torch.stack([requirement.output_action(row.reshape(output.shape)).reshape(-1)
                        for row in basis], dim=1)


def equivariance_points(
        requirement: inverse_problem.Equivariance) -> tuple[inverse_problem.ModelInputs, ...]:
    return (*requirement.inputs,
            *(requirement.input_action(model_inputs) for model_inputs in requirement.inputs))


def equivariance_rows(requirement: inverse_problem.Equivariance, original: PointOutputs,
                      current: PointOutputs) -> tuple[Rows, ...]:
    '''`Δz(g x) - ρ Δz(x) = -(z_o(g x) - ρ z_o(x))` at every entry, each row
    reading one entry at `g x` and every entry at `x`.'''
    count = len(requirement.inputs)
    starts = offsets_of(original)
    indices, coefficients, bounds = [], [], []
    for index in range(count):
        before, acted = original[index], original[count + index]
        action = output_action_matrix(requirement, before)
        width = before.numel()
        for entry in range(width):
            indices.append(torch.cat([torch.tensor([starts[count + index] + entry]),
                                      torch.arange(width) + starts[index]]))
            coefficients.append(torch.cat([torch.ones(1, dtype=before.dtype),
                                           -action[entry]]))
        bounds.append(-(acted.reshape(-1) - action @ before.reshape(-1)))
    return (Rows(indices=torch.stack(indices), coefficients=torch.stack(coefficients),
                 bounds=torch.cat(bounds), sense=Sense.EQUAL,
                 implication=Implication.EQUIVALENT, label='equivariance'),)


def equivariance_violation(requirement: inverse_problem.Equivariance,
                           original: PointOutputs, current: PointOutputs) -> float:
    count = len(requirement.inputs)
    return max((float((current[count + index].reshape(-1)
                       - requirement.output_action(current[index]).reshape(-1)).abs().max())
                for index in range(count)), default=0.0)


register_requirement_rule(inverse_problem.Equivariance, RequirementRule(
    form=lambda requirement: RequirementForm(
        OutputConstraintForm.AFFINE_EQUALITY,
        f'z(g x) - ρ(g) z(x) = 0 at {len(requirement.inputs)} inputs, for a linear ρ'),
    points=equivariance_points,
    rows=equivariance_rows,
    violation=equivariance_violation))


register_requirement_rule(inverse_problem.PreservationOnSamples, RequirementRule(
    form=lambda requirement: RequirementForm(
        OutputConstraintForm.AFFINE_EQUALITY,
        f'z(x) = z_θ(x) at {len(requirement.inputs)} inputs'),
    points=lambda requirement: requirement.inputs,
    rows=lambda requirement, original, current: every_entry_rows(
        original, torch.zeros_like(flat(original)), 'preservation over samples'),
    violation=lambda requirement, original, current: largest_gap(
        flat(current) - flat(original))))


WITNESS_SEED = 0


def domain_witnesses(
        requirement: inverse_problem.PreservationOnDomain) -> tuple[inverse_problem.ModelInputs, ...]:
    return requirement.witnesses(torch.Generator().manual_seed(WITNESS_SEED))


register_requirement_rule(inverse_problem.PreservationOnDomain, RequirementRule(
    form=lambda requirement: RequirementForm(
        OutputConstraintForm.DOMAIN_AFFINE_EQUALITY,
        f'z(x) = z_θ(x) for every x with rows in a subspace of dimension '
        f'{requirement.domain_basis.shape[0]}'),
    points=domain_witnesses,
    rows=lambda requirement, original, current: (output_constraint_rows.entry_rows(
        torch.arange(flat(original).numel()), torch.zeros_like(flat(original)),
        Sense.EQUAL, Implication.NECESSARY, 'preservation at domain witnesses'),),
    violation=lambda requirement, original, current: largest_gap(
        flat(current) - flat(original))))
