# Claude Opus 5.5, effort 10.
'''The form of each kind of requirement as a constraint on the model outputs, one
rule per requirement class.

The form is stated in the outputs `z` and says nothing of the parameters. The
problem class follows from it together with the joint degree of the outputs in the
decision slots, which `weight_space.algebra.joint_slot_degree` derives. A convex
constraint on outputs that are affine in the decision slots is convex in those
slots, and the same constraint on outputs that are nonlinear in them is in general
not.

The note is `obsidian/06-practice/research/Compositional Inverse Compiler.md`.
'''
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum

import weight_space.inverse_compiler.data_structure.inverse_problem as inverse_problem


class OutputConstraintForm(Enum):
    AFFINE_EQUALITY = 'finitely many affine equalities in the outputs'
    AFFINE_INEQUALITY = 'finitely many affine inequalities in the outputs'
    CONVEX_INEQUALITY = 'finitely many convex inequalities in the outputs'
    DOMAIN_AFFINE_EQUALITY = 'an affine equality at every input of a domain'


@dataclass(frozen=True)
class RequirementForm:
    form: OutputConstraintForm
    statement: str


type FormRule = Callable[[object], RequirementForm]

REQUIREMENT_FORM_RULES: dict[type, FormRule] = {}


class NoRequirementFormRule(Exception):
    '''A requirement class that no registered form rule describes.'''


def register_requirement_form(*requirement_types: type) -> Callable[[FormRule], FormRule]:
    def decorate(rule: FormRule) -> FormRule:
        for requirement_type in requirement_types:
            REQUIREMENT_FORM_RULES[requirement_type] = rule
        return rule
    return decorate


def form_of(requirement: object) -> RequirementForm:
    rule = REQUIREMENT_FORM_RULES.get(type(requirement))
    if rule is None:
        raise NoRequirementFormRule(
            f'no requirement form rule for {type(requirement).__qualname__}')
    return rule(requirement)


@register_requirement_form(inverse_problem.ExactOutputEquality)
def exact_output_form(requirement: inverse_problem.ExactOutputEquality) -> RequirementForm:
    return RequirementForm(
        form=OutputConstraintForm.AFFINE_EQUALITY,
        statement=f'z(x) = t at {len(requirement.inputs)} inputs')


@register_requirement_form(inverse_problem.PartialOutputConstraint)
def partial_output_form(
        requirement: inverse_problem.PartialOutputConstraint) -> RequirementForm:
    return RequirementForm(
        form=OutputConstraintForm.AFFINE_EQUALITY,
        statement=f'S z(x) = t for a selection S at {len(requirement.inputs)} inputs')


@register_requirement_form(inverse_problem.RankingMargin)
def ranking_margin_form(requirement: inverse_problem.RankingMargin) -> RequirementForm:
    return RequirementForm(
        form=OutputConstraintForm.AFFINE_INEQUALITY,
        statement=f'z_a(x) - z_b(x) >= {requirement.margin} for each competitor b')


@register_requirement_form(inverse_problem.ProbabilityBound)
def probability_form(requirement: inverse_problem.ProbabilityBound) -> RequirementForm:
    return RequirementForm(
        form=OutputConstraintForm.CONVEX_INEQUALITY,
        statement=(f'logsumexp(z(x)) - z_a(x) <= -log {requirement.lowest_probability}, '
                   f'whose left side is convex in z'))


@register_requirement_form(inverse_problem.DistributionalSimilarity)
def divergence_form(
        requirement: inverse_problem.DistributionalSimilarity) -> RequirementForm:
    return RequirementForm(
        form=OutputConstraintForm.CONVEX_INEQUALITY,
        statement=(f'logsumexp(z(x)) - p·z(x) - H(p) <= {requirement.largest_divergence}, '
                   f'whose left side is convex in z'))


@register_requirement_form(inverse_problem.Equivariance)
def equivariance_form(requirement: inverse_problem.Equivariance) -> RequirementForm:
    return RequirementForm(
        form=OutputConstraintForm.AFFINE_EQUALITY,
        statement=f'z(g x) - ρ(g) z(x) = 0 at {len(requirement.inputs)} inputs')


@register_requirement_form(inverse_problem.PreservationOnSamples)
def sampled_preservation_form(
        requirement: inverse_problem.PreservationOnSamples) -> RequirementForm:
    return RequirementForm(
        form=OutputConstraintForm.AFFINE_EQUALITY,
        statement=f'z(x) = z_θ(x) at {len(requirement.inputs)} inputs')


@register_requirement_form(inverse_problem.PreservationOnDomain)
def domain_preservation_form(
        requirement: inverse_problem.PreservationOnDomain) -> RequirementForm:
    return RequirementForm(
        form=OutputConstraintForm.DOMAIN_AFFINE_EQUALITY,
        statement=(f'z(x) = z_θ(x) for every x with rows in a subspace of dimension '
                   f'{requirement.domain_basis.shape[0]}'))
