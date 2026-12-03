# Claude Opus 5.5, effort 10.
'''How the polynomial degree of each operator's result in a set of slots follows
from the degrees of its operands, one rule per operator.

A wire's dependence on a set of parameter slots, with the inputs and every other
slot held fixed, is either a polynomial in the entries of the slots or not. A
polynomial is recorded by the set of its monomials, and a monomial by the degree
of each slot that occurs in it. `PolynomialDegree` carries that set, and
`NonlinearDependence` stands for a wire that is no polynomial in the slots. A
rule receives the `Broadcasted` and the degree of each operand, in the order of
its input weaves, and returns the degree of the result.
`weight_space.algebra.joint_slot_degree` applies the rules from the inputs of a
model to a target wire.

The monomial set over-approximates the polynomial, because two monomials may
cancel in the arithmetic, so a degree found here is an upper bound.

The rules are built from three combinations. An operator that is jointly linear
in its operands, such as an addition or a view, takes the union of the operand
monomials. An operator that is linear in each operand separately, such as a
contraction, takes every product of one monomial from each operand, which adds
the degrees. Any other operator gives a nonlinear result as soon as one operand
depends on a slot of the set. An `Arithmetic` whose formula is a polynomial of
degree `d` in its input raises the operand to each power up to `d`.

`obsidian/06-practice/research/weight-space-programming.md` states the question.
'''
from __future__ import annotations
import itertools
from collections.abc import Callable, Iterable
from dataclasses import dataclass

import data_structure.Category as cat
import data_structure.Numeric as nm
import data_structure.Operators as ops
import solver.algebra.differentiate_numeric as differentiate_numeric

HIGHEST_FORMULA_DEGREE_TESTED = 4

type Monomial = tuple[tuple[str, int], ...]


@dataclass(frozen=True)
class PolynomialDegree:
    '''The monomials of a polynomial in the slots, each a tuple of
    `(slot name, degree)` sorted by name. The empty monomial is the constant.'''
    monomials: frozenset[Monomial]

    def depends_on_slots(self) -> bool:
        return any(self.monomials)

    def degree_of_slot(self, slot: str) -> int:
        return max((dict(monomial).get(slot, 0) for monomial in self.monomials),
                   default=0)

    def total_degree(self) -> int:
        return max((sum(degree for _, degree in monomial)
                    for monomial in self.monomials), default=0)


@dataclass(frozen=True)
class NonlinearDependence:
    '''A wire that is no polynomial in the slots of the set.'''


type WireDegree = PolynomialDegree | NonlinearDependence

CONSTANT = PolynomialDegree(monomials=frozenset({()}))
NONLINEAR = NonlinearDependence()


def slot_monomial(slot: str) -> PolynomialDegree:
    return PolynomialDegree(monomials=frozenset({((slot, 1),)}))


type OperandDegreeRule = Callable[
    [cat.Broadcasted, tuple[WireDegree, ...]], WireDegree]

OPERAND_DEGREE_RULES: dict[type[cat.Operator], OperandDegreeRule] = {}


class NoOperandDegreeRule(Exception):
    '''An operator class that no registered degree rule describes.'''


def register_operand_degree_rule(
    *operator_types: type[cat.Operator],
) -> Callable[[OperandDegreeRule], OperandDegreeRule]:
    def decorate(rule: OperandDegreeRule) -> OperandDegreeRule:
        for operator_type in operator_types:
            OPERAND_DEGREE_RULES[operator_type] = rule
        return rule
    return decorate


def operand_degree_rule_for(target: cat.Broadcasted) -> OperandDegreeRule:
    '''The rule of the most specific registered class, so `ops.Arithmetic` and
    `ops.View` take their own rules before the rule of `ops.Elementwise`.'''
    for operator_type in type(target.operator).__mro__:
        if operator_type in OPERAND_DEGREE_RULES:
            return OPERAND_DEGREE_RULES[operator_type]
    raise NoOperandDegreeRule(
        f'no operand degree rule for {type(target.operator).__qualname__}')


def multiplied_monomials(left: Monomial, right: Monomial) -> Monomial:
    degrees = dict(left)
    for slot, degree in right:
        degrees[slot] = degrees.get(slot, 0) + degree
    return tuple(sorted(degrees.items()))


def jointly_linear(degrees: Iterable[WireDegree]) -> WireDegree:
    degrees = tuple(degrees)
    if any(isinstance(degree, NonlinearDependence) for degree in degrees):
        return NONLINEAR
    return PolynomialDegree(monomials=frozenset().union(
        *(degree.monomials for degree in degrees)) or CONSTANT.monomials)


def linear_in_each_operand(degrees: Iterable[WireDegree]) -> WireDegree:
    degrees = tuple(degrees)
    if any(isinstance(degree, NonlinearDependence) for degree in degrees):
        return NONLINEAR
    products = {()}
    for degree in degrees:
        products = {multiplied_monomials(product, monomial)
                    for product, monomial in itertools.product(products,
                                                               degree.monomials)}
    return PolynomialDegree(monomials=frozenset(products))


def nonlinear(degrees: Iterable[WireDegree]) -> WireDegree:
    if all(degree == CONSTANT for degree in degrees):
        return CONSTANT
    return NONLINEAR


def formula_degree(formula: nm.Numeric) -> int | None:
    '''The degree of `formula` as a polynomial in its free input, or `None` when
    no derivative up to `HIGHEST_FORMULA_DEGREE_TESTED + 1` is free of it.'''
    derivative = formula
    for degree in range(HIGHEST_FORMULA_DEGREE_TESTED + 1):
        if not nm.contains_free_input(derivative):
            return degree
        derivative = differentiate_numeric.differentiate(derivative)
    return None


@register_operand_degree_rule(ops.Einops)
def contraction_degree_rule(
    target: cat.Broadcasted, degrees: tuple[WireDegree, ...],
) -> WireDegree:
    return linear_in_each_operand(degrees)


@register_operand_degree_rule(ops.Linear)
def linear_degree_rule(
    target: cat.Broadcasted, degrees: tuple[WireDegree, ...],
) -> WireDegree:
    '''A grabbed `Linear` with a bias reads `(W, b, x)`, and its result is the
    product of the first and last operands plus the second. A `Natural` operand
    that depends on a slot selects a weight, which is no polynomial.'''
    selection_depends = any(
        isinstance(weave.target().datatype, cat.Natural) and degree != CONSTANT
        for weave, degree in zip(target.input_weaves, degrees))
    if selection_depends:
        return NONLINEAR
    if target.operator.bias and len(degrees) == 3:
        weight, bias, operand = degrees
        return jointly_linear((linear_in_each_operand((weight, operand)), bias))
    return linear_in_each_operand(degrees)


@register_operand_degree_rule(ops.AdditionOp, ops.View)
def additive_degree_rule(
    target: cat.Broadcasted, degrees: tuple[WireDegree, ...],
) -> WireDegree:
    return jointly_linear(degrees)


@register_operand_degree_rule(ops.Arithmetic)
def arithmetic_degree_rule(
    target: cat.Broadcasted, degrees: tuple[WireDegree, ...],
) -> WireDegree:
    degree = formula_degree(target.operator.formula)
    if degree is None or len(degrees) != 1:
        return nonlinear(degrees)
    return jointly_linear(linear_in_each_operand(degrees * power)
                          for power in range(degree + 1))


@register_operand_degree_rule(
    ops.Elementwise, ops.SoftMax, ops.Normalize, ops.LayerNorm, ops.L1Norm,
    ops.L2Norm, ops.Maximum)
def nonlinear_degree_rule(
    target: cat.Broadcasted, degrees: tuple[WireDegree, ...],
) -> WireDegree:
    return nonlinear(degrees)
