'''How the result of each operator depends on its operands, one rule per operator.

Written by Claude Opus 5.5, effort 10.

A rule receives the `Broadcasted` and, for each operand position in the order of
its input weaves, the `WireDependence` of the wire at that position on one
parameter slot. It returns the dependence of the result on the same slot.
`weight_space.algebra.affine_slots.classify_slots` applies the rules from the
inputs of a model to the target wire.

The rules are built from three combinations. An operator that is jointly linear
in its operands, such as an addition or a view, gives an affine result when
every dependent operand is affine. An operator that is linear in each operand
separately, such as a contraction, gives an affine result when exactly one
operand depends on the slot and that operand is affine, because two dependent
operands multiply. Any other operator gives a nonaffine result as soon as one
operand depends on the slot.

`obsidian/06-practice/research/weight-space-programming.md` states the question
the classification answers.
'''
from __future__ import annotations
from collections.abc import Callable
from enum import Enum

import data_structure.Category as cat
import data_structure.Numeric as nm
import data_structure.Operators as ops
import solver.algebra.differentiate_numeric as differentiate_numeric


class WireDependence(Enum):
    CONSTANT = 'constant'
    AFFINE = 'affine'
    NONAFFINE = 'nonaffine'


type OperandRule = Callable[
    [cat.Broadcasted, tuple[WireDependence, ...]], WireDependence]

OPERAND_RULES: dict[type[cat.Operator], OperandRule] = {}


class NoOperandLinearityRule(Exception):
    '''An operator class that no registered rule describes.'''


def register_operand_rule(
    *operator_types: type[cat.Operator],
) -> Callable[[OperandRule], OperandRule]:
    def decorate(rule: OperandRule) -> OperandRule:
        for operator_type in operator_types:
            OPERAND_RULES[operator_type] = rule
        return rule
    return decorate


def operand_rule_for(target: cat.Broadcasted) -> OperandRule:
    '''The rule of the most specific registered class, so `ops.Arithmetic` and
    `ops.View` take their own rules before the rule of `ops.Elementwise`.'''
    for operator_type in type(target.operator).__mro__:
        if operator_type in OPERAND_RULES:
            return OPERAND_RULES[operator_type]
    raise NoOperandLinearityRule(
        f'no operand linearity rule for {type(target.operator).__qualname__}')


def jointly_linear(dependences: tuple[WireDependence, ...]) -> WireDependence:
    if WireDependence.NONAFFINE in dependences:
        return WireDependence.NONAFFINE
    if WireDependence.AFFINE in dependences:
        return WireDependence.AFFINE
    return WireDependence.CONSTANT


def linear_in_each_operand(
    dependences: tuple[WireDependence, ...],
) -> WireDependence:
    dependent = [d for d in dependences if d is not WireDependence.CONSTANT]
    if not dependent:
        return WireDependence.CONSTANT
    if dependent == [WireDependence.AFFINE]:
        return WireDependence.AFFINE
    return WireDependence.NONAFFINE


def nonlinear(dependences: tuple[WireDependence, ...]) -> WireDependence:
    if all(d is WireDependence.CONSTANT for d in dependences):
        return WireDependence.CONSTANT
    return WireDependence.NONAFFINE


def is_affine_formula(formula: nm.Numeric) -> bool:
    '''True when the derivative of `formula` with respect to its free input no
    longer mentions the free input.'''
    return not nm.contains_free_input(differentiate_numeric.differentiate(formula))


@register_operand_rule(ops.Einops)
def contraction_rule(
    target: cat.Broadcasted, dependences: tuple[WireDependence, ...],
) -> WireDependence:
    return linear_in_each_operand(dependences)


@register_operand_rule(ops.Linear)
def linear_rule(
    target: cat.Broadcasted, dependences: tuple[WireDependence, ...],
) -> WireDependence:
    '''A grabbed `Linear` with a bias reads `(W, b, x)`, and its result is the
    product of the first and last operands plus the second. A `Natural` operand
    selects a weight, and a selection that depends on the slot is nonaffine.'''
    selection_depends = any(
        isinstance(weave.target().datatype, cat.Natural)
        and dependence is not WireDependence.CONSTANT
        for weave, dependence in zip(target.input_weaves, dependences))
    if selection_depends:
        return WireDependence.NONAFFINE
    if target.operator.bias and len(dependences) == 3:
        weight, bias, operand = dependences
        return jointly_linear(
            (linear_in_each_operand((weight, operand)), bias))
    return linear_in_each_operand(dependences)


@register_operand_rule(ops.AdditionOp, ops.View)
def additive_rule(
    target: cat.Broadcasted, dependences: tuple[WireDependence, ...],
) -> WireDependence:
    return jointly_linear(dependences)


@register_operand_rule(ops.Arithmetic)
def arithmetic_rule(
    target: cat.Broadcasted, dependences: tuple[WireDependence, ...],
) -> WireDependence:
    if is_affine_formula(target.operator.formula):
        return jointly_linear(dependences)
    return nonlinear(dependences)


@register_operand_rule(
    ops.Elementwise, ops.SoftMax, ops.Normalize, ops.LayerNorm, ops.L1Norm,
    ops.L2Norm, ops.Maximum)
def nonlinear_rule(
    target: cat.Broadcasted, dependences: tuple[WireDependence, ...],
) -> WireDependence:
    return nonlinear(dependences)
