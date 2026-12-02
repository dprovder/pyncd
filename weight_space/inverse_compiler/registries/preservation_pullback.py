# Claude Opus 5.5, effort 10.
'''How a requirement to keep the result of the operation that reads a decision slot
is pulled back to a constraint on the change of that slot, one rule per operator.

A rule receives the operation reading the slot, the operand position of the slot,
and the degree of every operand in that slot alone. It returns the
constraint on the change of the slot under which the result of the operation is
unchanged at a given input, with the `Implication` relating that constraint to
the requirement that the model output is unchanged there. The rule for `Linear`
is the one the experiments of 2026-12-02 used. A weight read at operand 0 against
a key that the slot does not reach changes the result by `k ΔW` alone, so
`ΔW` orthogonal to the key keeps the result, and every value computed from it, to
every order.

The note is `obsidian/06-practice/research/Compositional Inverse Compiler.md`.
'''
from collections.abc import Callable
from dataclasses import dataclass

import data_structure.Category as cat
import data_structure.Operators as ops
import weight_space.inverse_compiler.data_structure.solution_program as solution_program
import weight_space.registries.operand_degree as operand_degree


@dataclass(frozen=True)
class KeyOrthogonality:
    '''The change of the slot is orthogonal to the operand at `key_position` at
    every protected row. `implication` relates that constraint to keeping the
    model output, and `statement` gives the argument.'''
    key_position: int
    implication: solution_program.Implication
    statement: str


class NoPullbackRule(Exception):
    '''An operator, or an operand position of it, that no pullback rule covers.'''


type PullbackRule = Callable[
    [cat.Broadcasted, int, tuple[operand_degree.WireDegree, ...]], KeyOrthogonality]

PULLBACK_RULES: dict[type[cat.Operator], PullbackRule] = {}


def register_pullback_rule(
        *operator_types: type[cat.Operator]) -> Callable[[PullbackRule], PullbackRule]:
    def decorate(rule: PullbackRule) -> PullbackRule:
        for operator_type in operator_types:
            PULLBACK_RULES[operator_type] = rule
        return rule
    return decorate


def pullback_rule_for(target: cat.Broadcasted) -> PullbackRule:
    for operator_type in type(target.operator).__mro__:
        if operator_type in PULLBACK_RULES:
            return PULLBACK_RULES[operator_type]
    raise NoPullbackRule(f'no pullback rule for {type(target.operator).__qualname__}')


@register_pullback_rule(ops.Linear)
def linear_pullback(target: cat.Broadcasted, slot_position: int,
                    degrees: tuple[operand_degree.WireDegree, ...]) -> KeyOrthogonality:
    if slot_position != 0:
        raise NoPullbackRule(
            f'Linear reads the slot at operand {slot_position}, where the rule covers '
            f'the weight at operand 0')
    if target.operator.bias:
        raise NoPullbackRule(
            'Linear with a bias, whose key would carry a constant 1 beside the '
            'activation')
    if len(degrees) != 2 or degrees[1] != operand_degree.CONSTANT:
        raise NoPullbackRule(
            f'Linear whose key has degree {degrees[1:]} in the slot it reads, where '
            f'the rule needs a key that the slot does not reach')
    return KeyOrthogonality(
        key_position=1,
        implication=solution_program.Implication.SUFFICIENT,
        statement=('the result is W k(x) with k independent of W, so '
                   'ΔW k(x) = 0 at every row of a protected input keeps the result and '
                   'every value computed from it, to every order; the converse fails '
                   'when a later operation maps a change of the result to zero'))
