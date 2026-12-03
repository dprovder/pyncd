# Claude Opus 5.5, effort 10.
'''How a requirement to keep the result of the operation that reads a decision slot
is pulled back to a constraint on the change of that slot, one rule per operator.

A rule receives the operation reading the slot, the operand position of the slot,
and the degree of every operand in that slot alone. It returns the
constraint on the change of the slot under which the result of the operation is
unchanged at a given input, with the `Implication` relating that constraint to
the requirement that the model output is unchanged there. A weight read against a
key that the slot does not reach changes the result by a term linear in the change
and in the key alone, so a change orthogonal to the key keeps the result, and every
value computed from it, to every order.

A key that depends on the slot is accepted too, with the same implication, and the
rule marks it with `key_reaches_slot`. The result of the read is still linear in
the slot when the key is held fixed. The constraint then holds only for the whole
reading of the slot: the change is orthogonal to the key of every read of the slot,
at every iteration and at every protected input, with every key computed by the
unedited model. Under that constraint induction over the order of the reads keeps
every key and every result. The first read's key is computed before any read of the
slot, so it is unchanged, and the change orthogonal to it leaves the first result
unchanged. Every value computed before the second read is then unchanged, so the
second key is unchanged, and so on to the output. The argument needs each key to be
computed before its read, so `slot_reading` refuses a read whose other operand is
the slot itself. It gives no first-order equivalence, because a change that moves a
key and compensates for it later keeps the output and is excluded. It gives no claim
of reachability, because the derivative of an edit output in the slot then runs
through the keys as well as through the results.

The rule also states, by operand position, which positions of the slot are
contracted against the key and which pass to the result unchanged. The change of
the result is then `K ΔW` with `ΔW` arranged as a matrix whose rows are the
contracted positions and whose columns are the passed positions, the Kronecker
factor `K ⊗ I`. `weight_space/inverse_compiler/registries/slot_derivative_structure.py`
computes `K` from the operands read at an input.

A rule that cannot be stated raises `NoPullbackRule`, whose `implication` is `None`
because a missing rule says nothing about the problem. A `Linear` with no operand
apart from its weight and bias is a parameter array, and `ParameterArrayReader`
tells the caller to pull back through the readers of its result instead.

The note is `obsidian/06-practice/research/Compositional Inverse Compiler.md`.
'''
from collections.abc import Callable
from dataclasses import dataclass

import advanced_axis_dynamics.algebra.move_reads_backwards as move_reads_backwards
import data_structure.Category as cat
import data_structure.Numeric as nm
import data_structure.Operators as ops
import term_utilities.term_utilities as tutil
import weight_space.inverse_compiler.data_structure.solution_program as solution_program
import weight_space.registries.operand_degree as operand_degree


@dataclass(frozen=True)
class KeyOrthogonality:
    '''The change of the slot is orthogonal to the operand at `key_position` at
    every protected row. `implication` relates that constraint to keeping the
    model output, and `statement` gives the argument.

    `key_positions` lists every operand the key is formed from. The slot's operand
    positions `slot_key_positions` are contracted against the key and
    `slot_free_positions` pass to the result. `key_is_unit` marks a bias, whose key
    is the number one at every row.'''
    key_position: int
    implication: solution_program.Implication
    statement: str
    key_positions: tuple[int, ...] = ()
    slot_key_positions: tuple[int, ...] = ()
    slot_free_positions: tuple[int, ...] = ()
    key_is_unit: bool = False
    key_reaches_slot: bool = False


class NoPullbackRule(Exception):
    '''An operator, or an operand position of it, that no pullback rule covers.
    `implication` is the relation of the reformulation found impossible to the
    original problem, and is `None` when no reformulation was attempted.'''

    def __init__(self, message: str,
                 implication: solution_program.Implication | None = None) -> None:
        super().__init__(message)
        self.implication = implication


class ParameterArrayReader(NoPullbackRule):
    '''The slot is read by a `Linear` with no operand apart from its weight and
    bias, whose result is the slot itself, plus the bias where it has one.'''


type PullbackRule = Callable[
    [cat.Broadcasted, int, tuple[operand_degree.WireDegree, ...]], KeyOrthogonality]

PULLBACK_RULES: dict[type[cat.Operator], PullbackRule] = {}

KEY_ORTHOGONAL_STATEMENT = (
    'the result is linear in the slot with a coefficient formed from operands '
    'the slot does not reach, so a change of the slot orthogonal to that coefficient '
    'at every row of a protected input keeps the result and every value computed '
    'from it, to every order; the converse fails when a later operation maps a '
    'change of the result to zero')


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


def tiled_positions(weave: cat.Weave) -> tuple[int, ...]:
    return tuple(position for position, entry in enumerate(weave._shape)
                 if isinstance(entry, cat.WeaveMode))


def target_positions(weave: cat.Weave) -> tuple[int, ...]:
    return tuple(position for position, entry in enumerate(weave._shape)
                 if not isinstance(entry, cat.WeaveMode))


def degree_positions_read(reindexing: cat.Morphism) -> frozenset[int]:
    '''The degree positions that some row of `reindexing` reads with a stride other
    than zero, so a window or a shifted read counts as reading its position.'''
    rows = move_reads_backwards.as_stride_morphism(reindexing)._cod_stride_shift
    return frozenset(position for _, strides, _ in rows
                     for position, stride in enumerate(strides)
                     if stride != nm.Integer(0))


KEY_REACHES_SLOT_STATEMENT = (
    'the key depends on the slot, and the result is linear in the slot with the key '
    'held fixed, so a change orthogonal to the key of every read of the slot, at every '
    'protected input and with every key computed by the unedited model, keeps each key '
    'and each result in turn by induction over the order of the reads; the restriction '
    'is not equivalent to keeping the output even to first order')


def operands_reach_slot(degrees: tuple[operand_degree.WireDegree, ...],
                        positions: tuple[int, ...]) -> bool:
    return any(degrees[position] != operand_degree.CONSTANT for position in positions)


def induction_clause(degrees: tuple[operand_degree.WireDegree, ...],
                     positions: tuple[int, ...]) -> str:
    '''The induction argument appended to a statement when an operand at
    `positions` depends on the slot, and nothing otherwise.'''
    return (f'; {KEY_REACHES_SLOT_STATEMENT}' if operands_reach_slot(degrees, positions)
            else '')


@register_pullback_rule(ops.Linear)
def linear_pullback(target: cat.Broadcasted, slot_position: int,
                    degrees: tuple[operand_degree.WireDegree, ...]) -> KeyOrthogonality:
    '''A grabbed `Linear` reads `(W, x)` or `(W, b, x)`. The weight's first positions
    are contracted against the target of `x` and the rest pass to the result. The
    key of the bias is one at every row.'''
    parameter_count = 2 if target.operator.bias else 1
    data_positions = tuple(range(parameter_count, len(target.input_weaves)))
    if not data_positions and slot_position < parameter_count:
        raise ParameterArrayReader('the slot is a parameter array read whole')
    if slot_position >= parameter_count:
        raise NoPullbackRule(
            f'Linear reads the slot at its data operand {slot_position}, where the rule '
            f'covers the weight and the bias')
    if any(isinstance(target.input_weaves[position].target().datatype, cat.Natural)
           for position in data_positions):
        raise NoPullbackRule('Linear with an index operand, which selects a slab of '
                             'the weight by a value the slot may reach')
    weight_weave = target.input_weaves[0]
    if tiled_positions(weight_weave) or len(data_positions) != 1:
        raise NoPullbackRule(
            'Linear whose weight is broadcast or which reads several data operands')
    reaches = operands_reach_slot(degrees, data_positions)
    if slot_position == 1:
        bias_positions = target_positions(target.input_weaves[1])
        return KeyOrthogonality(
            key_position=data_positions[0], implication=solution_program.Implication.SUFFICIENT,
            statement=('the bias adds the same change to every row of the result, so its '
                       'key is one at every row; ' + KEY_ORTHOGONAL_STATEMENT
                       + induction_clause(degrees, data_positions)),
            key_positions=(), slot_key_positions=(), slot_free_positions=bias_positions,
            key_is_unit=True, key_reaches_slot=reaches)
    contracted = len(target_positions(target.input_weaves[data_positions[0]]))
    weight_positions = target_positions(weight_weave)
    return KeyOrthogonality(
        key_position=data_positions[0], implication=solution_program.Implication.SUFFICIENT,
        statement=KEY_ORTHOGONAL_STATEMENT + induction_clause(degrees, data_positions),
        key_positions=data_positions, slot_key_positions=weight_positions[:contracted],
        slot_free_positions=weight_positions[contracted:], key_reaches_slot=reaches)


@register_pullback_rule(ops.Einops)
def contraction_pullback(target: cat.Broadcasted, slot_position: int,
                         degrees: tuple[operand_degree.WireDegree, ...]) -> KeyOrthogonality:
    '''A contraction is linear in each operand. The slot's target positions are its
    contraction groups and are contracted against the other operands. A tiled
    position of the slot reads a degree position, which passes to the result when no
    other operand reads it and is matched against the key, as a diagonal, when
    another does.'''
    key_positions = tuple(position for position in range(len(target.input_weaves))
                          if position != slot_position)
    if not key_positions:
        raise NoPullbackRule('a contraction of the slot with itself alone')
    reaches = operands_reach_slot(degrees, key_positions)
    slot_weave = target.input_weaves[slot_position]
    try:
        slot_mapping = tuple(tutil.get_mapping(target.reindexings[slot_position]))
    except (ValueError, KeyError) as error:
        raise NoPullbackRule(
            'Einops reads the slot through a reindexing that is no selection of degree '
            'positions') from error
    read_by_keys = frozenset().union(*(degree_positions_read(target.reindexings[position])
                                       for position in key_positions))
    tiled = tiled_positions(slot_weave)
    free = tuple(position for position, degree in zip(tiled, slot_mapping)
                 if degree not in read_by_keys)
    if len(set(slot_mapping)) != len(slot_mapping):
        raise NoPullbackRule('Einops reads one degree position at two positions of the slot')
    return KeyOrthogonality(
        key_position=key_positions[0], implication=solution_program.Implication.SUFFICIENT,
        statement=KEY_ORTHOGONAL_STATEMENT + induction_clause(degrees, key_positions),
        key_positions=key_positions,
        slot_key_positions=tuple(position for position in range(len(slot_weave._shape))
                                 if position not in free),
        slot_free_positions=free, key_reaches_slot=reaches)


@register_pullback_rule(ops.AdditionOp)
def addition_pullback(target: cat.Broadcasted, slot_position: int,
                      degrees: tuple[operand_degree.WireDegree, ...]) -> KeyOrthogonality:
    '''A sum adds the slot, read at its degree positions, to every row of the
    result, as a bias does, so its key is one at every row.'''
    others = tuple(position for position in range(len(target.input_weaves))
                   if position != slot_position)
    reaches = operands_reach_slot(degrees, others)
    slot_weave = target.input_weaves[slot_position]
    if target_positions(slot_weave):
        raise NoPullbackRule('AdditionOp with a target position on the slot')
    try:
        tutil.get_mapping(target.reindexings[slot_position])
    except (ValueError, KeyError) as error:
        raise NoPullbackRule(
            'AdditionOp reads the slot through a reindexing that is no selection of degree '
            'positions') from error
    return KeyOrthogonality(
        key_position=others[0] if others else slot_position,
        implication=solution_program.Implication.SUFFICIENT,
        statement=('the sum adds the slot to every row, so its key is one at every row; '
                   + KEY_ORTHOGONAL_STATEMENT + induction_clause(degrees, others)),
        key_positions=(), slot_key_positions=(),
        slot_free_positions=tiled_positions(slot_weave), key_is_unit=True,
        key_reaches_slot=reaches)
