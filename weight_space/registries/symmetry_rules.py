# Claude Opus 5.5, effort 10.
'''How a transformation of one index of an operation passes through it, one rule per operator.

A rule receives the `Broadcasted`, its operands and result written in index
variables by `einops_simplification.index_shapes`, the position where a
transformation arrives, the kind of the transformation and its action there. It
returns every position of the operation that must carry the transformation for
the operation to stay correct, each with its action, or raises
`SymmetryRuleFails` with the reason.

A transformation is a map applied along one index of an array. Its action is
either the group element `g` or its inverse transpose `g^{-T}`. A contraction
over the index cancels `g` on one operand against `g^{-T}` on the other. An
operation that keeps the index in its result passes the transformation to the
result. A position the rule returns on an operand or on the result is visited
next by `weight_space.algebra.symmetry_derivation`.

The rules read the index variable at each position. Two positions of one
operation carry one transformation when they carry one variable, whatever axis
objects stand there, so the one `k` axis of the four attention projections is
four separate variables in the four `Linear`s.

`obsidian/06-practice/research/weight-space-programming.md` states the question.
'''
from __future__ import annotations
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum

import algebra.einops_simplification as einops_simplification
import data_structure.Category as cat
import data_structure.Numeric as nm
import data_structure.Operators as ops
import solver.algebra.differentiate_numeric as differentiate_numeric


class GroupKind(Enum):
    PERMUTATION = 'permutation'
    POSITIVE_SCALING = 'positive scaling'
    GENERAL_LINEAR = 'general linear'
    ORTHOGONAL = 'orthogonal'
    TRANSLATION = 'translation'


LINEAR_KINDS = (GroupKind.GENERAL_LINEAR, GroupKind.ORTHOGONAL,
                GroupKind.POSITIVE_SCALING, GroupKind.PERMUTATION)


class SlotAction(Enum):
    TRANSFORM = 'g'
    INVERSE_TRANSPOSE = 'g^{-T}'


class OccurrenceSide(Enum):
    OPERAND = 'operand'
    RESULT = 'result'


@dataclass(frozen=True)
class Occurrence:
    side: OccurrenceSide
    operand_index: int
    position: int


@dataclass(frozen=True)
class TransformedOccurrence:
    occurrence: Occurrence
    action: SlotAction


@dataclass(frozen=True)
class RuleOutcome:
    '''`index_must_be_degree` says that a transformation varying along another
    index passes only when that index is broadcast over, because the operation
    mixes the values along each index it does not broadcast over.'''
    transformed: tuple[TransformedOccurrence, ...]
    index_must_be_degree: bool


@dataclass(frozen=True)
class OperationIndices:
    operands: tuple[tuple[einops_simplification.IndexVariable, ...], ...]
    result: tuple[einops_simplification.IndexVariable, ...]

    @classmethod
    def of(cls, target: cat.Broadcasted) -> OperationIndices:
        operands, result, _ = einops_simplification.index_shapes(target)
        return cls(operands=operands, result=result)

    def variable_at(
        self, occurrence: Occurrence,
    ) -> einops_simplification.IndexVariable:
        shape = (self.result if occurrence.side is OccurrenceSide.RESULT
                 else self.operands[occurrence.operand_index])
        return shape[occurrence.position]

    def positions_in(
        self, side: OccurrenceSide, operand_index: int,
        variable: einops_simplification.IndexVariable,
    ) -> tuple[Occurrence, ...]:
        shape = (self.result if side is OccurrenceSide.RESULT
                 else self.operands[operand_index])
        return tuple(Occurrence(side, operand_index, position)
                     for position, entry in enumerate(shape) if entry == variable)

    def operand_occurrences(
        self, variable: einops_simplification.IndexVariable,
    ) -> tuple[tuple[Occurrence, ...], ...]:
        return tuple(self.positions_in(OccurrenceSide.OPERAND, i, variable)
                     for i in range(len(self.operands)))

    def result_occurrences(
        self, variable: einops_simplification.IndexVariable,
    ) -> tuple[Occurrence, ...]:
        return self.positions_in(OccurrenceSide.RESULT, 0, variable)


class SymmetryRuleFails(Exception):
    '''A transformation that the operation cannot pass on or cancel.'''


class NoSymmetryRule(SymmetryRuleFails):
    '''An operator class that no registered rule describes.'''


type SymmetryRule = Callable[
    [cat.Broadcasted, OperationIndices, Occurrence, GroupKind, SlotAction],
    RuleOutcome]

SYMMETRY_RULES: dict[type[cat.Operator], SymmetryRule] = {}


def register_symmetry_rule(
    *operator_types: type[cat.Operator],
) -> Callable[[SymmetryRule], SymmetryRule]:
    def decorate(rule: SymmetryRule) -> SymmetryRule:
        for operator_type in operator_types:
            SYMMETRY_RULES[operator_type] = rule
        return rule
    return decorate


def symmetry_rule_for(target: cat.Broadcasted) -> SymmetryRule:
    '''The rule of the most specific registered class, so `ops.ReLU` and
    `ops.Arithmetic` take their own rules before that of `ops.Elementwise`.'''
    for operator_type in type(target.operator).__mro__:
        if operator_type in SYMMETRY_RULES:
            return SYMMETRY_RULES[operator_type]
    raise NoSymmetryRule(
        f'no symmetry rule for {type(target.operator).__qualname__}')


def is_degree(variable: einops_simplification.IndexVariable) -> bool:
    return variable.label[0] == 'degree'


def inverse_transpose_of(action: SlotAction) -> SlotAction:
    return (SlotAction.INVERSE_TRANSPOSE if action is SlotAction.TRANSFORM
            else SlotAction.TRANSFORM)


def single_position_per_operand(
    occurrences: tuple[tuple[Occurrence, ...], ...],
    target: cat.Broadcasted,
) -> tuple[Occurrence, ...]:
    repeated = [o for o in occurrences if len(o) > 1]
    if repeated:
        raise SymmetryRuleFails(
            f'{operator_name(target)} reads one index at {len(repeated[0])} positions of '
            f'operand {repeated[0][0].operand_index}')
    return tuple(o[0] for o in occurrences if o)


def operator_name(target: cat.Broadcasted) -> str:
    return type(target.operator).__qualname__


def require_kind(kind: GroupKind, allowed: tuple[GroupKind, ...],
                 target: cat.Broadcasted, reason: str) -> None:
    if kind not in allowed:
        raise SymmetryRuleFails(f'{operator_name(target)}: the {kind.value} group {reason}')


def every_position_alike(
    occurrences: tuple[Occurrence, ...], action: SlotAction,
) -> tuple[TransformedOccurrence, ...]:
    return tuple(TransformedOccurrence(o, action) for o in occurrences)


def product_operand_indices(target: cat.Broadcasted) -> tuple[int, ...]:
    '''The operands multiplied together. A `Linear` with a bias reads
    `(W, b, x)` and adds the bias after the product of the other two.'''
    count = len(target.input_weaves)
    if isinstance(target.operator, ops.Linear) and target.operator.bias:
        return tuple(i for i in range(count) if i != 1)
    return tuple(range(count))


def bias_operand_indices(target: cat.Broadcasted) -> tuple[int, ...]:
    if isinstance(target.operator, ops.Linear) and target.operator.bias:
        return (1,)
    return ()


def translation_of_contraction_result(
    target: cat.Broadcasted, indices: OperationIndices, arrival: Occurrence,
) -> RuleOutcome:
    '''A constant added along a kept index is written into a bias carrying that
    index. With no bias, no operand of the product holds a constant along the
    index, and the constant cannot be produced from parameters.'''
    variable = indices.variable_at(arrival)
    bias_positions = [occurrence for i in bias_operand_indices(target)
                      for occurrence in indices.positions_in(
                          OccurrenceSide.OPERAND, i, variable)]
    if arrival.side is not OccurrenceSide.RESULT or not bias_positions:
        raise SymmetryRuleFails(
            f'{operator_name(target)} has no operand constant along the index '
            f'{variable.axis.uid._name.to_bodies()} to absorb a translation')
    return RuleOutcome(
        transformed=every_position_alike(
            (arrival, *bias_positions), SlotAction.TRANSFORM),
        index_must_be_degree=False)


@register_symmetry_rule(ops.Einops, ops.Linear)
def contraction_rule(
    target: cat.Broadcasted, indices: OperationIndices, arrival: Occurrence,
    kind: GroupKind, action: SlotAction,
) -> RuleOutcome:
    '''A kept index read by one factor of the product passes any linear map to
    the result. A kept index read by several factors passes only a
    permutation, because the factors multiply. A contracted index read by two
    factors cancels `g` on one against `g^{-T}` on the other.'''
    if ops.selects_weights(target):
        raise SymmetryRuleFails(f'{operator_name(target)} selects its weight by an index')
    if kind is GroupKind.TRANSLATION:
        return translation_of_contraction_result(target, indices, arrival)
    variable = indices.variable_at(arrival)
    occurrences = indices.operand_occurrences(variable)
    factors = single_position_per_operand(
        tuple(occurrences[i] for i in product_operand_indices(target)),
        target)
    biases = single_position_per_operand(
        tuple(occurrences[i] for i in bias_operand_indices(target)),
        target)
    kept = indices.result_occurrences(variable)
    if kept:
        if len(factors) > 1:
            require_kind(kind, (GroupKind.PERMUTATION,), target,
                         f'on an index kept by {len(factors)} factors')
        return RuleOutcome(
            transformed=every_position_alike((*factors, *biases, *kept), action),
            index_must_be_degree=False)
    if len(factors) != 2:
        raise SymmetryRuleFails(
            f'{operator_name(target)} contracts an index over {len(factors)} factors')
    arriving_factor = next(f for f in factors
                           if f.operand_index == arrival.operand_index)
    other_factor = next(f for f in factors
                        if f.operand_index != arrival.operand_index)
    return RuleOutcome(
        transformed=(TransformedOccurrence(arriving_factor, action),
                     TransformedOccurrence(other_factor,
                                           inverse_transpose_of(action))),
        index_must_be_degree=False)


def pointwise_outcome(
    target: cat.Broadcasted, indices: OperationIndices, arrival: Occurrence,
    action: SlotAction,
) -> RuleOutcome:
    variable = indices.variable_at(arrival)
    operands = single_position_per_operand(
        indices.operand_occurrences(variable), target)
    if len(operands) != len(indices.operands):
        raise SymmetryRuleFails(
            f'{operator_name(target)} broadcasts an operand along the transformed index')
    return RuleOutcome(
        transformed=every_position_alike(
            (*operands, *indices.result_occurrences(variable)), action),
        index_must_be_degree=True)


def pointwise_rule(allowed: tuple[GroupKind, ...], reason: str) -> SymmetryRule:
    def rule(target: cat.Broadcasted, indices: OperationIndices,
             arrival: Occurrence, kind: GroupKind,
             action: SlotAction) -> RuleOutcome:
        require_kind(kind, allowed, target, reason)
        return pointwise_outcome(target, indices, arrival, action)
    return rule


register_symmetry_rule(ops.Elementwise, ops.Dropout)(pointwise_rule(
    (GroupKind.PERMUTATION,),
    'does not commute with a nonlinear function applied to each value'))

register_symmetry_rule(ops.ReLU)(pointwise_rule(
    (GroupKind.PERMUTATION, GroupKind.POSITIVE_SCALING),
    'does not commute with ReLU, which commutes only with maps that keep the '
    'sign of every value'))


@register_symmetry_rule(ops.View)
def view_rule(
    target: cat.Broadcasted, indices: OperationIndices, arrival: Occurrence,
    kind: GroupKind, action: SlotAction,
) -> RuleOutcome:
    raise SymmetryRuleFails(f'{operator_name(target)} has no registered symmetry rule')


def is_homogeneous_linear(formula: nm.Numeric) -> bool:
    '''True when the formula is `c x` for a constant `c`: its derivative does
    not mention the input, and its value at zero is zero.'''
    derivative = differentiate_numeric.differentiate(formula)
    if nm.contains_free_input(derivative):
        return False
    return nm.Multiplication.template(derivative, nm.FreeInput()) == formula


@register_symmetry_rule(ops.Arithmetic)
def arithmetic_rule(
    target: cat.Broadcasted, indices: OperationIndices, arrival: Occurrence,
    kind: GroupKind, action: SlotAction,
) -> RuleOutcome:
    '''A formula `c x` commutes with every linear map and carries a translation
    to a translation. Any other formula commutes with a permutation alone.'''
    allowed = ((*LINEAR_KINDS, GroupKind.TRANSLATION)
               if is_homogeneous_linear(target.operator.formula)
               else (GroupKind.PERMUTATION,))
    require_kind(kind, allowed, target,
                 'does not commute with a formula that is not a constant multiple')
    return pointwise_outcome(target, indices, arrival, action)


@register_symmetry_rule(ops.AdditionOp)
def addition_rule(
    target: cat.Broadcasted, indices: OperationIndices, arrival: Occurrence,
    kind: GroupKind, action: SlotAction,
) -> RuleOutcome:
    '''A sum commutes with every linear map applied to all of its summands. A
    translation of one summand is a translation of the sum, and a translation
    of the sum names no summand to carry it.'''
    if kind is GroupKind.TRANSLATION:
        if arrival.side is OccurrenceSide.RESULT:
            raise SymmetryRuleFails(
                f'{operator_name(target)} does not say which summand carries a translation')
        variable = indices.variable_at(arrival)
        return RuleOutcome(
            transformed=every_position_alike(
                (arrival, *indices.result_occurrences(variable)), action),
            index_must_be_degree=True)
    return pointwise_outcome(target, indices, arrival, action)


@register_symmetry_rule(ops.SoftMax)
def softmax_rule(
    target: cat.Broadcasted, indices: OperationIndices, arrival: Occurrence,
    kind: GroupKind, action: SlotAction,
) -> RuleOutcome:
    '''A softmax commutes with a permutation of any index. A constant added
    along the normalised index is absorbed, so the result does not change.'''
    variable = indices.variable_at(arrival)
    if (kind is GroupKind.TRANSLATION and not is_degree(variable)
            and arrival.side is OccurrenceSide.OPERAND):
        return RuleOutcome(
            transformed=(TransformedOccurrence(arrival, action),),
            index_must_be_degree=True)
    require_kind(kind, (GroupKind.PERMUTATION,), target,
                 'does not commute with a softmax')
    return pointwise_outcome(target, indices, arrival, action)


@register_symmetry_rule(ops.Normalize)
def root_mean_square_rule(
    target: cat.Broadcasted, indices: OperationIndices, arrival: Occurrence,
    kind: GroupKind, action: SlotAction,
) -> RuleOutcome:
    '''An orthogonal map of the normalised index keeps the root mean square,
    so with no gain and no bias it commutes with the normalisation. A gain or
    a bias holds one number per position, and commutes only with a permutation
    applied to it as well, which `pointwise_outcome` writes onto the grabbed
    operand.'''
    variable = indices.variable_at(arrival)
    holds_learned_arrays = target.operator.gain or target.operator.bias
    allowed = ((GroupKind.PERMUTATION,)
               if is_degree(variable) or holds_learned_arrays
               else (GroupKind.ORTHOGONAL, GroupKind.PERMUTATION))
    require_kind(kind, allowed, target,
                 'does not commute with this normalisation')
    occurrences = single_position_per_operand(
        indices.operand_occurrences(variable), target)
    return RuleOutcome(
        transformed=every_position_alike(
            (*occurrences, *indices.result_occurrences(variable)), action),
        index_must_be_degree=True)


@register_symmetry_rule(ops.LayerNorm)
def layer_norm_rule(
    target: cat.Broadcasted, indices: OperationIndices, arrival: Occurrence,
    kind: GroupKind, action: SlotAction,
) -> RuleOutcome:
    '''A layer normalisation subtracts the mean, which an orthogonal map keeps
    only when it fixes the vector of ones, so only a permutation is registered.'''
    require_kind(kind, (GroupKind.PERMUTATION,), target,
                 'does not commute with a layer normalisation')
    variable = indices.variable_at(arrival)
    occurrences = single_position_per_operand(
        indices.operand_occurrences(variable), target)
    return RuleOutcome(
        transformed=every_position_alike(
            (*occurrences, *indices.result_occurrences(variable)), action),
        index_must_be_degree=True)
