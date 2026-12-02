# Claude Opus 5.5, effort 10.
'''The Kronecker factor of the derivative of an operation's result in a slot it
reads, computed from the operands read at one input, one rule per operator.

`weight_space/inverse_compiler/registries/preservation_pullback.py` states by
position which positions of the slot are contracted against a key and which pass
to the result. A rule here receives the operands as
`expression_evaluation.GrabbedEvaluation` read them, after their reindexings, with
the degree first and the target after it, and returns the matrix `K` with one row
per position of the result apart from the passed positions and one column per
contracted entry of the slot. The change of the result, arranged with the rows of
`K` first and the passed positions last, is `K ΔW`, with `ΔW` arranged with the
contracted positions first. The factor is the derivative itself, so every rule is
tagged `Implication.EQUIVALENT`.

A convolution window and a loop need no rule of their own here. The window is in
the reindexing, so the key operand is already read at the window's positions, and a
loop occurs once per iteration, so its factor at each iteration is stacked below
the others.

The note is `obsidian/06-practice/research/Compositional Inverse Compiler.md`.
'''
import string
from collections.abc import Callable
from dataclasses import dataclass

import torch

import data_structure.Category as cat
import data_structure.Operators as ops
import term_utilities.term_utilities as tutil
import weight_space.inverse_compiler.data_structure.solution_program as solution_program
import weight_space.inverse_compiler.registries.preservation_pullback as preservation_pullback

type Tensors = tuple[torch.Tensor, ...]


@dataclass(frozen=True, eq=False)
class KroneckerFactor:
    '''`key_rows` is `K`. `result_row_positions` and `result_free_positions` index
    the result with its degree first and its target after it, the layout in which
    `GrabbedEvaluation` offsets a watched result.'''
    key_rows: torch.Tensor
    result_row_positions: tuple[int, ...]
    result_free_positions: tuple[int, ...]
    implication: solution_program.Implication = solution_program.Implication.EQUIVALENT

    def result_as_rows(self, result: torch.Tensor) -> torch.Tensor:
        arranged = result.permute(*self.result_row_positions, *self.result_free_positions)
        return arranged.reshape(self.key_rows.shape[0], -1)

    def rows_as_result(self, rows: torch.Tensor, result_shape: torch.Size) -> torch.Tensor:
        order = (*self.result_row_positions, *self.result_free_positions)
        arranged = rows.reshape(*(result_shape[position] for position in order))
        return arranged.permute(*(order.index(position) for position in range(len(order))))


class NoDerivativeStructureRule(Exception):
    '''An operator whose Kronecker factor no rule computes.'''


type DerivativeStructureRule = Callable[
    [cat.Broadcasted, int, preservation_pullback.KeyOrthogonality, Tensors, torch.Tensor],
    KroneckerFactor]

DERIVATIVE_STRUCTURE_RULES: dict[type[cat.Operator], DerivativeStructureRule] = {}


def register_derivative_structure_rule(
        *operator_types: type[cat.Operator]
) -> Callable[[DerivativeStructureRule], DerivativeStructureRule]:
    def decorate(rule: DerivativeStructureRule) -> DerivativeStructureRule:
        for operator_type in operator_types:
            DERIVATIVE_STRUCTURE_RULES[operator_type] = rule
        return rule
    return decorate


def kronecker_factor_of(target: cat.Broadcasted, slot_position: int,
                        orthogonality: preservation_pullback.KeyOrthogonality,
                        reads: Tensors, result: torch.Tensor) -> KroneckerFactor:
    for operator_type in type(target.operator).__mro__:
        if operator_type in DERIVATIVE_STRUCTURE_RULES:
            return DERIVATIVE_STRUCTURE_RULES[operator_type](
                target, slot_position, orthogonality, reads, result)
    raise NoDerivativeStructureRule(
        f'no derivative structure rule for {type(target.operator).__qualname__}')


@register_derivative_structure_rule(ops.Linear)
def linear_factor(target: cat.Broadcasted, slot_position: int,
                  orthogonality: preservation_pullback.KeyOrthogonality,
                  reads: Tensors, result: torch.Tensor) -> KroneckerFactor:
    '''The result of a grabbed `Linear` has the degree first and the weight's passed
    positions after it. The key is the data operand at every index of the degree, or
    one for the bias.'''
    degree_rank = len(target.degree())
    rows = int(torch.tensor(result.shape[:degree_rank]).prod()) if degree_rank else 1
    if orthogonality.key_is_unit:
        key_rows = torch.ones(rows, 1, dtype=result.dtype)
    else:
        key = reads[orthogonality.key_position]
        key_rows = key.reshape(rows, -1)
    return KroneckerFactor(
        key_rows=key_rows, result_row_positions=tuple(range(degree_rank)),
        result_free_positions=tuple(range(degree_rank, result.dim())))


@register_derivative_structure_rule(ops.Einops)
def contraction_factor(target: cat.Broadcasted, slot_position: int,
                       orthogonality: preservation_pullback.KeyOrthogonality,
                       reads: Tensors, result: torch.Tensor) -> KroneckerFactor:
    '''The product of the other operands, summed over every group the slot does not
    hold, read at the first index of the passed degree positions. A degree position
    the slot shares with the key becomes a diagonal between a row and a column.'''
    degree_rank = len(target.degree())
    slot_weave = target.input_weaves[slot_position]
    slot_mapping = tuple(tutil.get_mapping(target.reindexings[slot_position]))
    tiled = preservation_pullback.tiled_positions(slot_weave)
    degree_of_tiled = dict(zip(tiled, slot_mapping))
    free_degrees = tuple(degree_of_tiled[position]
                         for position in orthogonality.slot_free_positions)
    row_degrees = tuple(position for position in range(degree_rank)
                        if position not in free_degrees)
    letters = iter(string.ascii_letters)
    degree_letters = tuple(next(letters) for _ in range(degree_rank))
    group_letters: dict[int, str] = {}
    for groups in target.operator.signature:
        for group in groups:
            group_letters.setdefault(group, next(letters))
    slot_groups = target.operator.signature[slot_position]
    operands = [''.join(degree_letters) + ''.join(group_letters[group] for group in groups)
                for position, groups in enumerate(target.operator.signature)
                if position != slot_position]
    others = [read for position, read in enumerate(reads) if position != slot_position]
    kept = (''.join(degree_letters[degree] for degree in row_degrees)
            + ''.join(group_letters[group] for group in slot_groups))
    first_free = tuple(slice(None) if degree not in free_degrees else slice(0, 1)
                       for degree in range(degree_rank))
    others = [read[first_free] for read in others]
    held_by_others = {group for position, groups in enumerate(target.operator.signature)
                      if position != slot_position for group in groups}
    slot_read = reads[slot_position]
    for index, group in enumerate(slot_groups):
        if group not in held_by_others:
            size = slot_read.shape[degree_rank + index]
            operands.append(group_letters[group])
            others.append(torch.ones(size, dtype=slot_read.dtype))
    coefficient = torch.einsum(f'{",".join(operands)}->{kept}', *others)
    row_shape = coefficient.shape[:len(row_degrees)]
    group_iterator = iter(range(len(row_degrees), coefficient.dim()))
    column_letters, column_operands = [], []
    for position in orthogonality.slot_key_positions:
        if position in degree_of_tiled:
            degree = degree_of_tiled[position]
            diagonal_letter = next(letters)
            column_letters.append(diagonal_letter)
            column_operands.append((torch.eye(result.shape[degree], dtype=result.dtype),
                                    degree_letters[degree] + diagonal_letter))
        else:
            column_letters.append(kept[next(group_iterator)])
    row_letters = ''.join(degree_letters[degree] for degree in row_degrees)
    key_rows = torch.einsum(
        f'{",".join([kept, *(letters_of for _, letters_of in column_operands)])}'
        f'->{row_letters}{"".join(column_letters)}',
        coefficient, *(matrix for matrix, _ in column_operands))
    return KroneckerFactor(
        key_rows=key_rows.reshape(int(torch.tensor(row_shape).prod()) if row_shape else 1, -1),
        result_row_positions=row_degrees, result_free_positions=free_degrees)


@register_derivative_structure_rule(ops.AdditionOp)
def addition_factor(target: cat.Broadcasted, slot_position: int,
                    orthogonality: preservation_pullback.KeyOrthogonality,
                    reads: Tensors, result: torch.Tensor) -> KroneckerFactor:
    '''The slot is added at its degree positions to every row of the other degree
    positions, so `K` is a column of ones.'''
    free_degrees = tuple(tutil.get_mapping(target.reindexings[slot_position]))
    row_degrees = tuple(position for position in range(len(target.degree()))
                        if position not in free_degrees)
    rows = int(torch.tensor([result.shape[position] for position in row_degrees]).prod()) \
        if row_degrees else 1
    return KroneckerFactor(key_rows=torch.ones(rows, 1, dtype=result.dtype),
                           result_row_positions=row_degrees,
                           result_free_positions=free_degrees)
