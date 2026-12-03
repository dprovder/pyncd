# Claude Opus 5.5, effort 10.
'''The optimisation problem derived from a specification, and its solution, for
outputs jointly affine in the decision slots.

`EvaluationLayout` collects the evaluation points of every requirement that is
written as rows, reads the outputs of the unedited model there through the
evaluator of `expression_evaluation`, and stacks them.
The rule of each requirement in
`weight_space/inverse_compiler/registries/requirement_forms.py` gives its rows,
and the rows of all requirements together are their conjunction.
`decision_slot_maps` builds a `least_norm_programs.SlotMap` for every decision
slot, with the key-tensored-identity form where the slot's `Linear` writes the
output and the dense Jacobian otherwise. The keys are read by `slot_reading` and
`factored_slot_step`, so any slot with a pullback rule has a map, arranged as the
matrix of its key positions by its passed positions. `solve_specification` derives the solver
class from the forms and runs the matching program of
`weight_space.inverse_compiler.algebra.least_norm_programs`.

Preservation over samples is written in one of two ways. As rows on the outputs
it is a joint constraint on all the slots, equivalent to the requirement when the
outputs are jointly affine. As key orthogonality it is a constraint on each slot
alone, which keeps every protected output to every order and is sufficient for
the requirement when there is more than one slot. Preservation over a domain is
always written as key orthogonality.

The note is `obsidian/06-practice/research/Compositional Inverse Compiler.md`.
'''
from collections.abc import Sequence
from dataclasses import dataclass, replace
from enum import Enum

import torch

import weight_space.algebra.structured_jacobian as structured_jacobian
import weight_space.inverse_compiler.algebra.expression_evaluation as expression_evaluation
import weight_space.inverse_compiler.algebra.factored_slot_step as factored_slot_step
import weight_space.inverse_compiler.algebra.least_norm_programs as least_norm_programs
import weight_space.inverse_compiler.algebra.slot_reading as slot_reading
import weight_space.inverse_compiler.data_structure.inverse_problem as inverse_problem
import weight_space.inverse_compiler.data_structure.output_constraint_rows as output_constraint_rows
import weight_space.inverse_compiler.registries.requirement_forms as requirement_forms

Implication = output_constraint_rows.Implication
SolverClass = requirement_forms.SolverClass
CONVEX_TOLERANCE = 1e-7


class ProtectionStrategy(Enum):
    OUTPUT_ROWS = ('every protected output kept by equality rows on the outputs, '
                   'jointly over the decision slots')
    KEY_ORTHOGONAL = 'each decision slot changed orthogonally to its own protected keys'


def is_written_as_rows(entry: object, strategy: ProtectionStrategy) -> bool:
    match entry:
        case inverse_problem.PreservationOnDomain():
            return False
        case inverse_problem.PreservationOnSamples():
            return strategy is ProtectionStrategy.OUTPUT_ROWS
    return True


@dataclass(frozen=True, eq=False)
class EvaluationLayout:
    '''`entries` are the requirements written as rows. Entry `i` reads the points
    `points[point_spans[i][0]:point_spans[i][1]]`, whose flattened outputs occupy
    `[output_starts[point], output_starts[point + 1])` of the stacked vector.'''
    entries: tuple[object, ...]
    points: tuple[inverse_problem.ModelInputs, ...]
    point_spans: tuple[tuple[int, int], ...]
    original: tuple[torch.Tensor, ...]
    output_starts: tuple[int, ...]

    def output_size(self) -> int:
        return self.output_starts[-1]

    def entry_offset(self, index: int) -> int:
        return self.output_starts[self.point_spans[index][0]]

    def entry_outputs(self, index: int, output_change: torch.Tensor
                      ) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
        '''The original and the changed outputs at the points of entry `index`.'''
        start, end = self.point_spans[index]
        original = self.original[start:end]
        changed = tuple(
            output + output_change[self.output_starts[point]:self.output_starts[point + 1]]
            .reshape(output.shape)
            for point, output in zip(range(start, end), original))
        return original, changed


def layout_of(model: expression_evaluation.EvaluatedModel,
              weights: inverse_problem.SlotWeights,
              entries: Sequence[object]) -> EvaluationLayout:
    points: list[inverse_problem.ModelInputs] = []
    spans = []
    for entry in entries:
        entry_points = requirement_forms.rule_of(entry).points(entry)
        spans.append((len(points), len(points) + len(entry_points)))
        points.extend(entry_points)
    with torch.no_grad():
        original = tuple(model.run(model_inputs, weights).double()
                         for model_inputs in points)
    starts = [0]
    for output in original:
        starts.append(starts[-1] + output.numel())
    return EvaluationLayout(entries=tuple(entries), points=tuple(points),
                            point_spans=tuple(spans), original=original,
                            output_starts=tuple(starts))


def fixed_rows(layout: EvaluationLayout) -> tuple[output_constraint_rows.ConstraintRows, ...]:
    rows = []
    for index, entry in enumerate(layout.entries):
        rule = requirement_forms.rule_of(entry)
        if rule.is_cut:
            continue
        original, _ = layout.entry_outputs(index, torch.zeros(layout.output_size(),
                                                              dtype=torch.float64))
        rows.extend(block.shifted(layout.entry_offset(index))
                    for block in rule.rows(entry, original, original))
    return tuple(rows)


def cut_rows_at(layout: EvaluationLayout, output_change: torch.Tensor
                ) -> tuple[output_constraint_rows.ConstraintRows, ...]:
    rows = []
    for index, entry in enumerate(layout.entries):
        rule = requirement_forms.rule_of(entry)
        if not rule.is_cut:
            continue
        original, changed = layout.entry_outputs(index, output_change)
        rows.extend(block.shifted(layout.entry_offset(index))
                    for block in rule.rows(entry, original, changed))
    return tuple(rows)


def cut_violation(layout: EvaluationLayout, output_change: torch.Tensor) -> float:
    return max((requirement_forms.rule_of(entry).violation(
        entry, *layout.entry_outputs(index, output_change))
        for index, entry in enumerate(layout.entries)
        if requirement_forms.rule_of(entry).is_cut), default=0.0)


def orthonormal_basis(keys: torch.Tensor | None) -> torch.Tensor | None:
    if keys is None or keys.shape[0] == 0:
        return None
    return structured_jacobian.orthonormal_row_space(keys)


def projected_off(keys: torch.Tensor, basis: torch.Tensor | None) -> torch.Tensor:
    if basis is None:
        return keys
    return factored_slot_step.projected_off_basis(keys, basis)


def dense_jacobian(model: expression_evaluation.EvaluatedModel,
                   layout: factored_slot_step.SlotLayout, slot_name: str,
                   points: Sequence[inverse_problem.ModelInputs],
                   weights: inverse_problem.SlotWeights) -> torch.Tensor:
    '''`[outputs, slot entries]`, with the slot entries arranged as the matrix of
    `layout`, key positions first.'''
    jacobian = torch.autograd.functional.jacobian(
        lambda varied: model.outputs_at(points, weights | {slot_name: layout.as_slot(varied)}),
        layout.as_matrix(weights[slot_name]))
    return jacobian.reshape(jacobian.shape[0], -1).double()


@dataclass(frozen=True)
class SlotMapForm:
    '''How the map of one slot is built: `writes_output_through_linear` selects the
    key-tensored-identity form, and `protected_keys` the keys the slot's change
    is orthogonal to, or `None`.'''
    slot_name: str
    reading: slot_reading.SlotReading
    writes_output_through_linear: bool
    protected_keys: torch.Tensor | None


def decision_slot_maps(model: expression_evaluation.EvaluatedModel,
                       weights: inverse_problem.SlotWeights, layout: EvaluationLayout,
                       forms: Sequence[SlotMapForm]) -> tuple[least_norm_programs.SlotMap, ...]:
    maps = []
    for form in forms:
        basis = orthonormal_basis(form.protected_keys)
        slot_layout = factored_slot_step.slot_layout(form.reading,
                                                     tuple(weights[form.slot_name].shape))
        matrix_shape = (slot_layout.key_size(),
                        weights[form.slot_name].numel() // slot_layout.key_size())
        if form.writes_output_through_linear:
            keys = factored_slot_step.stacked_key_rows(
                model, form.reading, layout.points, weights, slot_layout.key_size()).double()
            maps.append(replace(least_norm_programs.key_kronecker_slot_map(
                form.slot_name, keys, projected_off(keys, basis),
                layout.output_size() // keys.shape[0], matrix_shape),
                as_slot=slot_layout.as_slot))
            continue
        maps.append(least_norm_programs.dense_slot_map(
            form.slot_name,
            dense_jacobian(model, slot_layout, form.slot_name, layout.points, weights),
            basis, matrix_shape, slot_layout.key_size(), slot_layout.as_slot))
    return tuple(maps)


@dataclass(frozen=True, eq=False)
class SpecificationSolve:
    '''`implication` relates the rows solved to the conjunction of the requirements,
    and is `None` when no inclusion holds.'''
    solver_class: SolverClass
    changes: dict[str, torch.Tensor]
    solve: least_norm_programs.ProgramSolve
    cut_rounds: int
    remaining_violation: float
    implication: Implication | None

    def is_solved(self) -> bool:
        return self.solve.is_feasible and self.remaining_violation <= CONVEX_TOLERANCE


def solver_class_of_layout(layout: EvaluationLayout) -> SolverClass:
    return requirement_forms.solver_class_of(
        tuple(requirement_forms.form_of(entry).form for entry in layout.entries), True)


def solve_specification(layout: EvaluationLayout,
                        maps: Sequence[least_norm_programs.SlotMap],
                        protection_implication: Implication) -> SpecificationSolve:
    '''The least-norm change of the slots of `maps` satisfying every row of
    `layout`. The protection written into the maps relates to the preservation
    requirement by `protection_implication`.'''
    solver_class = solver_class_of_layout(layout)
    fixed = fixed_rows(layout)
    implications = [rows.implication for rows in fixed] + [protection_implication]
    if solver_class is SolverClass.CONVEX_PROGRAM_BY_CUTTING_PLANES:
        outcome = least_norm_programs.cutting_plane_program(
            maps, fixed, lambda change: cut_rows_at(layout, change),
            lambda change: cut_violation(layout, change), layout.output_size(),
            CONVEX_TOLERANCE)
        solve, rounds, remaining = (outcome.solve, outcome.cut_rounds,
                                    outcome.remaining_violation)
        implications.append(Implication.NECESSARY)
    else:
        solve = least_norm_programs.least_norm_program(maps, fixed, layout.output_size())
        rounds, remaining = 0, 0.0
    return SpecificationSolve(
        solver_class=solver_class,
        changes=least_norm_programs.slot_changes(maps, solve.adjoint),
        solve=solve, cut_rounds=rounds, remaining_violation=remaining,
        implication=output_constraint_rows.conjunction_implication(implications))


def entry_violations(model: expression_evaluation.EvaluatedModel, layout: EvaluationLayout,
                     edited: inverse_problem.SlotWeights) -> tuple[float, ...]:
    '''The violation of every entry of `layout` by the model at `edited`, read by
    running the model.'''
    with torch.no_grad():
        changed = torch.cat([model.run(model_inputs, edited).double().reshape(-1)
                             for model_inputs in layout.points])
    original = torch.cat([output.reshape(-1) for output in layout.original])
    return tuple(requirement_forms.rule_of(entry).violation(
        entry, *layout.entry_outputs(index, changed - original))
        for index, entry in enumerate(layout.entries))
