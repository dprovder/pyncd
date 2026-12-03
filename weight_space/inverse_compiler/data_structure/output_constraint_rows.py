# Claude Opus 5.5, effort 10.
'''A requirement written as rows of linear constraints on the change of the model
outputs, which is the form every solver of the inverse compiler reads.

The outputs of the model at every evaluation point of a problem are flattened and
stacked into one vector `z`, and `Δz` is its change from the unedited weights. A
row `j` states `Σ_t coefficients[j, t] Δz[indices[j, t]] (= or ≥) bounds[j]`. A
block holds rows with the same number of terms, the same sense and the same
`Implication`, which relates the set of `Δz` the rows allow to the set the
requirement allows at the outputs. An affine requirement gives equivalent rows. A
cut of a convex requirement gives necessary rows, because the cut contains the
convex set.

The note is `obsidian/06-practice/research/Compositional Inverse Compiler.md`.
'''
from collections.abc import Sequence
from dataclasses import dataclass, replace
from enum import Enum

import torch

import weight_space.inverse_compiler.data_structure.solution_program as solution_program

Implication = solution_program.Implication


class ConstraintSense(Enum):
    EQUAL = 'equal to the bound'
    AT_LEAST = 'at least the bound'


@dataclass(frozen=True, eq=False)
class ConstraintRows:
    '''`indices` and `coefficients` are `[rows, terms]`, `bounds` is `[rows]`, and
    `indices` count entries of the stacked output vector of the problem.'''
    indices: torch.Tensor
    coefficients: torch.Tensor
    bounds: torch.Tensor
    sense: ConstraintSense
    implication: Implication
    label: str

    def row_count(self) -> int:
        return int(self.bounds.shape[0])

    def shifted(self, offset: int) -> 'ConstraintRows':
        return replace(self, indices=self.indices + offset)

    def values_at(self, output_change: torch.Tensor) -> torch.Tensor:
        return (output_change[self.indices] * self.coefficients).sum(dim=1)

    def violations_at(self, output_change: torch.Tensor) -> torch.Tensor:
        '''The amount by which each row fails at `output_change`, zero where it
        holds.'''
        gap = self.bounds - self.values_at(output_change)
        if self.sense is ConstraintSense.EQUAL:
            return gap.abs()
        return gap.clamp(min=0.0)

    def selected(self, rows: torch.Tensor) -> 'ConstraintRows':
        return replace(self, indices=self.indices[rows],
                       coefficients=self.coefficients[rows], bounds=self.bounds[rows])

    def as_sparse(self, output_size: int) -> torch.Tensor:
        '''The rows as a sparse matrix `[rows, output_size]`.'''
        rows = torch.arange(self.row_count()).unsqueeze(1).expand_as(self.indices)
        return torch.sparse_coo_tensor(
            torch.stack([rows.reshape(-1), self.indices.reshape(-1)]),
            self.coefficients.reshape(-1), (self.row_count(), output_size)).coalesce()


def entry_rows(indices: torch.Tensor, bounds: torch.Tensor, sense: ConstraintSense,
               implication: Implication, label: str) -> ConstraintRows:
    '''One row per entry of `indices`, reading that output entry alone.'''
    return ConstraintRows(indices=indices.reshape(-1, 1),
                          coefficients=torch.ones(indices.numel(), 1, dtype=bounds.dtype),
                          bounds=bounds.reshape(-1), sense=sense,
                          implication=implication, label=label)


def conjunction_implication(implications: Sequence[Implication]) -> Implication | None:
    '''The implication of the intersection of reformulations, each related to its
    own requirement by the given implication. Intersecting equivalent sets keeps
    equivalence. Intersecting sufficient and equivalent sets is sufficient, and
    necessary and equivalent sets necessary. A sufficient set intersected with a
    necessary one is related to the conjunction by neither inclusion, and `None`
    says so.'''
    kinds = set(implications)
    if Implication.FIRST_ORDER in kinds:
        return Implication.FIRST_ORDER
    if {Implication.SUFFICIENT, Implication.NECESSARY} <= kinds:
        return None
    for kind in (Implication.SUFFICIENT, Implication.NECESSARY):
        if kind in kinds:
            return kind
    return Implication.EQUIVALENT
