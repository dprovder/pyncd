# Claude Opus 5.5, effort 10.
'''The least-norm change of the decision slots under rows of linear constraints on
the change of the outputs, for outputs jointly affine in those slots.

Each decision slot `s` is a `SlotMap`: the derivative `J_s` of the stacked outputs
in the slot, and its adjoint restricted to the allowed changes of the slot,
`Π_s J_sᵀ`, where `Π_s` projects off the protected keys or is the identity. The
change `Δθ_s = Π_s J_sᵀ Cᵀ y` of every slot, for rows `C` and multipliers `y`,
moves the outputs by `Δz = Σ_s J_s Π_s J_sᵀ Cᵀ y`. The operator
`Σ_s J_s Π_s J_sᵀ` is the sum of the dual normal matrices of the slots, so the
parallel composition of jointly affine slots is that sum, as section 5.5 of the
note states. The least-norm change satisfying the rows has multipliers solving
the dual problem: maximise `bᵀy - ½ yᵀ G y` with `G = C (Σ_s J_s Π_s J_sᵀ) Cᵀ`,
`y` free on equality rows and nonnegative on inequality rows.

`least_norm_program` solves that dual by the active-set method of Lawson and
Hanson, adding the most violated inequality rows to a working set until every row
holds. A working set is a subset of the rows, so its feasible set contains the
whole one, and a working set found infeasible proves the whole system infeasible.
`cutting_plane_program` repeats it with the cuts of convex requirements at each
new output, the method of Kelley with a quadratic objective.

The note is `obsidian/06-practice/research/Compositional Inverse Compiler.md`.
'''
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch

import weight_space.inverse_compiler.data_structure.output_constraint_rows as output_constraint_rows

Rows = output_constraint_rows.ConstraintRows
Sense = output_constraint_rows.ConstraintSense

FEASIBILITY_RELATIVE_TOLERANCE = 1e-8
ROWS_ADDED_PER_ROUND = 200
ROUND_LIMIT = 200
CUT_ROUND_LIMIT = 60
ADJOINT_CHUNK = 64
LEAST_SQUARES_RELATIVE_CONDITION = 1e-13
ZERO_MULTIPLIER_RELATIVE = 1e-14


@dataclass(frozen=True, eq=False)
class SlotMap:
    '''`forward` maps changes of the slot, `[slot entries, k]`, to changes of the
    stacked outputs, `[outputs, k]`. `adjoint` maps `[outputs, k]` to the allowed
    changes of the slot, `[slot entries, k]`. `dual_product`, when given, maps
    `A` to `J Π Jᵀ A` without forming the change of the slot. The slot entries are
    in the order of `slot_shape`, and `as_slot`, when given, arranges them as the
    slot itself.'''
    slot_name: str
    slot_shape: tuple[int, ...]
    forward: Callable[[torch.Tensor], torch.Tensor]
    adjoint: Callable[[torch.Tensor], torch.Tensor]
    dual_product: Callable[[torch.Tensor], torch.Tensor] | None = None
    as_slot: Callable[[torch.Tensor], torch.Tensor] | None = None

    def arranged_as_slot(self, entries: torch.Tensor) -> torch.Tensor:
        arranged = entries.reshape(self.slot_shape)
        return arranged if self.as_slot is None else self.as_slot(arranged)

    def dual_normal_product(self, adjoint: torch.Tensor) -> torch.Tensor:
        if self.dual_product is not None:
            return self.dual_product(adjoint)
        return self.forward(self.adjoint(adjoint))


def dense_slot_map(slot_name: str, jacobian: torch.Tensor,
                   protected_basis: torch.Tensor | None,
                   slot_shape: tuple[int, ...], key_size: int,
                   as_slot: Callable[[torch.Tensor], torch.Tensor] | None = None) -> SlotMap:
    '''A slot map from the dense Jacobian `[outputs, slot entries]`, with the slot
    entries arranged key positions first. With `protected_basis`, an orthonormal
    basis `[key size, b]` of the protected keys, the allowed changes are the changes
    orthogonal to it on the key side.'''
    def projected(changes: torch.Tensor) -> torch.Tensor:
        if protected_basis is None:
            return changes
        if protected_basis.shape[1] >= key_size:
            return torch.zeros_like(changes)
        by_key = changes.reshape(key_size, -1, changes.shape[-1])
        return (by_key - torch.einsum('ib,jb,jok->iok', protected_basis, protected_basis,
                                      by_key)).reshape(changes.shape)
    return SlotMap(slot_name=slot_name, slot_shape=slot_shape,
                   forward=lambda changes: jacobian @ changes,
                   adjoint=lambda adjoint: projected(jacobian.T @ adjoint), as_slot=as_slot)


def key_kronecker_slot_map(slot_name: str, keys: torch.Tensor,
                           projected_keys: torch.Tensor, output_width: int,
                           slot_shape: tuple[int, ...]) -> SlotMap:
    '''A slot map for a `Linear` that writes the output, whose derivative is the key
    tensored with the identity. The stacked outputs are the key rows times the
    output width, and the allowed changes are `Ũᵀ A` with `Ũ` the keys projected
    off the protected span.'''
    def forward(changes: torch.Tensor) -> torch.Tensor:
        by_key = changes.reshape(keys.shape[1], output_width, -1)
        return torch.einsum('ri,iok->rok', keys, by_key).reshape(-1, changes.shape[-1])

    def adjoint(adjoint_values: torch.Tensor) -> torch.Tensor:
        by_row = adjoint_values.reshape(keys.shape[0], output_width, -1)
        return torch.einsum('ri,rok->iok', projected_keys, by_row).reshape(
            -1, adjoint_values.shape[-1])

    key_gram = keys @ projected_keys.T

    def dual_product(adjoint_values: torch.Tensor) -> torch.Tensor:
        by_row = adjoint_values.reshape(keys.shape[0], output_width, -1)
        return torch.einsum('rq,qok->rok', key_gram, by_row).reshape(adjoint_values.shape)
    return SlotMap(slot_name=slot_name, slot_shape=slot_shape, forward=forward,
                   adjoint=adjoint, dual_product=dual_product)


def dual_normal_product(maps: Sequence[SlotMap], adjoint: torch.Tensor) -> torch.Tensor:
    '''`Σ_s J_s Π_s J_sᵀ A`, the sum of the dual normal matrices of the slots.'''
    return sum(slot_map.dual_normal_product(adjoint) for slot_map in maps)


def slot_changes(maps: Sequence[SlotMap], adjoint: torch.Tensor) -> dict[str, torch.Tensor]:
    return {slot_map.slot_name: slot_map.arranged_as_slot(
        slot_map.adjoint(adjoint.unsqueeze(1))[:, 0]) for slot_map in maps}


def adjoint_of_rows(rows: Rows, multipliers: torch.Tensor, output_size: int) -> torch.Tensor:
    '''`Cᵀ y` for the rows of one block, `[outputs, k]` for multipliers `[rows, k]`.'''
    result = torch.zeros(output_size, multipliers.shape[1], dtype=multipliers.dtype)
    weighted = rows.coefficients.unsqueeze(2) * multipliers.unsqueeze(1)
    result.index_put_((rows.indices.reshape(-1),), weighted.reshape(-1, multipliers.shape[1]),
                      accumulate=True)
    return result


def working_gram(maps: Sequence[SlotMap], working: Sequence[Rows],
                 output_size: int) -> torch.Tensor:
    '''`G = C (Σ_s J_s Π_s J_sᵀ) Cᵀ` over the working rows, built a chunk of columns
    at a time.'''
    columns = []
    for rows in working:
        for start in range(0, rows.row_count(), ADJOINT_CHUNK):
            chunk = torch.arange(start, min(start + ADJOINT_CHUNK, rows.row_count()))
            identity = torch.eye(rows.row_count(), dtype=rows.bounds.dtype)[:, chunk]
            moved = dual_normal_product(maps, adjoint_of_rows(rows, identity, output_size))
            columns.append(torch.cat([
                (moved[other.indices] * other.coefficients.unsqueeze(2)).sum(dim=1)
                for other in working]))
    return torch.cat(columns, dim=1)


def least_squares(gram: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
    '''The least-norm least-squares solution of `G y = b` for a symmetric positive
    semidefinite `G`, through its eigendecomposition.'''
    if values.numel() == 0:
        return values.clone()
    eigenvalues, eigenvectors = torch.linalg.eigh(gram)
    kept = eigenvalues > LEAST_SQUARES_RELATIVE_CONDITION * max(float(eigenvalues.max()), 0.0)
    return eigenvectors[:, kept] @ ((eigenvectors[:, kept].T @ values) / eigenvalues[kept])


def active_set_multipliers(gram: torch.Tensor, bounds: torch.Tensor,
                           is_equality: torch.Tensor) -> torch.Tensor:
    '''The maximiser of `bᵀy - ½ yᵀ G y` with `y ≥ 0` off the equality rows, by the
    method of Lawson and Hanson with `G` in place of `AᵀA`. The passive set holds
    the rows whose multiplier is free to move, and a least-squares solve on it
    handles a singular `G`.'''
    count = bounds.shape[0]
    scale = 1.0 + float(bounds.abs().max()) if count else 1.0
    passive = is_equality.clone()
    multipliers = torch.zeros(count, dtype=bounds.dtype)
    if passive.any():
        multipliers[passive] = least_squares(gram[passive][:, passive], bounds[passive])
    for _ in range(3 * count + 10):
        ascent = bounds - gram @ multipliers
        candidates = (~passive) & (ascent > FEASIBILITY_RELATIVE_TOLERANCE * scale)
        if not candidates.any():
            break
        passive[int(torch.where(candidates, ascent, -torch.inf).argmax())] = True
        for _ in range(count + 10):
            trial = torch.zeros_like(multipliers)
            trial[passive] = least_squares(gram[passive][:, passive], bounds[passive])
            negative = passive & ~is_equality & (trial <= 0)
            if not negative.any():
                multipliers = trial
                break
            ratios = torch.full_like(multipliers, torch.inf)
            ratios[negative] = (multipliers[negative]
                                / (multipliers[negative] - trial[negative]))
            blocking = int(ratios.argmin())
            multipliers = multipliers + float(ratios[blocking]) * (trial - multipliers)
            multipliers[blocking] = 0.0
            smallest = ZERO_MULTIPLIER_RELATIVE * float(multipliers.abs().max())
            passive &= is_equality | (multipliers > smallest)
            multipliers[~passive] = 0.0
    return multipliers


@dataclass(frozen=True, eq=False)
class ProgramSolve:
    '''`active_counts` gives, per row label, the number of rows with a nonzero
    multiplier, which are the constraints the solution rests on, and
    `multipliers` holds one multiplier per row of each block given, zero off
    the working set.'''
    is_feasible: bool
    output_change: torch.Tensor
    adjoint: torch.Tensor
    largest_violation: float
    working_rows: int
    total_rows: int
    active_counts: dict[str, int]
    rounds: int
    multipliers: tuple[torch.Tensor, ...]


def tolerance_of(blocks: Sequence[Rows]) -> float:
    largest = max((float(rows.bounds.abs().max()) for rows in blocks if rows.row_count()),
                  default=0.0)
    return FEASIBILITY_RELATIVE_TOLERANCE * (1.0 + largest)


def initial_working(blocks: Sequence[Rows]) -> list[torch.Tensor]:
    return [torch.full((rows.row_count(),), rows.sense is Sense.EQUAL) for rows in blocks]


def most_violated(blocks: Sequence[Rows], working: list[torch.Tensor],
                  output_change: torch.Tensor, tolerance: float) -> list[torch.Tensor]:
    '''The working sets with up to `ROWS_ADDED_PER_ROUND` of the most violated rows
    outside them added.'''
    violations = torch.cat([torch.where(selected, 0.0, rows.violations_at(output_change))
                            for rows, selected in zip(blocks, working)])
    added = violations.argsort(descending=True)[:ROWS_ADDED_PER_ROUND]
    added = added[violations[added] > tolerance]
    flags = torch.cat(working).clone()
    flags[added] = True
    return list(flags.split([rows.row_count() for rows in blocks]))


def least_norm_program(maps: Sequence[SlotMap], blocks: Sequence[Rows],
                       output_size: int) -> ProgramSolve:
    tolerance = tolerance_of(blocks)
    output_change = torch.zeros(output_size, dtype=torch.float64)
    adjoint = torch.zeros(output_size, dtype=torch.float64)
    working = most_violated(blocks, initial_working(blocks), output_change, tolerance)
    active_counts: dict[str, int] = {}
    block_multipliers = tuple(torch.zeros(rows.row_count(), dtype=torch.float64)
                              for rows in blocks)
    rounds = 0
    for rounds in range(1, ROUND_LIMIT + 1):
        selected = [rows.selected(flags) for rows, flags in zip(blocks, working)]
        if not any(rows.row_count() for rows in selected):
            break
        multipliers = active_set_multipliers(
            working_gram(maps, selected, output_size), torch.cat([rows.bounds for rows in selected]),
            torch.cat([torch.full((rows.row_count(),), rows.sense is Sense.EQUAL)
                       for rows in selected]))
        pieces = multipliers.split([rows.row_count() for rows in selected])
        adjoint = sum(adjoint_of_rows(rows, piece.unsqueeze(1), output_size)[:, 0]
                      for rows, piece in zip(selected, pieces))
        output_change = dual_normal_product(maps, adjoint.unsqueeze(1))[:, 0]
        active_counts = {}
        for rows, piece in zip(selected, pieces):
            active_counts[rows.label] = (active_counts.get(rows.label, 0)
                                         + int((piece.abs() > 0).sum()))
        block_multipliers = tuple(
            torch.zeros(rows.row_count(), dtype=torch.float64).index_put(
                (flags.nonzero()[:, 0],), piece)
            for rows, flags, piece in zip(blocks, working, pieces))
        grown = most_violated(blocks, working, output_change, tolerance)
        if int(sum(int(flags.sum()) for flags in grown)) == int(
                sum(int(flags.sum()) for flags in working)):
            break
        working = grown
    largest = max((float(rows.violations_at(output_change).max()) for rows in blocks
                   if rows.row_count()), default=0.0)
    return ProgramSolve(
        is_feasible=largest <= tolerance, output_change=output_change, adjoint=adjoint,
        largest_violation=largest,
        working_rows=int(sum(int(flags.sum()) for flags in working)),
        total_rows=sum(rows.row_count() for rows in blocks), active_counts=active_counts,
        rounds=rounds, multipliers=block_multipliers)


@dataclass(frozen=True, eq=False)
class CuttingPlaneSolve:
    solve: ProgramSolve
    cut_rounds: int
    cut_count: int
    remaining_violation: float

    def is_solved(self, tolerance: float) -> bool:
        return self.solve.is_feasible and self.remaining_violation <= tolerance


def aggregated_cut(cuts: Sequence[Rows], multipliers: Sequence[torch.Tensor],
                   output_size: int) -> list[Rows]:
    '''One row, the combination of the cuts weighted by their multipliers at the
    last solve, as in a bundle method. A nonnegative combination of valid
    inequalities is valid, so the row contains the convex feasible set, and it
    replaces the cuts, which become nearly parallel as the solves converge and
    would otherwise leave the dual ill conditioned.'''
    total = float(sum(float(weights.sum()) for weights in multipliers))
    if total <= 0:
        return []
    coefficients = sum(adjoint_of_rows(rows, weights.unsqueeze(1), output_size)[:, 0]
                       for rows, weights in zip(cuts, multipliers)) / total
    indices = coefficients.nonzero()[:, 0]
    bound = float(sum(float(rows.bounds @ weights)
                      for rows, weights in zip(cuts, multipliers))) / total
    return [Rows(indices=indices.unsqueeze(0), coefficients=coefficients[indices].unsqueeze(0),
                 bounds=torch.tensor([bound], dtype=torch.float64), sense=Sense.AT_LEAST,
                 implication=cuts[0].implication, label=cuts[0].label)]


def cutting_plane_program(maps: Sequence[SlotMap], fixed: Sequence[Rows],
                          cuts_at: Callable[[torch.Tensor], tuple[Rows, ...]],
                          convex_violation: Callable[[torch.Tensor], float],
                          output_size: int, tolerance: float) -> CuttingPlaneSolve:
    '''The least-norm change under the fixed rows and the convex requirements whose
    cuts at an output change `cuts_at` returns. Every cut contains the feasible
    set, so the norm of each solve is at most the least norm of the convex
    problem, and a solve found infeasible proves the convex problem infeasible.
    After each solve the cuts are replaced by their aggregate and the cuts at the
    new output change.'''
    cuts = list(cuts_at(torch.zeros(output_size, dtype=torch.float64)))
    solve = least_norm_program(maps, [*fixed, *cuts], output_size)
    remaining = convex_violation(solve.output_change)
    rounds = 1
    while solve.is_feasible and remaining > tolerance and rounds < CUT_ROUND_LIMIT:
        cut_multipliers = solve.multipliers[len(fixed):]
        cuts = [*aggregated_cut(cuts, cut_multipliers, output_size),
                *cuts_at(solve.output_change)]
        solve = least_norm_program(maps, [*fixed, *cuts], output_size)
        remaining = convex_violation(solve.output_change)
        rounds += 1
    return CuttingPlaneSolve(solve=solve, cut_rounds=rounds,
                             cut_count=sum(rows.row_count() for rows in cuts),
                             remaining_violation=remaining)
