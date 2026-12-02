# Claude Opus 5.5, effort 10.
'''The choice of the solver for one isolated slot by its estimated cost and by the
conditioning of the projected edit keys, through a registry of cost rules.

Three solvers take the step at a slot isolated by
`weight_space.inverse_compiler.algebra.slot_reading`. Each has a cost rule, registered
with `register_solver_cost`, which reads a `SolverSizing` and returns a
`SolverCostEstimate`. `select_slot_solver` returns the estimate of the cheapest
solver within the memory budget, with every estimate it compared.

- `CLOSED_FORM_ROWS` applies where the reader writes the output. The change is
  `Ũᵀ (Ũ Ũᵀ)⁻¹ R` for every passed column at once, so it costs one factorisation of
  the projected key Gram matrix and no derivative of the model.
- `DUAL_DIRECT` forms `J (Ũ Ũᵀ ⊗ I) Jᵀ` from one batched reverse pass per input,
  with `J` the derivative of the watched outputs in the reader's result, and solves
  it by a dense factorisation. Its memory is the watched count times the rows times
  the passed entries, and its time does not depend on the conditioning.
- `DUAL_CONJUGATE_GRADIENT` applies the same matrix through one reverse and one
  forward pass per iteration and stores nothing of size above the slot. Its
  iteration count grows with the condition number of `J`, which no rule bounds. In
  exact arithmetic it ends within the watched count, and on the feed-forward
  network with a condition number near 6e3 it needed twice that, so the estimate
  takes four times the watched count.

The condition number of the projected edit key Gram matrix is computed from the keys
alone. It bounds the conditioning contributed by the slot's own factor, and a value
above `ILL_CONDITIONED_KEY_GRAM` is reported as a limit of the step.

The note is `obsidian/06-practice/research/Compositional Inverse Compiler.md`.
'''
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum

import torch

BYTES_PER_ENTRY = 8
DEFAULT_MEMORY_BUDGET_BYTES = 2 * 1024 ** 3
ILL_CONDITIONED_KEY_GRAM = 1e10


class SlotSolver(Enum):
    CLOSED_FORM_ROWS = 'closed form over the rows of the reader writing the output'
    DUAL_DIRECT = 'dual Gauss–Newton step with the dual normal matrix factorised densely'
    DUAL_CONJUGATE_GRADIENT = 'dual Gauss–Newton step solved by conjugate gradients'


@dataclass(frozen=True)
class SolverSizing:
    '''The sizes a cost rule reads. `model_pass_seconds` is the measured time of one
    forward pass at one input, and `key_gram_condition` the condition number of the
    projected edit key Gram matrix.'''
    watched_count: int
    edit_rows: int
    passed_size: int
    key_size: int
    input_count: int
    reader_writes_output: bool
    model_pass_seconds: float
    key_gram_condition: float
    memory_budget_bytes: int = DEFAULT_MEMORY_BUDGET_BYTES


@dataclass(frozen=True)
class SolverCostEstimate:
    solver: SlotSolver
    seconds: float
    peak_bytes: int
    applies: bool
    reason: str

    def is_usable(self, budget: int) -> bool:
        return self.applies and self.peak_bytes <= budget


type SolverCostRule = Callable[[SolverSizing], SolverCostEstimate]

SOLVER_COST_RULES: dict[SlotSolver, SolverCostRule] = {}

DENSE_FLOPS_PER_SECOND = 2e9
REVERSE_PASS_FACTOR = 3.0
BATCHED_REVERSE_SHARE = 0.1
CONJUGATE_GRADIENT_ITERATIONS_PER_WATCHED = 4


def register_solver_cost(solver: SlotSolver) -> Callable[[SolverCostRule], SolverCostRule]:
    def decorate(rule: SolverCostRule) -> SolverCostRule:
        SOLVER_COST_RULES[solver] = rule
        return rule
    return decorate


@register_solver_cost(SlotSolver.CLOSED_FORM_ROWS)
def closed_form_cost(sizing: SolverSizing) -> SolverCostEstimate:
    flops = sizing.edit_rows ** 2 * sizing.key_size + sizing.edit_rows ** 3 + (
        sizing.edit_rows * sizing.key_size * sizing.passed_size)
    return SolverCostEstimate(
        solver=SlotSolver.CLOSED_FORM_ROWS,
        seconds=flops / DENSE_FLOPS_PER_SECOND + sizing.input_count * sizing.model_pass_seconds,
        peak_bytes=BYTES_PER_ENTRY * sizing.key_size * (sizing.edit_rows + sizing.passed_size),
        applies=sizing.reader_writes_output,
        reason=('the reader writes the output, so the derivative of the output in its '
                'result is the identity' if sizing.reader_writes_output
                else 'the reader does not write the output'))


@register_solver_cost(SlotSolver.DUAL_DIRECT)
def dual_direct_cost(sizing: SolverSizing) -> SolverCostEstimate:
    jacobian_entries = sizing.watched_count * sizing.edit_rows * sizing.passed_size
    flops = (2 * jacobian_entries * sizing.edit_rows + sizing.watched_count ** 2
             * sizing.edit_rows * sizing.passed_size + sizing.watched_count ** 3 / 3)
    return SolverCostEstimate(
        solver=SlotSolver.DUAL_DIRECT,
        seconds=(flops / DENSE_FLOPS_PER_SECOND + sizing.watched_count
                 * REVERSE_PASS_FACTOR * BATCHED_REVERSE_SHARE * sizing.model_pass_seconds),
        peak_bytes=BYTES_PER_ENTRY * (jacobian_entries + sizing.watched_count ** 2),
        applies=True,
        reason=f'stores J of {sizing.watched_count} x {sizing.edit_rows} x '
               f'{sizing.passed_size} entries')


@register_solver_cost(SlotSolver.DUAL_CONJUGATE_GRADIENT)
def dual_conjugate_gradient_cost(sizing: SolverSizing) -> SolverCostEstimate:
    iterations = CONJUGATE_GRADIENT_ITERATIONS_PER_WATCHED * sizing.watched_count
    return SolverCostEstimate(
        solver=SlotSolver.DUAL_CONJUGATE_GRADIENT,
        seconds=(iterations * 2 * REVERSE_PASS_FACTOR * sizing.input_count
                 * sizing.model_pass_seconds),
        peak_bytes=BYTES_PER_ENTRY * (sizing.key_size * sizing.passed_size
                                      + sizing.edit_rows * sizing.key_size),
        applies=True,
        reason=f'up to {iterations} iterations, four times the bound of exact arithmetic '
               f'because the iteration loses orthogonality, since no rule bounds the '
               f'condition number of J')


@dataclass(frozen=True)
class SolverChoice:
    chosen: SolverCostEstimate | None
    compared: tuple[SolverCostEstimate, ...]
    key_gram_condition: float

    def is_ill_conditioned(self) -> bool:
        return self.key_gram_condition > ILL_CONDITIONED_KEY_GRAM


def select_slot_solver(sizing: SolverSizing) -> SolverChoice:
    compared = tuple(rule(sizing) for rule in SOLVER_COST_RULES.values())
    usable = [estimate for estimate in compared
              if estimate.is_usable(sizing.memory_budget_bytes)]
    return SolverChoice(chosen=min(usable, key=lambda estimate: estimate.seconds, default=None),
                        compared=compared, key_gram_condition=sizing.key_gram_condition)


def key_gram_condition(projected_edit_keys: torch.Tensor) -> float:
    values = torch.linalg.svdvals(projected_edit_keys)
    if values.numel() == 0 or float(values.max()) == 0.0:
        return float('inf')
    return float(values.max() / values.min()) ** 2 if float(values.min()) > 0 else float('inf')
