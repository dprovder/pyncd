# Claude Opus 5.5, effort 10.
'''What the inverse compiler returns: a solution program with its assumptions,
guarantees and limits, or a refusal with its reason.

A reformulation replaces a requirement by another one that a solver can handle.
`Implication` records how the two sets of solutions are related. A program that
reaches a reformulated requirement satisfies the original one when the
reformulation is equivalent to it or sufficient for it. A refusal proves that the
original problem has no solution only when the reformulation that was found
infeasible is equivalent to the original or necessary for it. Every other refusal
says that one reformulation failed and says nothing of the problem.

The note is `obsidian/06-practice/research/Compositional Inverse Compiler.md`.
'''
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum

import torch

type SlotWeights = dict[str, torch.Tensor]


class Implication(Enum):
    EQUIVALENT = 'the reformulated set of solutions equals the original set'
    SUFFICIENT = 'the reformulated set of solutions lies inside the original set'
    NECESSARY = 'the reformulated set of solutions contains the original set'
    FIRST_ORDER = 'the reformulation agrees with the original to first order'


class AssumptionSource(Enum):
    EXPRESSION_RULE = 'derived by a rule over the expression'
    LINEAR_ALGEBRA = 'ordinary linear algebra'
    NUMERICAL_OBSERVATION = 'numerical observation'
    ARCHITECTURE_KNOWLEDGE = 'architecture-specific knowledge'
    SUPPLIED_SPECIFICATION = 'a supplied behavioural specification'


class GuaranteeScope(Enum):
    SAMPLED_INPUTS_EXACT = 'exact at the sampled inputs'
    WHOLE_DOMAIN_EXACT = 'exact at every input of the stated domain'
    LOCAL_CONVERGENCE = 'reached when the iteration converges, with no global claim'


class SolverKind(Enum):
    CLOSED_FORM_KEY_NULL_SPACE = 'closed-form least-norm edit orthogonal to the protected keys'
    FACTORED_PROJECTED_GAUSS_NEWTON = ('Gauss–Newton in the dual form, with the change '
                                       'orthogonal to the protected keys')
    CLOSED_FORM_CORRECTION = 'closed-form correction at the affine output slot'
    LEAST_NORM_OUTPUT_ROWS = ('least-norm change of jointly affine slots under equality '
                              'rows on the outputs, through the summed dual normal matrices')
    ACTIVE_SET_QUADRATIC_PROGRAM = ('least-norm change under affine inequality rows on the '
                                    'outputs, by an active set with row generation')
    CUTTING_PLANE_PROGRAM = ('least-norm change under convex constraints on the outputs, '
                             'by quadratic programs on aggregated cuts')
    PRODUCT_SLOT_CLOSED_FORM = ('least-norm change of the product of a chain of Linear '
                                'weights, factored back into the chain')
    BALANCED_GAUGE = ('the edit made at the balanced point of the positive-scaling '
                      'orbit and carried back')


class RefusalGround(Enum):
    EDIT_KEYS_IN_PROTECTED_SPAN = 'the edit keys lie in the span of the protected keys'
    DOMAIN_KEYS_SPAN_KEY_SPACE = 'the keys over the protected domain span the key space'
    NO_ISOLATED_DECISION_SLOT = 'no decision slot is read by one Linear at a constant key'
    NO_SOLVER_FOR_PROBLEM_CLASS = 'no solver is registered for the problem class'
    NO_REFORMULATION_RULE = 'no reformulation rule covers a requirement'
    OUTPUT_ROWS_INFEASIBLE = 'no change of the decision slots satisfies the rows on the outputs'
    PRODUCT_RANK_EXCEEDED = ('the least-norm product has a rank above the hidden size of '
                             'the chain')
    PROGRAM_NOT_CONVERGED = 'the program stopped at its round limit with a constraint violated'


@dataclass(frozen=True)
class Assumption:
    statement: str
    source: AssumptionSource


@dataclass(frozen=True)
class Guarantee:
    statement: str
    scope: GuaranteeScope
    implication: Implication


@dataclass(frozen=True)
class ProgramStep:
    slot_name: str
    solver: SolverKind
    reason: str


@dataclass(frozen=True, eq=False)
class SolutionProgram:
    '''`execute` maps the present weights of every slot to the edited weights.'''
    steps: tuple[ProgramStep, ...]
    assumptions: tuple[Assumption, ...]
    guarantees: tuple[Guarantee, ...]
    limits: tuple[str, ...]
    execute: Callable[[SlotWeights], SlotWeights]

    def describe(self) -> str:
        return '; '.join(f'{index + 1}. {step.solver.name} at {step.slot_name}'
                         for index, step in enumerate(self.steps))


@dataclass(frozen=True)
class Refusal:
    '''`implication` relates the reformulation found infeasible to the original
    problem, and is `None` when no reformulation was found infeasible. `evidence`
    holds the numbers the decision read.'''
    ground: RefusalGround
    reason: str
    implication: Implication | None
    evidence: tuple[tuple[str, float], ...] = ()

    def proves_infeasibility(self) -> bool:
        return self.implication in (Implication.EQUIVALENT, Implication.NECESSARY)


type CompilationResult = SolutionProgram | Refusal
