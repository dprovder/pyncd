# Claude Opus 5.5, effort 10.
'''The weight-space inverse problem: a parametrised model, the slots that may change,
the requirements on its outputs and the behaviour it has to keep.

The model is an expression before `show_grabbed_parameters.grab_parameters`, so the
slots are the names that function gives the grabbed weights. The decision slots are
the slots open to change by a solution. Every other slot is held at its value in
`weights`. A requirement states what the outputs must satisfy at given inputs, and a
preservation states which present behaviour must survive. The kind of each one is
read by `weight_space.inverse_compiler.registries.requirement_forms`.

The note is `obsidian/06-practice/research/Compositional Inverse Compiler.md`.
'''
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum

import torch

import data_structure.Category as cat

type ModelInputs = tuple[torch.Tensor, ...]
type SlotWeights = dict[str, torch.Tensor]


class RequirementKind(Enum):
    EXACT_OUTPUT_EQUALITY = 'exact output equality'
    PARTIAL_OUTPUT_CONSTRAINT = 'partial output constraint'
    RANKING_MARGIN = 'ranking or margin constraint'
    PROBABILITY = 'probability constraint'
    DISTRIBUTIONAL_SIMILARITY = 'distributional similarity'
    INVARIANCE_OR_EQUIVARIANCE = 'invariance or equivariance'
    PRESERVATION_ON_SAMPLES = 'preservation over sampled inputs'
    PRESERVATION_ON_DOMAIN = 'preservation over the whole domain'


class Objective(Enum):
    LEAST_CHANGE_NORM = 'least Frobenius norm of the change of the decision slots'
    LEAST_CHANGE_NORM_IN_BALANCED_GAUGE = ('least Frobenius norm of the change, measured at '
                                           'the balanced point of every positive-scaling '
                                           'orbit')


@dataclass(frozen=True, eq=False)
class ExactOutputEquality:
    '''The whole output at each of `inputs` equals the matching entry of `targets`.'''
    inputs: tuple[ModelInputs, ...]
    targets: tuple[torch.Tensor, ...]
    kind = RequirementKind.EXACT_OUTPUT_EQUALITY


@dataclass(frozen=True, eq=False)
class PartialOutputConstraint:
    '''The output entries at the flat indices `selected_entries[i]` of the output at
    `inputs[i]` equal `targets[i]`, and the other entries are free.'''
    inputs: tuple[ModelInputs, ...]
    selected_entries: tuple[torch.Tensor, ...]
    targets: tuple[torch.Tensor, ...]
    kind = RequirementKind.PARTIAL_OUTPUT_CONSTRAINT


@dataclass(frozen=True, eq=False)
class RankingMargin:
    '''At `inputs[i]` the output entry `preferred_entries[i]` exceeds every entry of
    `competing_entries[i]` by at least `margin`.'''
    inputs: tuple[ModelInputs, ...]
    preferred_entries: tuple[int, ...]
    competing_entries: tuple[torch.Tensor, ...]
    margin: float
    kind = RequirementKind.RANKING_MARGIN


@dataclass(frozen=True, eq=False)
class ProbabilityBound:
    '''At `inputs[i]` the softmax of the output gives entry `entries[i]` a
    probability of at least `lowest_probability`.'''
    inputs: tuple[ModelInputs, ...]
    entries: tuple[int, ...]
    lowest_probability: float
    kind = RequirementKind.PROBABILITY


@dataclass(frozen=True, eq=False)
class DistributionalSimilarity:
    '''At `inputs[i]` the Kullback–Leibler divergence from
    `reference_distributions[i]` to the softmax of the output is at most
    `largest_divergence`.'''
    inputs: tuple[ModelInputs, ...]
    reference_distributions: tuple[torch.Tensor, ...]
    largest_divergence: float
    kind = RequirementKind.DISTRIBUTIONAL_SIMILARITY


@dataclass(frozen=True, eq=False)
class Equivariance:
    '''At each of `inputs` the output at `input_action(x)` equals `output_action`
    applied to the output at `x`. An invariance has the identity as
    `output_action`.'''
    inputs: tuple[ModelInputs, ...]
    input_action: Callable[[ModelInputs], ModelInputs]
    output_action: Callable[[torch.Tensor], torch.Tensor]
    kind = RequirementKind.INVARIANCE_OR_EQUIVARIANCE


@dataclass(frozen=True, eq=False)
class PreservationOnSamples:
    '''The output at each of `inputs` keeps its present value.'''
    inputs: tuple[ModelInputs, ...]
    kind = RequirementKind.PRESERVATION_ON_SAMPLES


@dataclass(frozen=True, eq=False)
class PreservationOnDomain:
    '''The output keeps its present value at every input whose rows lie in the row
    span of `domain_basis`, which is a linear subspace of the input space of the
    model's first input. `witness_count` inputs of that subspace are drawn to bound
    the span of a key from below.'''
    domain_basis: torch.Tensor
    rows_per_input: int
    witness_count: int
    kind = RequirementKind.PRESERVATION_ON_DOMAIN

    def witnesses(self, generator: torch.Generator) -> tuple[ModelInputs, ...]:
        return tuple(
            (torch.randn(self.rows_per_input, self.domain_basis.shape[0],
                         dtype=self.domain_basis.dtype, generator=generator)
             @ self.domain_basis,)
            for _ in range(self.witness_count))


type Requirement = (ExactOutputEquality | PartialOutputConstraint | RankingMargin
                    | ProbabilityBound | DistributionalSimilarity | Equivariance)
type Preservation = (PreservationOnSamples | PreservationOnDomain | Equivariance
                     | DistributionalSimilarity)


@dataclass(frozen=True, eq=False)
class Specification:
    requirements: tuple[Requirement, ...]
    preservations: tuple[Preservation, ...]
    objective: Objective = Objective.LEAST_CHANGE_NORM

    def requirement_kinds(self) -> tuple[RequirementKind, ...]:
        return tuple(requirement.kind for requirement in self.requirements)

    def preservation_kinds(self) -> tuple[RequirementKind, ...]:
        return tuple(preservation.kind for preservation in self.preservations)


@dataclass(frozen=True, eq=False)
class InverseProblem:
    '''`model` is the expression before grabbing, `sizes` binds its size symbols for
    compilation, and `weights` holds a value for every slot in slot order.'''
    model: cat.Morphism
    decision_slots: frozenset[str]
    specification: Specification
    sizes: dict[str, int]
    weights: SlotWeights
