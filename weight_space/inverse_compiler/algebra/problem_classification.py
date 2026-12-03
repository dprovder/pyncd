# Claude Opus 5.5, effort 10.
'''The structural classification of an inverse problem, read from the expression and
the kinds of its requirements with no weights and no data.

Four analyses make it up, and each is a pass of
`weight_space.inverse_compiler.processing.compiler_passes`, whose `classify_problem`
runs the four.

- `slot_reading.output_classification` gives the joint degree of the model output
  in the decision slots, from the rules of `weight_space/registries/operand_degree.py`
  read through every loop.
- `symmetry_actions_by_slot` gives the derived symmetry generators that act on each
  slot, from `weight_space.algebra.symmetry_derivation`.
- `slot_reading.slot_analysis` finds every operation that reads a decision slot and
  pulls the requirement to keep their results back to a constraint on the slot,
  through `weight_space/inverse_compiler/registries/preservation_pullback.py`, and
  returns the `SlotAnalysis` defined here.
- `problem_class_of` combines the joint degree with the form of every requirement
  from `weight_space/inverse_compiler/registries/requirement_forms.py`.

The classification holds no wire and no axis, so the classifications of two
expressions can be compared with `==`.

The note is `obsidian/06-practice/research/Compositional Inverse Compiler.md`.
'''
from dataclasses import dataclass
from enum import Enum

import graphs.data_structure.Hypergraph as hg
import weight_space.algebra.joint_slot_degree as joint_slot_degree
import weight_space.algebra.symmetry_derivation as symmetry_derivation
import weight_space.inverse_compiler.registries.preservation_pullback as preservation_pullback
import weight_space.inverse_compiler.registries.requirement_forms as requirement_forms

type SymmetryAction = tuple[str, int, str]


class ProblemClass(Enum):
    LINEAR_LEAST_NORM = 'affine equalities on outputs jointly affine in the decision slots'
    STAGED_KEY_ORTHOGONAL = ('affine equalities on outputs nonlinear in the decision '
                             'slots, with a decision slot that has a pullback rule at '
                             'every read')
    CONVEX_IN_SLOTS = ('inequalities or convex constraints on outputs jointly affine in '
                       'the decision slots')
    NONCONVEX = 'inequalities or convex constraints on outputs nonlinear in the decision slots'
    NO_ISOLATED_SLOT = ('affine equalities on outputs nonlinear in the decision slots, '
                        'with no decision slot that has a pullback rule at every read')


@dataclass(frozen=True)
class SlotAnalysis:
    '''`key_reached_by` names the other decision slots whose change reaches the key,
    which a staged program changes first.'''
    slot_name: str
    is_affine_at_output: bool
    reader_count: int
    reader_operator: str
    pullback: preservation_pullback.KeyOrthogonality | None
    pullback_refusal: str | None
    key_reached_by: tuple[str, ...]
    key_is_model_input: bool
    downstream_is_identity: bool
    symmetry_actions: tuple[SymmetryAction, ...]

    def is_isolated(self) -> bool:
        return self.pullback is not None


@dataclass(frozen=True)
class JointDependenceSummary:
    dependence: joint_slot_degree.JointDependence
    total_degree: int | None
    cross_terms: frozenset[frozenset[str]]


@dataclass(frozen=True)
class ProblemClassification:
    decision_slots: tuple[str, ...]
    joint_dependence: JointDependenceSummary
    slot_analyses: tuple[SlotAnalysis, ...]
    requirement_forms: tuple[requirement_forms.OutputConstraintForm, ...]
    preservation_forms: tuple[requirement_forms.OutputConstraintForm, ...]
    problem_class: ProblemClass

    def analysis_of(self, slot_name: str) -> SlotAnalysis:
        return next(analysis for analysis in self.slot_analyses
                    if analysis.slot_name == slot_name)

    def affine_output_slot(self) -> SlotAnalysis | None:
        return next((analysis for analysis in self.slot_analyses
                     if analysis.is_isolated() and analysis.is_affine_at_output
                     and analysis.downstream_is_identity), None)

    def upstream_slots(self) -> tuple[SlotAnalysis, ...]:
        '''The isolated decision slots whose result reaches the output through
        further operations, the slots reached by fewest others first.'''
        return tuple(sorted((analysis for analysis in self.slot_analyses
                             if analysis.is_isolated()
                             and not analysis.downstream_is_identity),
                            key=lambda analysis: (len(analysis.key_reached_by),
                                                  analysis.slot_name)))


def symmetry_actions_by_slot(graph: hg.Hypergraph) -> dict[str, tuple[SymmetryAction, ...]]:
    actions: dict[str, list[SymmetryAction]] = {}
    for generator in symmetry_derivation.derive_symmetries(graph):
        for transform in generator.slot_transforms:
            actions.setdefault(transform.slot, []).append(
                (generator.kind.value, transform.position, transform.action.value))
    return {slot: tuple(sorted(slot_actions)) for slot, slot_actions in actions.items()}


def problem_class_of(dependence: JointDependenceSummary,
                     analyses: tuple[SlotAnalysis, ...],
                     forms: tuple[requirement_forms.OutputConstraintForm, ...]) -> ProblemClass:
    is_jointly_affine = dependence.dependence in (
        joint_slot_degree.JointDependence.JOINTLY_AFFINE,
        joint_slot_degree.JointDependence.CONSTANT)
    only_equalities = all(form is requirement_forms.OutputConstraintForm.AFFINE_EQUALITY
                          for form in forms)
    if not only_equalities:
        return ProblemClass.CONVEX_IN_SLOTS if is_jointly_affine else ProblemClass.NONCONVEX
    if is_jointly_affine:
        return ProblemClass.LINEAR_LEAST_NORM
    if any(analysis.is_isolated() for analysis in analyses):
        return ProblemClass.STAGED_KEY_ORTHOGONAL
    return ProblemClass.NO_ISOLATED_SLOT

