# Claude Opus 5.5, effort 10.
'''The structural classification of an inverse problem, read from the expression and
the kinds of its requirements with no weights and no data.

Four analyses make it up, and each is a pass of
`weight_space.inverse_compiler.processing.compiler_passes`, whose `classify_problem`
runs the four.

- `joint_dependence_of` gives the joint degree of the model output in the decision
  slots, from the rules of `weight_space/registries/operand_degree.py`.
- `symmetry_actions_by_slot` gives the derived symmetry generators that act on each
  slot, from `weight_space.algebra.symmetry_derivation`.
- `analyse_slot` finds the operations that read a decision slot and pulls the
  requirement to keep their result back to a constraint on the slot, through
  `weight_space/inverse_compiler/registries/preservation_pullback.py`.
- `problem_class_of` combines the joint degree with the form of every requirement
  from `weight_space/inverse_compiler/registries/requirement_forms.py`.

The classification holds no wire and no axis, so the classifications of two
expressions can be compared with `==`.

The note is `obsidian/06-practice/research/Compositional Inverse Compiler.md`.
'''
from dataclasses import dataclass
from enum import Enum

import data_structure.Category as cat
import graphs.data_structure.Hypergraph as hg
import para.data_structure.Para as para
import para.processing.show_grabbed_parameters as show_grabbed_parameters
import weight_space.algebra.affine_slots as affine_slots
import weight_space.algebra.joint_slot_degree as joint_slot_degree
import weight_space.algebra.symmetry_derivation as symmetry_derivation
import weight_space.inverse_compiler.registries.preservation_pullback as preservation_pullback
import weight_space.inverse_compiler.registries.requirement_forms as requirement_forms
import weight_space.registries.operand_degree as operand_degree

type SymmetryAction = tuple[str, int, str]


class ProblemClass(Enum):
    LINEAR_LEAST_NORM = 'affine equalities on outputs jointly affine in the decision slots'
    STAGED_KEY_ORTHOGONAL = ('affine equalities on outputs nonlinear in the decision '
                             'slots, with a decision slot read at a key it does not reach')
    CONVEX_IN_SLOTS = ('inequalities or convex constraints on outputs jointly affine in '
                       'the decision slots')
    NONCONVEX = 'inequalities or convex constraints on outputs nonlinear in the decision slots'
    NO_ISOLATED_SLOT = ('affine equalities on outputs nonlinear in the decision slots, '
                        'with no decision slot read at a key it does not reach')


class NotOneModelOutput(ValueError):
    '''A model whose codomain holds a number of wires other than one.'''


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


@dataclass(frozen=True)
class ParametrisedGraph:
    graph: hg.Hypergraph
    leaves: tuple[hg.HypergraphRoot, ...]
    output: hg.HypergraphObject


def parametrised_graph(model: cat.Morphism) -> ParametrisedGraph:
    graph = hg.Multigraph.from_morphism(show_grabbed_parameters.grab_parameters(model))
    if len(graph.cod) != 1:
        raise NotOneModelOutput(f'the model has {len(graph.cod)} outputs')
    return ParametrisedGraph(graph=graph,
                             leaves=affine_slots.leaves_in_dependency_order(graph),
                             output=graph.cod[0])


def joint_dependence_of(parametrised: ParametrisedGraph,
                        decision_slots: frozenset[str]) -> JointDependenceSummary:
    classification = joint_slot_degree.classify_joint_dependence(
        parametrised.graph, parametrised.output, decision_slots)
    return JointDependenceSummary(dependence=classification.dependence,
                                  total_degree=classification.total_degree,
                                  cross_terms=classification.cross_terms)


def symmetry_actions_by_slot(
        parametrised: ParametrisedGraph) -> dict[str, tuple[SymmetryAction, ...]]:
    actions: dict[str, list[SymmetryAction]] = {}
    for generator in symmetry_derivation.derive_symmetries(parametrised.graph):
        for transform in generator.slot_transforms:
            actions.setdefault(transform.slot, []).append(
                (generator.kind.value, transform.position, transform.action.value))
    return {slot: tuple(sorted(slot_actions)) for slot, slot_actions in actions.items()}


def slot_readers(parametrised: ParametrisedGraph,
                 slot_name: str) -> tuple[tuple[hg.HypergraphRoot, int], ...]:
    grabbed = {leaf.cod[0] for leaf in parametrised.leaves
               if isinstance(leaf.wraps, para.Grab)
               and affine_slots.slot_name(leaf.wraps.tape) == slot_name}
    return tuple((leaf, position) for leaf in parametrised.leaves
                 for position, wire in enumerate(leaf.dom) if wire in grabbed)


def slots_reaching_wire(parametrised: ParametrisedGraph, wire: hg.HypergraphObject,
                        slots: frozenset[str]) -> tuple[str, ...]:
    return tuple(sorted(
        slot for slot in slots
        if joint_slot_degree.wire_degrees_on_slots(
            parametrised.graph, parametrised.leaves, frozenset({slot}))[wire]
        != operand_degree.CONSTANT))


def analyse_slot(parametrised: ParametrisedGraph, slot_name: str,
                 decision_slots: frozenset[str],
                 symmetry_actions: dict[str, tuple[SymmetryAction, ...]]) -> SlotAnalysis:
    own_degrees = joint_slot_degree.wire_degrees_on_slots(
        parametrised.graph, parametrised.leaves, frozenset({slot_name}))
    output_degree = own_degrees[parametrised.output]
    is_affine = (isinstance(output_degree, operand_degree.PolynomialDegree)
                 and output_degree.total_degree() <= 1)
    readers = slot_readers(parametrised, slot_name)
    pullback, refusal, key_reached_by = None, None, ()
    key_is_model_input, downstream_is_identity = False, False
    reader_operator = ', '.join(sorted({type(leaf.wraps.operator).__name__
                                        for leaf, _ in readers
                                        if isinstance(leaf.wraps, cat.Broadcasted)}))
    if len(readers) != 1 or not isinstance(readers[0][0].wraps, cat.Broadcasted):
        refusal = f'the slot is read by {len(readers)} operations, where one is required'
    else:
        reader, position = readers[0]
        try:
            pullback = preservation_pullback.pullback_rule_for(reader.wraps)(
                reader.wraps, position, tuple(own_degrees[wire] for wire in reader.dom))
        except preservation_pullback.NoPullbackRule as error:
            refusal = str(error)
        if pullback is not None:
            key = reader.dom[pullback.key_position]
            key_reached_by = slots_reaching_wire(parametrised, key,
                                                 decision_slots - {slot_name})
            key_is_model_input = key in parametrised.graph.dom
            downstream_is_identity = reader.cod[0] == parametrised.output
    return SlotAnalysis(
        slot_name=slot_name, is_affine_at_output=is_affine, reader_count=len(readers),
        reader_operator=reader_operator, pullback=pullback, pullback_refusal=refusal,
        key_reached_by=key_reached_by, key_is_model_input=key_is_model_input,
        downstream_is_identity=downstream_is_identity,
        symmetry_actions=symmetry_actions.get(slot_name, ()))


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

