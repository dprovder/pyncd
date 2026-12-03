# Claude Opus 5.5, effort 10.
'''Deriving the exact parameter symmetries of a grabbed model from per-operator rules.

A symmetry is found by inserting a transformation `g` followed by its inverse on
one position of an internal wire. The wire's value becomes `g` applied to the
old value along that position. The producer of the wire must then produce the
transformed value, and every consumer must accept it. The rules of
`weight_space/registries/symmetry_rules.py` say, for each operation, which other
positions must carry the transformation, and with which action. `close_orbit`
visits those positions until every one of them is written by a `Grab`, where the
slot absorbs the transformation, or until a rule fails or the transformation
reaches an input or an output of the model, which a symmetry cannot change.
The positions visited are the orbit of the generator.

A generator may vary along other positions of its wire, as the invertible map
between the query and key weights of attention varies with the head. Every other
position of the starting wire is a candidate index of the generator. A candidate
survives when every wire of the orbit carries it at one position and every
operation of the orbit reads it with one index variable. A candidate that fails
is removed and the orbit is closed again.

The generators are parametric: each rule holds for every input, so a generator
holds for every input and every magnitude of the parameters. A translation along
the normalised index of a softmax is tried at every softmax operand.
`translation_findings` reports where such a translation is produced from the
parameters and, where it is not, the rule that refused it.

`obsidian/06-practice/research/weight-space-programming.md` states the question.
'''
from __future__ import annotations
from collections.abc import Iterator
from dataclasses import dataclass

import algebra.einops_simplification as einops_simplification
import data_structure.Category as cat
import data_structure.Operators as ops
import graphs.data_structure.Hypergraph as hg
import para.data_structure.Para as para
import weight_space.algebra.affine_slots as affine_slots
import weight_space.registries.symmetry_rules as symmetry_rules

GroupKind = symmetry_rules.GroupKind
SlotAction = symmetry_rules.SlotAction

KINDS_CONTAINING: dict[GroupKind, tuple[GroupKind, ...]] = {
    GroupKind.PERMUTATION: (GroupKind.ORTHOGONAL, GroupKind.GENERAL_LINEAR),
    GroupKind.POSITIVE_SCALING: (GroupKind.GENERAL_LINEAR,),
    GroupKind.ORTHOGONAL: (GroupKind.GENERAL_LINEAR,),
    GroupKind.GENERAL_LINEAR: (),
    GroupKind.TRANSLATION: (),
}

type WirePosition = tuple[hg.HypergraphObject, int]


class GeneratorFails(Exception):
    '''A transformation that some operation of its orbit cannot pass on, or
    that reaches an input or an output of the model.'''


class IndexFails(Exception):
    '''A candidate index of a generator that some wire or operation of the
    orbit does not carry.'''

    def __init__(self, index: int, reason: str) -> None:
        super().__init__(reason)
        self.index = index


@dataclass(frozen=True)
class SlotTransform:
    '''The map applied to the weight of `slot` along `position`. The map
    varies along `index_positions` of the weight, given in the order of the
    generator's `index_positions`.'''
    slot: str
    position: int
    action: SlotAction
    index_positions: tuple[int, ...]


@dataclass(frozen=True)
class SymmetryGenerator:
    kind: GroupKind
    wire: hg.HypergraphObject
    position: int
    index_positions: tuple[int, ...]
    slot_transforms: tuple[SlotTransform, ...]
    orbit: frozenset[WirePosition]

    def describe(self) -> str:
        transforms = ', '.join(
            f'{t.slot}[{t.position}] by {t.action.value}'
            + (f' per {t.index_positions}' if t.index_positions else '')
            for t in self.slot_transforms)
        return f'{self.kind.value} on {transforms}'


@dataclass(frozen=True)
class TranslationFinding:
    wire: hg.HypergraphObject
    position: int
    generator: SymmetryGenerator | None
    refusal: str | None


@dataclass(frozen=True)
class ModelWiring:
    graph: hg.Hypergraph
    leaves: tuple[hg.HypergraphRoot, ...]
    producers: dict[hg.HypergraphObject, hg.HypergraphRoot]
    consumers: dict[hg.HypergraphObject, tuple[tuple[hg.HypergraphRoot, int], ...]]

    @classmethod
    def of(cls, graph: hg.Hypergraph) -> ModelWiring:
        leaves = affine_slots.leaves_in_dependency_order(graph)
        consumers: dict[hg.HypergraphObject, list[tuple[hg.HypergraphRoot, int]]] = {}
        for leaf in leaves:
            for operand_index, wire in enumerate(leaf.dom):
                consumers.setdefault(wire, []).append((leaf, operand_index))
        return cls(
            graph=graph, leaves=leaves,
            producers={wire: leaf for leaf in leaves for wire in leaf.cod},
            consumers={wire: tuple(sites) for wire, sites in consumers.items()})

    def internal_wires(self) -> tuple[hg.HypergraphObject, ...]:
        '''The results of every operation that is not a `Grab`, apart from the
        outputs of the model.'''
        return tuple(wire for leaf in self.leaves
                     if isinstance(leaf.wraps, cat.Broadcasted)
                     for wire in leaf.cod if wire not in self.graph.cod)


def rank_of(wire: hg.HypergraphObject) -> int:
    return len(wire.obj.shape())


def wire_at(leaf: hg.HypergraphRoot,
            occurrence: symmetry_rules.Occurrence) -> hg.HypergraphObject:
    if occurrence.side is symmetry_rules.OccurrenceSide.RESULT:
        return leaf.cod[0]
    return leaf.dom[occurrence.operand_index]


@dataclass
class OrbitState:
    '''The positions reached so far, with their actions, and the position at
    which each wire carries each candidate index.'''
    kind: GroupKind
    candidate_indices: tuple[int, ...]
    actions: dict[WirePosition, SlotAction]
    index_positions: dict[hg.HypergraphObject, dict[int, int]]
    pending: list[WirePosition]
    applied: set[tuple[hg.HypergraphRoot, object]]

    def reach(self, wire_position: WirePosition, action: SlotAction) -> None:
        if self.kind in (GroupKind.PERMUTATION, GroupKind.ORTHOGONAL):
            action = SlotAction.TRANSFORM
        known = self.actions.get(wire_position)
        if known is not None and known is not action:
            raise GeneratorFails(
                f'position {wire_position[1]} of a wire is reached with {known.value} '
                f'and with {action.value}')
        if known is None:
            self.actions[wire_position] = action
            self.pending.append(wire_position)

    def transformed_positions(self, wire: hg.HypergraphObject) -> set[int]:
        return {position for (w, position) in self.actions if w == wire}


def apply_rule_at(state: OrbitState, leaf: hg.HypergraphRoot,
                  arrival: symmetry_rules.Occurrence) -> None:
    broadcasted = leaf.wraps
    indices = symmetry_rules.OperationIndices.of(broadcasted)
    variable = indices.variable_at(arrival)
    if (leaf, variable.label) in state.applied:
        return
    state.applied.add((leaf, variable.label))
    arriving_wire = wire_at(leaf, arrival)
    rule = symmetry_rules.symmetry_rule_for(broadcasted)
    try:
        outcome = rule(broadcasted, indices, arrival, state.kind,
                       state.actions[(arriving_wire, arrival.position)])
    except symmetry_rules.SymmetryRuleFails as failure:
        raise GeneratorFails(str(failure)) from failure
    for transformed in outcome.transformed:
        state.reach((wire_at(leaf, transformed.occurrence),
                     transformed.occurrence.position), transformed.action)
    carry_indices(state, leaf, indices, arrival, outcome, variable)


def carry_indices(
    state: OrbitState, leaf: hg.HypergraphRoot,
    indices: symmetry_rules.OperationIndices, arrival: symmetry_rules.Occurrence,
    outcome: symmetry_rules.RuleOutcome,
    transformed_variable: einops_simplification.IndexVariable,
) -> None:
    arriving_positions = state.index_positions.get(wire_at(leaf, arrival), {})
    for index, arriving_position in arriving_positions.items():
        index_variable = indices.variable_at(symmetry_rules.Occurrence(
            arrival.side, arrival.operand_index, arriving_position))
        if index_variable == transformed_variable:
            raise IndexFails(index, f'{symmetry_rules.operator_name(leaf.wraps)} reads the index '
                                    'and the transformed position as one')
        if outcome.index_must_be_degree and not symmetry_rules.is_degree(index_variable):
            raise IndexFails(index, f'{symmetry_rules.operator_name(leaf.wraps)} mixes values along the index')
        for transformed in outcome.transformed:
            occurrence = transformed.occurrence
            wire = wire_at(leaf, occurrence)
            positions = indices.positions_in(
                occurrence.side, occurrence.operand_index, index_variable)
            if len(positions) != 1:
                raise IndexFails(index, f'a wire of {symmetry_rules.operator_name(leaf.wraps)} carries '
                                        f'the index at {len(positions)} positions')
            position = positions[0].position
            known = state.index_positions.setdefault(wire, {}).get(index)
            if (known is not None and known != position) or (
                    position in state.transformed_positions(wire)):
                raise IndexFails(index, 'the index meets the transformed positions')
            state.index_positions[wire][index] = position


def reach_every_read_of_slot(state: OrbitState, wiring: ModelWiring,
                             wire_position: WirePosition) -> None:
    '''A slot grabbed more than once, a tied weight or a weight applied twice, is
    one parameter, so a transformation of one of its grabbed wires is a
    transformation of every other grabbed wire of the slot at the same position.'''
    wire, position = wire_position
    slot = affine_slots.slot_name(wiring.producers[wire].wraps.tape)
    for leaf in wiring.leaves:
        if (isinstance(leaf.wraps, para.Grab) and leaf.cod[0] != wire
                and affine_slots.slot_name(leaf.wraps.tape) == slot):
            state.reach((leaf.cod[0], position), state.actions[wire_position])


def visit(state: OrbitState, wiring: ModelWiring, wire_position: WirePosition) -> None:
    wire, position = wire_position
    if wire in wiring.graph.dom:
        raise GeneratorFails('the transformation reaches an input of the model')
    if wire in wiring.graph.cod:
        raise GeneratorFails('the transformation reaches an output of the model')
    producer = wiring.producers[wire]
    if isinstance(producer.wraps, cat.Broadcasted):
        apply_rule_at(state, producer, symmetry_rules.Occurrence(
            symmetry_rules.OccurrenceSide.RESULT, 0, position))
    elif isinstance(producer.wraps, para.Grab):
        reach_every_read_of_slot(state, wiring, wire_position)
    else:
        raise GeneratorFails(f'no symmetry rule for {type(producer.wraps).__qualname__}')
    for consumer, operand_index in wiring.consumers.get(wire, ()):
        apply_rule_at(state, consumer, symmetry_rules.Occurrence(
            symmetry_rules.OccurrenceSide.OPERAND, operand_index, position))


def close_orbit_with_indices(
    wiring: ModelWiring, wire: hg.HypergraphObject, position: int,
    kind: GroupKind, candidate_indices: tuple[int, ...],
) -> SymmetryGenerator:
    state = OrbitState(
        kind=kind, candidate_indices=candidate_indices, actions={},
        index_positions={wire: {index: index for index in candidate_indices}},
        pending=[], applied=set())
    state.reach((wire, position), SlotAction.TRANSFORM)
    while state.pending:
        visit(state, wiring, state.pending.pop())
    return generator_from_orbit(wiring, state, wire, position)


def close_orbit(
    wiring: ModelWiring, wire: hg.HypergraphObject, position: int, kind: GroupKind,
) -> SymmetryGenerator:
    '''The generator of `kind` started at `position` of `wire`, with every
    index it can vary along, or `GeneratorFails`.'''
    candidates = tuple(p for p in range(rank_of(wire)) if p != position)
    while True:
        try:
            return close_orbit_with_indices(wiring, wire, position, kind, candidates)
        except IndexFails as failure:
            candidates = tuple(c for c in candidates if c != failure.index)


def generator_from_orbit(wiring: ModelWiring, state: OrbitState,
                         wire: hg.HypergraphObject, position: int) -> SymmetryGenerator:
    slot_transforms = tuple(sorted(
        (SlotTransform(
            slot=affine_slots.slot_name(wiring.producers[w].wraps.tape),
            position=p, action=action,
            index_positions=tuple(state.index_positions[w][index]
                                  for index in state.candidate_indices))
         for (w, p), action in state.actions.items()
         if isinstance(wiring.producers[w].wraps, para.Grab)),
        key=lambda transform: (transform.slot, transform.position)))
    return SymmetryGenerator(
        kind=state.kind, wire=wire, position=position,
        index_positions=state.candidate_indices,
        slot_transforms=slot_transforms, orbit=frozenset(state.actions))


def candidate_generators(wiring: ModelWiring) -> Iterator[SymmetryGenerator]:
    for wire in wiring.internal_wires():
        for position in range(rank_of(wire)):
            for kind in symmetry_rules.LINEAR_KINDS:
                try:
                    yield close_orbit(wiring, wire, position, kind)
                except GeneratorFails:
                    continue


def maximal_generators(
    generators: tuple[SymmetryGenerator, ...],
) -> tuple[SymmetryGenerator, ...]:
    '''One generator per orbit and kind, leaving out a kind whose group lies
    inside the group of another kind found on the same orbit.'''
    kinds_by_orbit: dict[frozenset[WirePosition], set[GroupKind]] = {}
    for generator in generators:
        kinds_by_orbit.setdefault(generator.orbit, set()).add(generator.kind)
    kept: dict[tuple[frozenset[WirePosition], GroupKind], SymmetryGenerator] = {}
    for generator in generators:
        larger = set(KINDS_CONTAINING[generator.kind]) & kinds_by_orbit[generator.orbit]
        if not larger:
            kept.setdefault((generator.orbit, generator.kind), generator)
    return tuple(kept.values())


def derive_symmetries(graph: hg.Hypergraph) -> tuple[SymmetryGenerator, ...]:
    '''The parametric symmetry generators of `graph` under the linear kinds.'''
    return maximal_generators(tuple(candidate_generators(ModelWiring.of(graph))))


def derive_symmetries_of_model[L, M: cat.Morphism](
    model: cat.ProdCategory[L, M],
) -> tuple[SymmetryGenerator, ...]:
    return derive_symmetries(hg.Multigraph.from_morphism(model))


def softmax_operand_positions(wiring: ModelWiring) -> Iterator[WirePosition]:
    for leaf in wiring.leaves:
        if (isinstance(leaf.wraps, cat.Broadcasted)
                and isinstance(leaf.wraps.operator, ops.SoftMax)):
            indices = symmetry_rules.OperationIndices.of(leaf.wraps)
            for position, variable in enumerate(indices.operands[0]):
                if not symmetry_rules.is_degree(variable):
                    yield leaf.dom[0], position


def translation_findings(graph: hg.Hypergraph) -> tuple[TranslationFinding, ...]:
    '''For each normalised position of each softmax operand, the translation
    generator produced from the parameters, or the reason none is.'''
    wiring = ModelWiring.of(graph)
    findings = []
    for wire, position in softmax_operand_positions(wiring):
        try:
            generator = close_orbit(wiring, wire, position, GroupKind.TRANSLATION)
            findings.append(TranslationFinding(wire, position, generator, None))
        except GeneratorFails as failure:
            findings.append(TranslationFinding(wire, position, None, str(failure)))
    return tuple(findings)


class NoGrabOfSlot(ValueError):
    '''A slot name that no `Grab` of the model reads.'''


def refusal_at_slot(graph: hg.Hypergraph, slot: str, position: int,
                    kind: GroupKind) -> str | None:
    '''None when a generator of `kind` acts on `position` of the weight of
    `slot`, and otherwise the reason the rules give for refusing it.'''
    wiring = ModelWiring.of(graph)
    grabbed_wires = [leaf.cod[0] for leaf in wiring.leaves
                     if isinstance(leaf.wraps, para.Grab)
                     and affine_slots.slot_name(leaf.wraps.tape) == slot]
    if not grabbed_wires:
        raise NoGrabOfSlot(f'no Grab reads the slot {slot}')
    try:
        close_orbit(wiring, grabbed_wires[0], position, kind)
    except GeneratorFails as failure:
        return str(failure)
    return None
