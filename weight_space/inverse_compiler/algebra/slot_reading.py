# Claude Opus 5.5, effort 10.
'''Every operation that reads a decision slot, in a graph that may hold loop blocks,
and the pullback of preservation onto the slot through all of them.

`affine_slots.leaves_in_dependency_order` refuses a block repeated more than once,
so the degree pass of `weight_space.algebra.joint_slot_degree` cannot read the
recurrences of `linear_attention/`. `wire_degrees_through_loops` applies the same
rules of `weight_space/registries/operand_degree.py` and treats a loop as follows. A
loop variable is a value written to a tape slot by a `Para.Drop` or a
`Para.StreamDrop` and read back by a `Para.StreamGrab`. Its degree is the join of
every value written to that slot, and the body is walked again until the join stops
changing. A join that is still changing after `LOOP_WALK_LIMIT` walks is set to
nonlinear, which is an upper bound like every other degree here.

`slot_reading` collects the operations reading a slot. A parameter array, a
`Linear` whose result is its weight, passes the slot to the readers of its result.
An operation inside a loop is recorded with the loops enclosing it, and occurs once
per iteration. Each reader is pulled back by the rule of
`weight_space/inverse_compiler/registries/preservation_pullback.py`, with the degrees
of its operands in the slot alone. The slot is isolated when every reader has a
rule and every reader contracts the same positions of the slot. A change orthogonal
to the keys of every reader then keeps the result of every reader, so the
restriction is sufficient for keeping every protected output, as it is for one
reader.

A key may depend on the slot, as the state of an Elman loop depends on its
recurrent weight, or as the second of two reads in sequence depends on the first.
The restriction is then sufficient by induction over the order of the reads, with
every key read from the unedited model, as
`weight_space/inverse_compiler/registries/preservation_pullback.py` states. The
induction needs each key computed before its read, so a read whose other operand is
the slot itself, or a parameter array of it, is refused.

The note is `obsidian/06-practice/research/Compositional Inverse Compiler.md`.
'''
from collections.abc import Iterator
from dataclasses import dataclass

import advanced_axis_dynamics.data_structure.Operators as aops
import data_structure.Category as cat
import data_structure.Numeric as nm
import data_structure.Operators as ops
import graphs.data_structure.Hypergraph as hg
import para.data_structure.Para as para
import weight_space.algebra.affine_slots as affine_slots
import weight_space.algebra.joint_slot_degree as joint_slot_degree
import weight_space.inverse_compiler.algebra.problem_classification as problem_classification
import weight_space.inverse_compiler.registries.preservation_pullback as preservation_pullback
import weight_space.registries.operand_degree as operand_degree

LOOP_WALK_LIMIT = 4
OUTER_WALK_LIMIT = 4

type WireDegrees = dict[hg.HypergraphObject, operand_degree.WireDegree]


@operand_degree.register_operand_degree_rule(aops.CovariantView)
def scattered_degree_rule(target: cat.Broadcasted,
                          degrees: tuple[operand_degree.WireDegree, ...]
                          ) -> operand_degree.WireDegree:
    '''A covariant view writes its operand at the positions its reindexing names and
    the unit elsewhere, which is linear in the operand.'''
    return operand_degree.jointly_linear(degrees)


@operand_degree.register_operand_degree_rule(ops.ConstantOp)
def constant_degree_rule(target: cat.Broadcasted,
                         degrees: tuple[operand_degree.WireDegree, ...]
                         ) -> operand_degree.WireDegree:
    return operand_degree.CONSTANT


def is_loop(block: hg.HypergraphBlock) -> bool:
    return block.block_tag.repetition != nm.Integer(1)


def is_outer_grab(leaf: hg.HypergraphRoot) -> bool:
    return (isinstance(leaf.wraps, para.Grab)
            and isinstance(leaf.wraps.tape, para.OuterTapeSlot))


def units_in_order(graph: hg.Hypergraph,
                   available: set[hg.HypergraphObject]) -> tuple[hg.Hypergraph, ...]:
    '''The leaves and loop blocks of `graph`, descending through blocks repeated once,
    in an order in which each follows the producers of its operands.'''
    pending = list(flat_units(graph))
    ordered: list[hg.Hypergraph] = []
    known = set(available)
    while pending:
        ready = [unit for unit in pending if all(wire in known for wire in unit.dom)]
        if not ready:
            raise ValueError(f'{len(pending)} operations read wires that nothing produces')
        for unit in ready:
            ordered.append(unit)
            known.update(unit.cod)
            pending.remove(unit)
    return tuple(ordered)


def flat_units(graph: hg.Hypergraph) -> Iterator[hg.Hypergraph]:
    match graph:
        case hg.HypergraphRoot():
            yield graph
        case hg.HypergraphBlock() if is_loop(graph):
            yield graph
        case hg.HypergraphBlock(body=body):
            yield from flat_units(body)
        case hg.Multigraph():
            for subgraph in graph.subgraphs():
                yield from flat_units(subgraph)


def joined(first: operand_degree.WireDegree,
           second: operand_degree.WireDegree) -> operand_degree.WireDegree:
    return operand_degree.jointly_linear((first, second))


@dataclass
class DegreeWalk:
    slots: frozenset[str]
    degrees: WireDegrees
    tape_degrees: dict[object, operand_degree.WireDegree]

    def walk(self, graph: hg.Hypergraph, available: set[hg.HypergraphObject]) -> None:
        for unit in units_in_order(graph, available):
            match unit:
                case hg.HypergraphBlock():
                    self.walk_loop(unit)
                case hg.HypergraphRoot():
                    self.walk_leaf(unit)

    def walk_loop(self, block: hg.HypergraphBlock) -> None:
        for walk_index in range(LOOP_WALK_LIMIT + 1):
            before = dict(self.tape_degrees)
            self.walk(block.body, set(block.dom))
            if self.tape_degrees == before:
                return
        for tape in self.tape_degrees:
            if self.tape_degrees[tape] != before.get(tape):
                self.tape_degrees[tape] = operand_degree.NONLINEAR
        self.walk(block.body, set(block.dom))

    def walk_leaf(self, leaf: hg.HypergraphRoot) -> None:
        match leaf.wraps:
            case para.Grab(tape=tape) if isinstance(tape, para.OuterTapeSlot):
                name = affine_slots.slot_name(tape)
                result = (operand_degree.slot_monomial(name) if name in self.slots
                          else operand_degree.CONSTANT)
            case para.CacheGrab():
                result = operand_degree.CONSTANT
            case para.Grab(tape=tape):
                result = self.tape_degrees.get(tape.uid, operand_degree.CONSTANT)
            case para.Drop(tape=tape) | para.StreamDrop(tape=tape):
                self.tape_degrees[tape.uid] = joined(
                    self.tape_degrees.get(tape.uid, operand_degree.CONSTANT),
                    self.degrees[leaf.dom[0]])
                return
            case cat.Broadcasted() as broadcasted:
                rule = operand_degree.operand_degree_rule_for(broadcasted)
                result = rule(broadcasted, tuple(self.degrees[wire] for wire in leaf.dom))
            case other:
                raise operand_degree.NoOperandDegreeRule(
                    f'no operand degree rule for {type(other).__qualname__}')
        self.degrees.update({wire: result for wire in leaf.cod})


def wire_degrees_through_loops(graph: hg.Hypergraph, slots: frozenset[str]) -> WireDegrees:
    walk = DegreeWalk(slots=slots, degrees={wire: operand_degree.CONSTANT
                                            for wire in graph.dom}, tape_degrees={})
    for _ in range(OUTER_WALK_LIMIT):
        before = dict(walk.tape_degrees)
        walk.walk(graph, set(graph.dom))
        if walk.tape_degrees == before:
            break
    return walk.degrees


@dataclass(frozen=True)
class PlacedLeaf:
    leaf: hg.HypergraphRoot
    enclosing_loops: int


def placed_leaves(graph: hg.Hypergraph, loops: int = 0) -> Iterator[PlacedLeaf]:
    match graph:
        case hg.HypergraphRoot():
            yield PlacedLeaf(graph, loops)
        case hg.HypergraphBlock(body=body):
            yield from placed_leaves(body, loops + int(is_loop(graph)))
        case hg.Multigraph():
            for subgraph in graph.subgraphs():
                yield from placed_leaves(subgraph, loops)


@dataclass(frozen=True)
class SlotReader:
    '''An operation reading the slot at `slot_position`, inside `enclosing_loops`
    loop blocks, and its pullback.'''
    leaf: hg.HypergraphRoot
    slot_position: int
    enclosing_loops: int
    orthogonality: preservation_pullback.KeyOrthogonality | None
    refusal: str | None


@dataclass(frozen=True)
class SlotReading:
    '''Every reader of a slot. `refusal` is `None` exactly when the slot is
    isolated: every reader has a rule and every rule contracts the same positions.'''
    slot_name: str
    readers: tuple[SlotReader, ...]
    refusal: str | None

    def is_isolated(self) -> bool:
        return self.refusal is None

    def is_in_loop(self) -> bool:
        return any(reader.enclosing_loops for reader in self.readers)

    def key_reaches_slot(self) -> bool:
        return any(reader.orthogonality is not None and reader.orthogonality.key_reaches_slot
                   for reader in self.readers)

    def key_wires(self) -> tuple[hg.HypergraphObject, ...]:
        return tuple(reader.leaf.dom[position] for reader in self.readers
                     if reader.orthogonality is not None
                     for position in reader.orthogonality.key_positions)


def readers_of_wires(leaves: tuple[PlacedLeaf, ...],
                     wires: frozenset[hg.HypergraphObject]
                     ) -> Iterator[tuple[PlacedLeaf, int]]:
    for placed in leaves:
        if isinstance(placed.leaf.wraps, cat.Broadcasted):
            for position, wire in enumerate(placed.leaf.dom):
                if wire in wires:
                    yield placed, position


def slot_reading(graph: hg.Hypergraph, slot_name: str) -> SlotReading:
    leaves = tuple(placed_leaves(graph))
    degrees = wire_degrees_through_loops(graph, frozenset({slot_name}))
    grabbed = frozenset(placed.leaf.cod[0] for placed in leaves
                        if is_outer_grab(placed.leaf)
                        and affine_slots.slot_name(placed.leaf.wraps.tape) == slot_name)
    slot_wires = set(grabbed)
    pending = list(readers_of_wires(leaves, grabbed))
    readers: list[SlotReader] = []
    while pending:
        placed, position = pending.pop(0)
        target = placed.leaf.wraps
        try:
            orthogonality = preservation_pullback.pullback_rule_for(target)(
                target, position, tuple(degrees[wire] for wire in placed.leaf.dom))
            readers.append(SlotReader(placed.leaf, position, placed.enclosing_loops,
                                      orthogonality, None))
        except preservation_pullback.ParameterArrayReader:
            slot_wires.update(placed.leaf.cod)
            pending.extend(readers_of_wires(leaves, frozenset(placed.leaf.cod)))
        except preservation_pullback.NoPullbackRule as error:
            readers.append(SlotReader(placed.leaf, position, placed.enclosing_loops,
                                      None, str(error)))
    readers = [reader_refused_at_own_operand(reader, frozenset(slot_wires))
               for reader in readers]
    return SlotReading(slot_name=slot_name, readers=tuple(readers),
                       refusal=reading_refusal(readers))


def reader_refused_at_own_operand(reader: SlotReader,
                                  slot_wires: frozenset[hg.HypergraphObject]) -> SlotReader:
    '''`reader` refused when an operand other than the slot's own is the slot itself.
    The result of such a read is quadratic in the change, and its key is not
    computed before the read, so the induction over the reads does not apply.'''
    shared = [position for position, wire in enumerate(reader.leaf.dom)
              if position != reader.slot_position and wire in slot_wires]
    if reader.orthogonality is None or not shared:
        return reader
    return SlotReader(reader.leaf, reader.slot_position, reader.enclosing_loops, None,
                      f'the slot is also read at operands {shared} of the same operation, '
                      f'so the result is not linear in the change of the slot')


def reading_refusal(readers: list[SlotReader]) -> str | None:
    if not readers:
        return 'no operation reads the slot'
    refused = [f'{type(reader.leaf.wraps.operator).__name__}: {reader.refusal}'
               for reader in readers if reader.orthogonality is None]
    if refused:
        return '; '.join(refused)
    layouts = {(reader.orthogonality.slot_key_positions,
                reader.orthogonality.slot_free_positions) for reader in readers}
    if len(layouts) > 1:
        return (f'the {len(readers)} readers contract different positions of the slot '
                f'{sorted(layouts)}, so the changes keeping every result form no single '
                f'Kronecker factor')
    return None


def output_classification(graph: hg.Hypergraph, slots: frozenset[str]
                          ) -> joint_slot_degree.JointClassification:
    return joint_slot_degree.classification_of_degree(
        wire_degrees_through_loops(graph, slots)[graph.cod[0]], slots)


def slot_analysis(graph: hg.Hypergraph, reading: SlotReading,
                  decision_slots: frozenset[str],
                  symmetry_actions: dict[str, tuple[problem_classification.SymmetryAction, ...]]
                  ) -> problem_classification.SlotAnalysis:
    '''The analysis in the form `problem_classification` gives it, so the reformulation
    and solver selection of `compiler_passes` read it unchanged.'''
    own = output_classification(graph, frozenset({reading.slot_name}))
    isolated = reading.is_isolated()
    key_wires = reading.key_wires() if isolated else ()
    other_slots = decision_slots - {reading.slot_name}
    other_degrees = {slot: wire_degrees_through_loops(graph, frozenset({slot}))
                     for slot in sorted(other_slots)} if isolated else {}
    return problem_classification.SlotAnalysis(
        slot_name=reading.slot_name,
        is_affine_at_output=own.dependence in (joint_slot_degree.JointDependence.CONSTANT,
                                               joint_slot_degree.JointDependence.JOINTLY_AFFINE),
        reader_count=len(reading.readers),
        reader_operator=', '.join(sorted({type(reader.leaf.wraps.operator).__name__
                                          for reader in reading.readers})),
        pullback=reading.readers[0].orthogonality if isolated else None,
        pullback_refusal=reading.refusal,
        key_reached_by=tuple(slot for slot, degrees in other_degrees.items()
                             if any(degrees[wire] != operand_degree.CONSTANT
                                    for wire in key_wires)),
        key_is_model_input=(isolated and not reading.is_in_loop() and bool(key_wires)
                            and all(wire in graph.dom for wire in key_wires)
                            and all(not reader.orthogonality.key_is_unit
                                    for reader in reading.readers)),
        downstream_is_identity=(isolated and len(reading.readers) == 1
                                and not reading.is_in_loop()
                                and reading.readers[0].leaf.cod[0] == graph.cod[0]),
        symmetry_actions=symmetry_actions.get(reading.slot_name, ()))
