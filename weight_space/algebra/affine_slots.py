'''Deciding, for each parameter slot of a grabbed model, whether a wire is affine in it.

Written by Claude Opus 5.5, effort 10.

A model passed through `show_grabbed_parameters.grab_parameters` reads every
weight through a `Grab` of a named slot. `classify_slots` holds the inputs and
every other slot fixed and asks whether the target wire is an affine function of
one slot. It marks the wires written by the grabs of that slot as affine and the
inputs and every other grab as constant, then visits the operations in an order
where each one follows the producers of its operands. The rule registered for
the operator in `weight_space/registries/operand_linearity.py` gives the
dependence of the result from the dependences of the operands, read by operand
position.

`morphism_producing_wire` cuts a grabbed model down to the operations a wire
depends on, so the input of a `Linear` can be computed and used as the key of a
`weight_space.algebra.null_space_edit` edit.

`obsidian/06-practice/research/weight-space-programming.md` states the question.
'''
from __future__ import annotations
from collections.abc import Iterator
from enum import Enum

import data_structure.Category as cat
import data_structure.Numeric as nm
import data_structure.Operators as ops
import graphs.data_structure.Hypergraph as hg
import graphs.processing.Hypergraph2Morphism as h2m
import para.data_structure.Para as para
import weight_space.registries.operand_linearity as operand_linearity


class SlotClassification(Enum):
    AFFINE = 'affine'
    NONAFFINE = 'nonaffine'


class LoopBlockInModel(Exception):
    '''A block with a repetition other than one, which carries a running value
    from one iteration to the next and which the classification does not read.'''


class NoLinearFedBySlot(Exception):
    '''A slot whose grab feeds no `Linear` as its weight.'''


def operation_leaves(graph: hg.Hypergraph) -> Iterator[hg.HypergraphRoot]:
    match graph:
        case hg.HypergraphRoot():
            yield graph
        case hg.HypergraphBlock(block_tag=block_tag) if block_tag.repetition != nm.Integer(1):
            raise LoopBlockInModel(
                f'a block repeated {block_tag.repetition} times')
        case hg.HypergraphBlock(body=body):
            yield from operation_leaves(body)
        case hg.Multigraph():
            for subgraph in graph.subgraphs():
                yield from operation_leaves(subgraph)


def leaves_in_dependency_order(
    graph: hg.Hypergraph,
) -> tuple[hg.HypergraphRoot, ...]:
    pending = list(operation_leaves(graph))
    available = set(graph.dom)
    ordered: list[hg.HypergraphRoot] = []
    while pending:
        ready = [leaf for leaf in pending if all(w in available for w in leaf.dom)]
        if not ready:
            raise ValueError(
                f'{len(pending)} operations read wires that nothing produces')
        for leaf in ready:
            ordered.append(leaf)
            available.update(leaf.cod)
            pending.remove(leaf)
    return tuple(ordered)


def slot_name(slot: para.TapeSlot) -> str:
    return slot.uid._name.to_bodies()


def grabbed_slots(
    leaves: tuple[hg.HypergraphRoot, ...],
) -> tuple[para.TapeSlot, ...]:
    slots = {leaf.wraps.tape.uid: leaf.wraps.tape for leaf in leaves
             if isinstance(leaf.wraps, para.Grab)}
    return tuple(sorted(slots.values(), key=slot_name))


def wire_dependences_on_slot(
    graph: hg.Hypergraph,
    leaves: tuple[hg.HypergraphRoot, ...],
    slot: para.TapeSlot,
) -> dict[hg.HypergraphObject, operand_linearity.WireDependence]:
    dependences = {wire: operand_linearity.WireDependence.CONSTANT
                   for wire in graph.dom}
    for leaf in leaves:
        match leaf.wraps:
            case para.Grab(tape=tape):
                result = (operand_linearity.WireDependence.AFFINE
                          if tape.uid == slot.uid
                          else operand_linearity.WireDependence.CONSTANT)
            case cat.Broadcasted() as broadcasted:
                rule = operand_linearity.operand_rule_for(broadcasted)
                result = rule(broadcasted, tuple(dependences[w] for w in leaf.dom))
            case other:
                raise operand_linearity.NoOperandLinearityRule(
                    f'no operand linearity rule for {type(other).__qualname__}')
        dependences.update({wire: result for wire in leaf.cod})
    return dependences


def classify_slots(
    graph: hg.Hypergraph,
    target: hg.HypergraphObject,
) -> dict[str, SlotClassification]:
    '''Each slot of `graph` by name, classified by whether `target` is affine in
    it. A slot that `target` does not depend on is affine.'''
    leaves = leaves_in_dependency_order(graph)
    classifications = {}
    for slot in grabbed_slots(leaves):
        dependence = wire_dependences_on_slot(graph, leaves, slot)[target]
        classifications[slot_name(slot)] = (
            SlotClassification.NONAFFINE
            if dependence is operand_linearity.WireDependence.NONAFFINE
            else SlotClassification.AFFINE)
    return classifications


def classify_slots_at_output[L, M: cat.Morphism](
    model: cat.ProdCategory[L, M],
) -> dict[str, SlotClassification]:
    graph = hg.Multigraph.from_morphism(model)
    return classify_slots(graph, graph.cod[0])


def linear_fed_by_slot(
    graph: hg.Hypergraph,
    name: str,
) -> hg.HypergraphRoot:
    '''The `Linear` whose first operand, its weight, is written by the grab of
    the slot called `name`.'''
    leaves = leaves_in_dependency_order(graph)
    grabbed_wires = {leaf.cod[0] for leaf in leaves
                     if isinstance(leaf.wraps, para.Grab)
                     and slot_name(leaf.wraps.tape) == name}
    for leaf in leaves:
        if (isinstance(leaf.wraps, cat.Broadcasted)
                and isinstance(leaf.wraps.operator, ops.Linear)
                and leaf.dom[0] in grabbed_wires):
            return leaf
    raise NoLinearFedBySlot(f'no Linear reads the slot {name} as its weight')


def morphism_producing_wire(
    graph: hg.Hypergraph,
    wire: hg.HypergraphObject,
) -> cat.Morphism:
    '''The operations `wire` depends on, as a morphism from the inputs of
    `graph` to `wire`, with the grabs it reads still in place.'''
    leaves = leaves_in_dependency_order(graph)
    needed = {wire}
    kept: list[hg.HypergraphRoot] = []
    for leaf in reversed(leaves):
        if needed.intersection(leaf.cod):
            kept.append(leaf)
            needed.update(leaf.dom)
    return h2m.hypergraph_to_morphism(
        hg.Multigraph.template(graph.dom, (wire,), tuple(reversed(kept))))
