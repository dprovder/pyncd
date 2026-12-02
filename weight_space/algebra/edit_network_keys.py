'''Finding the keys of a grabbed weight slot inside a model.

Written by Claude Opus 5.5, effort 10.

A null-space edit of a weight slot needs the keys the slot's weight is applied
to. In a model passed through `show_grabbed_parameters.grab_parameters` and then
`detape.detape`, each `Grab` is a trailing input. The operation consuming that
input is the `Linear` that applies the weight, and its other operand is the wire
carrying the keys. The prefix of the model that computes that wire is a morphism
of its own, which `torch_compile` compiles.
'''
from dataclasses import dataclass

import data_structure.Category as cat
import data_structure.Operators as ops
import graphs.data_structure.Hypergraph as hg
import graphs.processing.Hypergraph2Morphism as h2m


class SlotConsumerError(ValueError):
    pass


@dataclass(frozen=True)
class SlotKeys:
    '''`key_morphism` reads every input of the detaped model except the slot's
    weight and returns the keys. `weight_operand_position` and
    `key_operand_position` are the operand positions of the weight and the keys
    in the consuming `Linear`.'''
    slot_input_position: int
    weight_operand_position: int
    key_operand_position: int
    consumer: cat.Broadcasted
    key_morphism: cat.Morphism


def slot_input_position(
        detaped_model: cat.Morphism,
        tape: list[tuple[str, bool]],
        slot_name: str) -> int:
    grab_names = [name for name, is_grab in tape if is_grab]
    if slot_name not in grab_names:
        raise SlotConsumerError(f"slot {slot_name} is not among the grabs {grab_names}")
    first_grab_position = len(detaped_model.dom()) - len(grab_names)
    return first_grab_position + grab_names.index(slot_name)


def find_slot_keys(
        detaped_model: cat.Morphism,
        tape: list[tuple[str, bool]],
        slot_name: str) -> SlotKeys:
    graph = hg.Multigraph.from_morphism(detaped_model)
    input_position = slot_input_position(detaped_model, tape, slot_name)
    slot_wire = graph.dom[input_position]
    consumers = [subgraph for subgraph in graph._subgraphs
                 if isinstance(subgraph, hg.HypergraphRoot) and slot_wire in subgraph.dom]
    if len(consumers) != 1:
        raise SlotConsumerError(
            f"slot {slot_name} is read by {len(consumers)} operations")
    consumer = consumers[0]
    if not (isinstance(consumer.wraps, cat.Broadcasted)
            and isinstance(consumer.wraps.operator, ops.Linear)):
        raise SlotConsumerError(
            f"slot {slot_name} is read by {consumer.wraps}, which is not a Linear")
    weight_operand_position = list(consumer.dom).index(slot_wire)
    if len(consumer.dom) != 2:
        raise SlotConsumerError(
            f"the Linear reading slot {slot_name} has {len(consumer.dom)} operands")
    key_operand_position = 1 - weight_operand_position
    remaining_inputs = tuple(wire for wire in graph.dom if wire != slot_wire)
    kept_subgraphs = tuple(subgraph for subgraph in graph._subgraphs
                           if subgraph is not consumer)
    key_morphism = h2m.hypergraph_to_morphism(hg.Multigraph.template(
        remaining_inputs, (consumer.dom[key_operand_position],), kept_subgraphs))
    return SlotKeys(
        slot_input_position=input_position,
        weight_operand_position=weight_operand_position,
        key_operand_position=key_operand_position,
        consumer=consumer.wraps,
        key_morphism=key_morphism)

