# Claude Opus 5.5, effort 10.
'''Classifying the joint dependence of a wire on a set of parameter slots.

`classify_joint_dependence` holds the inputs and every slot outside the set
fixed. It marks the wire written by the grab of each slot of the set with the
monomial of that slot, and every other wire at the inputs as constant. It then
visits the operations in an order where each one follows the producers of its
operands, and the rule registered for the operator in
`weight_space/registries/operand_degree.py` gives the monomials of the result
from those of the operands, read by operand position.

A target whose monomials all have total degree at most one is jointly affine. A
target of higher degree in which no slot is raised above one is multilinear, and
one in which some slot is raised above one is a polynomial. A cross term is a set
of two or more slots that occur together in one monomial.

`product_slot_of_linear_chain` writes the change of variables under which a
chain of `Linear`s with no operation between them becomes affine. The product of
their weights is a contraction of the shared axes by position, and the target is
a single `Linear` of that product.

`obsidian/06-practice/research/weight-space-programming.md` states the question.
'''
from __future__ import annotations
from dataclasses import dataclass
from enum import Enum

import construction_helpers as ch  # noqa: F401
import data_structure.Category as cat
import data_structure.Operators as ops
import graphs.data_structure.Hypergraph as hg
import para.data_structure.Para as para
import weight_space.algebra.affine_slots as affine_slots
import weight_space.registries.operand_degree as operand_degree


class JointDependence(Enum):
    CONSTANT = 'constant'
    JOINTLY_AFFINE = 'jointly affine'
    MULTILINEAR = 'multilinear'
    POLYNOMIAL = 'polynomial'
    NONLINEAR = 'nonlinear'


@dataclass(frozen=True)
class JointClassification:
    '''The dependence of a wire on a set of slots. For a polynomial dependence,
    `degree_of_slot` holds the highest degree of each slot, `total_degree` the
    highest total degree of a monomial, and `cross_terms` each set of two or more
    slots that occur together in a monomial.'''
    dependence: JointDependence
    degree_of_slot: tuple[tuple[str, int], ...]
    total_degree: int | None
    cross_terms: frozenset[frozenset[str]]

    def describe(self) -> str:
        if self.dependence is JointDependence.NONLINEAR:
            return self.dependence.value
        degrees = ', '.join(f'{slot}:{degree}' for slot, degree in self.degree_of_slot)
        crosses = ' '.join('{' + ','.join(sorted(term)) + '}'
                           for term in sorted(self.cross_terms, key=sorted))
        return (f'{self.dependence.value}, total degree {self.total_degree}, '
                f'degrees {{{degrees}}}, cross terms [{crosses}]')


class UnknownSlot(Exception):
    '''A slot name that no grab of the model reads.'''


class NotALinearChain(Exception):
    '''A target that is not a chain of grabbed `Linear`s with nothing between
    them, ending at an input of the model.'''


def wire_degrees_on_slots(
    graph: hg.Hypergraph,
    leaves: tuple[hg.HypergraphRoot, ...],
    slots: frozenset[str],
) -> dict[hg.HypergraphObject, operand_degree.WireDegree]:
    degrees: dict[hg.HypergraphObject, operand_degree.WireDegree] = {
        wire: operand_degree.CONSTANT for wire in graph.dom}
    for leaf in leaves:
        match leaf.wraps:
            case para.Grab(tape=tape):
                name = affine_slots.slot_name(tape)
                result = (operand_degree.slot_monomial(name) if name in slots
                          else operand_degree.CONSTANT)
            case cat.Broadcasted() as broadcasted:
                rule = operand_degree.operand_degree_rule_for(broadcasted)
                result = rule(broadcasted, tuple(degrees[w] for w in leaf.dom))
            case other:
                raise operand_degree.NoOperandDegreeRule(
                    f'no operand degree rule for {type(other).__qualname__}')
        degrees.update({wire: result for wire in leaf.cod})
    return degrees


def classification_of_degree(
    degree: operand_degree.WireDegree,
    slots: frozenset[str],
) -> JointClassification:
    match degree:
        case operand_degree.NonlinearDependence():
            return JointClassification(
                dependence=JointDependence.NONLINEAR, degree_of_slot=(),
                total_degree=None, cross_terms=frozenset())
    degree_of_slot = tuple((slot, degree.degree_of_slot(slot))
                           for slot in sorted(slots))
    total_degree = degree.total_degree()
    cross_terms = frozenset(frozenset(slot for slot, _ in monomial)
                            for monomial in degree.monomials if len(monomial) > 1)
    if total_degree == 0:
        dependence = JointDependence.CONSTANT
    elif total_degree == 1:
        dependence = JointDependence.JOINTLY_AFFINE
    elif all(slot_degree <= 1 for _, slot_degree in degree_of_slot):
        dependence = JointDependence.MULTILINEAR
    else:
        dependence = JointDependence.POLYNOMIAL
    return JointClassification(
        dependence=dependence, degree_of_slot=degree_of_slot,
        total_degree=total_degree, cross_terms=cross_terms)


def classify_joint_dependence(
    graph: hg.Hypergraph,
    target: hg.HypergraphObject,
    slots: frozenset[str],
) -> JointClassification:
    leaves = affine_slots.leaves_in_dependency_order(graph)
    known = {affine_slots.slot_name(slot)
             for slot in affine_slots.grabbed_slots(leaves)}
    if not slots <= known:
        raise UnknownSlot(f'slots {sorted(slots - known)} among {sorted(known)}')
    return classification_of_degree(
        wire_degrees_on_slots(graph, leaves, slots)[target], slots)


def classify_joint_dependence_at_output[L, M: cat.Morphism](
    model: cat.ProdCategory[L, M],
    slots: frozenset[str],
) -> JointClassification:
    graph = hg.Multigraph.from_morphism(model)
    return classify_joint_dependence(graph, graph.cod[0], slots)


def operand_of_operator(
    graph: hg.Hypergraph,
    operator_type: type[cat.Operator],
) -> hg.HypergraphObject:
    '''The first operand of the first operation of `operator_type`, such as the
    scores that a `SoftMax` normalises.'''
    for leaf in affine_slots.leaves_in_dependency_order(graph):
        if (isinstance(leaf.wraps, cat.Broadcasted)
                and isinstance(leaf.wraps.operator, operator_type)):
            return leaf.dom[0]
    raise ValueError(f'no {operator_type.__qualname__} in the graph')


@dataclass(frozen=True)
class ProductSlot:
    '''The weights of a chain of `Linear`s, first applied first, and the
    morphism from those weights to their product. The product carries the input
    axes of the first weight and the output axes of the last, and its rank is at
    most the size of the smallest `hidden_shapes` entry.'''
    slot_names: tuple[str, ...]
    product: cat.Morphism
    hidden_shapes: tuple[tuple[cat.Axis, ...], ...]


@dataclass(frozen=True)
class LinearLink:
    '''One `Linear` of a chain: the name of its weight's slot, the grabbed
    weight `[*inputs, *outputs]`, and the number of its input axes.'''
    slot_name: str
    weight: cat.Array
    input_rank: int


def linear_chain_from_input(
    graph: hg.Hypergraph,
    target: hg.HypergraphObject,
) -> tuple[LinearLink, ...]:
    '''Each `Linear` in the chain ending at `target`, first applied first.'''
    leaves = affine_slots.leaves_in_dependency_order(graph)
    producer_of = {wire: leaf for leaf in leaves for wire in leaf.cod}
    chain: list[LinearLink] = []
    wire = target
    while wire not in graph.dom:
        leaf = producer_of[wire]
        match leaf.wraps:
            case cat.Broadcasted(operator=ops.Linear(bias=False)) if len(leaf.dom) == 2:
                weight_grab = producer_of.get(leaf.dom[0])
                if weight_grab is None or not isinstance(weight_grab.wraps, para.Grab):
                    raise NotALinearChain('a Linear whose weight is not grabbed')
                chain.append(LinearLink(
                    slot_name=affine_slots.slot_name(weight_grab.wraps.tape),
                    weight=weight_grab.wraps.size,
                    input_rank=len(leaf.wraps.input_weaves[1].target().shape())))
                wire = leaf.dom[1]
            case other:
                raise NotALinearChain(
                    f'{type(other).__qualname__} between the input and the target')
    if len(chain) < 2:
        raise NotALinearChain(f'a chain of {len(chain)} Linear')
    return tuple(reversed(chain))


def product_signature(chain: tuple[LinearLink, ...]) -> str:
    '''The `Einops` signature contracting the output axes of each weight with
    the input axes of the next, matched by position.'''
    letters = iter('abcdefghijklmnopqrstuvwxyz')
    first = chain[0]
    first_inputs = [next(letters) for _ in range(first.input_rank)]
    groups: list[list[str]] = []
    previous_outputs = first_inputs
    for link in chain:
        output_rank = len(link.weight.shape()) - link.input_rank
        outputs = [next(letters) for _ in range(output_rank)]
        groups.append(previous_outputs + outputs)
        previous_outputs = outputs
    return (', '.join(' '.join(group) for group in groups)
            + ' -> ' + ' '.join(first_inputs + previous_outputs))


def product_slot_of_linear_chain(
    graph: hg.Hypergraph,
    target: hg.HypergraphObject,
) -> ProductSlot:
    chain = linear_chain_from_input(graph, target)
    weights = cat.ProdObject(tuple(link.weight for link in chain))
    return ProductSlot(
        slot_names=tuple(link.slot_name for link in chain),
        product=weights.identity() @ ops.Einops.template(product_signature(chain)),
        hidden_shapes=tuple(tuple(link.weight.shape()[:link.input_rank])
                            for link in chain[1:]))
