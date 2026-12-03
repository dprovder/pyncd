# Claude Opus 5.5, effort 10.
'''The symmetry group derived for one GPT-2 block, and its test on a `transformers` model.

`derived_block_symmetries` passes the block of
`weight_space.algebra.pretrained_gpt2_expression` to
`symmetry_derivation.derive_symmetries`. `largest_relative_logit_change` draws
one element of a generator with `symmetry_group_elements`, applies it to the
weights of one block in double precision, writes them back into a copy of the
model in its own precision, and compares the logits of the two models.

`expected_refusals` asks the rules for four maps the block does not admit: a
rotation and a permutation of the residual stream, a rotation of the gain of the
first layer normalisation, and a positive scaling of the hidden units of the
feed-forward sublayer.
'''
import torch
import transformers

import graphs.data_structure.Hypergraph as hg
import para.processing.show_grabbed_parameters as show_grabbed_parameters
import weight_space.algebra.pretrained_edits as pretrained_edits
import weight_space.algebra.pretrained_gpt2_expression as pretrained_gpt2_expression
import weight_space.algebra.pretrained_gpt2_weights as pretrained_gpt2_weights
import weight_space.algebra.symmetry_derivation as symmetry_derivation
import weight_space.algebra.symmetry_group_elements as symmetry_group_elements
import weight_space.registries.symmetry_rules as symmetry_rules

GroupKind = symmetry_rules.GroupKind
TRANSFORM = symmetry_rules.SlotAction.TRANSFORM
INVERSE_TRANSPOSE = symmetry_rules.SlotAction.INVERSE_TRANSPOSE

type SlotSignature = tuple[str, int, symmetry_rules.SlotAction, tuple[int, ...]]
type GeneratorSignature = tuple[GroupKind, frozenset[SlotSignature]]


def grabbed_block(head_width: int) -> hg.Hypergraph:
    expression = pretrained_gpt2_expression
    return hg.Multigraph.from_morphism(show_grabbed_parameters.grab_parameters(
        expression.gpt2_block(expression.gpt2_axes(), head_width)))


def derived_block_symmetries(head_width: int) -> tuple[symmetry_derivation.SymmetryGenerator,
                                                       ...]:
    return symmetry_derivation.derive_symmetries(grabbed_block(head_width))


def signatures(generators: tuple[symmetry_derivation.SymmetryGenerator, ...]
               ) -> frozenset[GeneratorSignature]:
    return frozenset((generator.kind, frozenset(
        (transform.slot, transform.position, transform.action, transform.index_positions)
        for transform in generator.slot_transforms)) for generator in generators)


def expected_block_signatures() -> frozenset[GeneratorSignature]:
    '''A permutation of the heads, a general linear map per head between the
    query and the key and another between the value and the output projection,
    each carried onto the biases, and a permutation of the hidden units of the
    feed-forward sublayer.'''
    expression = pretrained_gpt2_expression
    weight = pretrained_gpt2_weights.weight_slot_of
    bias = pretrained_gpt2_weights.bias_slot_of
    query, key, value = (expression.QUERY_WEIGHT, expression.KEY_WEIGHT,
                         expression.VALUE_WEIGHT)
    output, expansion, contraction = (expression.ATTENTION_OUTPUT_WEIGHT,
                                      expression.EXPANSION_WEIGHT,
                                      expression.CONTRACTION_WEIGHT)
    return frozenset({
        (GroupKind.PERMUTATION, frozenset({
            (weight(query), 1, TRANSFORM, ()), (weight(key), 1, TRANSFORM, ()),
            (weight(value), 1, TRANSFORM, ()), (weight(output), 0, TRANSFORM, ()),
            (bias(query), 0, TRANSFORM, ()), (bias(key), 0, TRANSFORM, ()),
            (bias(value), 0, TRANSFORM, ())})),
        (GroupKind.GENERAL_LINEAR, frozenset({
            (weight(query), 2, TRANSFORM, (1,)), (weight(key), 2, INVERSE_TRANSPOSE, (1,)),
            (bias(query), 1, TRANSFORM, (0,)), (bias(key), 1, INVERSE_TRANSPOSE, (0,))})),
        (GroupKind.GENERAL_LINEAR, frozenset({
            (weight(value), 2, TRANSFORM, (1,)), (weight(output), 1, INVERSE_TRANSPOSE, (0,)),
            (bias(value), 1, TRANSFORM, (0,))})),
        (GroupKind.PERMUTATION, frozenset({
            (weight(expansion), 1, TRANSFORM, ()), (weight(contraction), 0, TRANSFORM, ()),
            (bias(expansion), 0, TRANSFORM, ())})),
    })


def largest_relative_logit_change(
        model: transformers.GPT2LMHeadModel, layer: int,
        generator: symmetry_derivation.SymmetryGenerator,
        sequences: tuple[torch.Tensor, ...]) -> float:
    weights = {name: value.double()
               for name, value in pretrained_gpt2_weights.block_weights(model, layer).items()}
    element = symmetry_group_elements.random_element_of(generator, weights).double()
    transformed = symmetry_group_elements.transformed_weights(weights, generator, element)
    changed = pretrained_gpt2_weights.with_block_weights(model, layer, transformed)
    changes = [float((pretrained_edits.logits_of(changed, sequence)
                      - pretrained_edits.logits_of(model, sequence)).abs().max())
               / float(pretrained_edits.logits_of(model, sequence).abs().max())
               for sequence in sequences]
    return max(changes)


def expected_refusals(head_width: int) -> dict[str, str | None]:
    '''The reason the rules give for refusing each of four maps, or None where a
    generator was derived.'''
    graph = grabbed_block(head_width)
    expression = pretrained_gpt2_expression
    query = pretrained_gpt2_weights.weight_slot_of(expression.QUERY_WEIGHT)
    expansion = pretrained_gpt2_weights.weight_slot_of(expression.EXPANSION_WEIGHT)
    gain = pretrained_gpt2_weights.learned_array_slot_of(
        expression.gain_name(expression.ATTENTION_NORM))
    cases = {
        'rotation of the residual stream': (query, 0, GroupKind.ORTHOGONAL),
        'permutation of the residual stream': (query, 0, GroupKind.PERMUTATION),
        'rotation of the gain of ln_1': (gain, 0, GroupKind.ORTHOGONAL),
        'positive scaling of the GELU units': (expansion, 1, GroupKind.POSITIVE_SCALING),
    }
    return {name: symmetry_derivation.refusal_at_slot(graph, slot, position, kind)
            for name, (slot, position, kind) in cases.items()}
