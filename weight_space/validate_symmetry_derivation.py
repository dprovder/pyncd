# Claude Opus 5.5, effort 10.
'''Checking the derived parameter symmetries against the expected groups and against torch.

    python weight_space/validate_symmetry_derivation.py

Each model is passed through `show_grabbed_parameters.grab_parameters`, and
`symmetry_derivation.derive_symmetries` derives its generators. The generators
are compared with the expected groups by kind, slot, position, action and the
positions each map varies along. Every derived generator is then checked in
double precision: a random element is applied to the weights, and the outputs of
the compiled model on random inputs must change by less than `1e-9` of their
largest value.

Two negative controls must change the output: a rotation of the hidden position
through an RMSNorm with a gain, and a scaling with negative entries through a
ReLU. The rules must refuse the rotation.

The translation of the attention scores along the key position is refused by the
rules. The edits of `W^{Q}` that add a constant to the scores of each query on
given inputs are counted for one sequence and for eight, which shows that the
invariance found by the experiment on structured Jacobians holds only on
particular inputs.

The folder holds an `algebra` package, which would stand in front of the
repository's `algebra` when the script runs from here, so the folder is replaced
by the root of the repository, as `weight_space/validate_affine_slots.py` does.
'''
from __future__ import annotations
import pathlib
import sys
from dataclasses import dataclass, replace

FEATURE_FOLDER = pathlib.Path(__file__).resolve().parent
sys.path = [str(FEATURE_FOLDER.parent),
            *(entry for entry in sys.path
              if pathlib.Path(entry or '.').resolve() != FEATURE_FOLDER)]

import torch  # noqa: E402

import construction_helpers as ch  # noqa: E402, F401
import data_structure.Category as cat  # noqa: E402
import data_structure.Operators as ops  # noqa: E402
import graphs.data_structure.Hypergraph as hg  # noqa: E402
import para.algebra.detape as detape  # noqa: E402
import para.data_structure.Para as para  # noqa: E402
import para.processing.show_grabbed_parameters as show_grabbed_parameters  # noqa: E402
import term_utilities.generate_config as generate_config  # noqa: E402
import torch_compile.torch_compile as tc  # noqa: E402
import notebooks.classic.attention_is_all_you_need as attention_is_all_you_need  # noqa: E402
import weight_space.algebra.affine_slots as affine_slots  # noqa: E402
import weight_space.algebra.symmetry_derivation as symmetry_derivation  # noqa: E402
import weight_space.algebra.symmetry_group_elements as symmetry_group_elements  # noqa: E402
import weight_space.registries.symmetry_rules as symmetry_rules  # noqa: E402

RELATIVE_TOLERANCE = 1e-9
CHANGED_THRESHOLD = 1e-3
TRIALS = 3
BATCH = 7
FEED_FORWARD_SIZES = {'q': BATCH, 'm': 6, 'f': 9}
ATTENTION_SIZES = {'x': 5, 'm': 6, 'h': 3, 'k': 4}
SEQUENCES_FOR_MANY_INPUTS = 8

GroupKind = symmetry_rules.GroupKind
G = symmetry_rules.SlotAction.TRANSFORM
G_INVERSE_TRANSPOSE = symmetry_rules.SlotAction.INVERSE_TRANSPOSE

type SlotSignature = tuple[str, int, symmetry_rules.SlotAction, tuple[int, ...]]
type GeneratorSignature = tuple[GroupKind, tuple[SlotSignature, ...]]


def batch_axis() -> cat.RawAxis:
    return cat.RawAxis.named('q')


def feed_forward(activation: cat.Morphism) -> cat.Morphism:
    return show_grabbed_parameters.grab_parameters(batch_axis() >> (
        ops.Linear.template('m', 'f', name='1') @ activation
        @ ops.Linear.template('f', 'm', name='2')))


def deep_linear() -> cat.Morphism:
    return show_grabbed_parameters.grab_parameters(batch_axis() >> (
        ops.Linear.template('m', 'f', name='1')
        @ ops.Linear.template('f', 'm', name='2')))


def root_mean_square_between_linears(has_gain: bool) -> cat.Morphism:
    return feed_forward(ops.Normalize.template(
        'f', gain=has_gain, epsilon=ops.NO_EPSILON))


def biased_classifier() -> cat.Morphism:
    return show_grabbed_parameters.grab_parameters(batch_axis() >> (
        ops.Linear.template('m', 'f', name='1', bias=True) @ ops.SoftMax.template()))


def encoder_self_attention() -> cat.Morphism:
    '''The block with its size symbols bound, because `torch_compile` cannot
    evaluate the `|k|` in the scaling of the scores.'''
    config = generate_config.NumericConfig.template(
        attention_is_all_you_need.encoder_self_attention())
    config.assign_values(**ATTENTION_SIZES)
    return show_grabbed_parameters.grab_parameters(config.apply_context(
        attention_is_all_you_need.encoder_self_attention()))


@dataclass(frozen=True)
class ModelCase:
    model: cat.Morphism
    sizes: dict[str, int]
    expected: frozenset[GeneratorSignature]


def model_cases() -> dict[str, ModelCase]:
    hidden_permutation = (GroupKind.PERMUTATION,
                          (('W1', 1, G, ()), ('W2', 0, G, ())))
    return {
        'ffn with ReLU': ModelCase(
            model=feed_forward(ops.ReLU.template()), sizes=FEED_FORWARD_SIZES,
            expected=frozenset({hidden_permutation, (
                GroupKind.POSITIVE_SCALING,
                (('W1', 1, G, ()), ('W2', 0, G_INVERSE_TRANSPOSE, ())))})),
        'ffn with sigmoid': ModelCase(
            model=feed_forward(ops.Elementwise.template()), sizes=FEED_FORWARD_SIZES,
            expected=frozenset({hidden_permutation})),
        'deep linear W2 W1': ModelCase(
            model=deep_linear(), sizes=FEED_FORWARD_SIZES,
            expected=frozenset({(
                GroupKind.GENERAL_LINEAR,
                (('W1', 1, G, ()), ('W2', 0, G_INVERSE_TRANSPOSE, ())))})),
        'RMSNorm without gain': ModelCase(
            model=root_mean_square_between_linears(has_gain=False),
            sizes=FEED_FORWARD_SIZES,
            expected=frozenset({(GroupKind.ORTHOGONAL,
                                 (('W1', 1, G, ()), ('W2', 0, G, ())))})),
        'RMSNorm with gain': ModelCase(
            model=root_mean_square_between_linears(has_gain=True),
            sizes=FEED_FORWARD_SIZES,
            expected=frozenset({(GroupKind.PERMUTATION, (
                ('W1', 1, G, ()), ('W2', 0, G, ()), ('\\gamma', 0, G, ())))})),
        'encoder self-attention': ModelCase(
            model=encoder_self_attention(), sizes=ATTENTION_SIZES,
            expected=frozenset({
                (GroupKind.PERMUTATION, (
                    ('W^{K}', 1, G, ()), ('W^{O}', 0, G, ()),
                    ('W^{Q}', 1, G, ()), ('W^{V}', 1, G, ()))),
                (GroupKind.GENERAL_LINEAR, (
                    ('W^{K}', 2, G_INVERSE_TRANSPOSE, (1,)),
                    ('W^{Q}', 2, G, (1,)))),
                (GroupKind.GENERAL_LINEAR, (
                    ('W^{O}', 1, G_INVERSE_TRANSPOSE, (0,)),
                    ('W^{V}', 2, G, (1,))))})),
    }


def signature_of(
    generator: symmetry_derivation.SymmetryGenerator,
) -> GeneratorSignature:
    return generator.kind, tuple(
        (t.slot, t.position, t.action, t.index_positions)
        for t in generator.slot_transforms)


def without_outer_block(model: cat.Morphism) -> cat.Morphism:
    return model.body if isinstance(model, cat.Block) else model


@dataclass(frozen=True)
class CompiledModel:
    module: torch.nn.Module
    slot_names: tuple[str, ...]

    def __call__(self, inputs: torch.Tensor,
                 weights: dict[str, torch.Tensor]) -> torch.Tensor:
        result = self.module(inputs, *(weights[name] for name in self.slot_names))
        return result[0] if isinstance(result, tuple) else result


def compiled_with_slots_as_inputs(model: cat.Morphism) -> CompiledModel:
    morphism, tape = detape.detape(without_outer_block(model))
    return CompiledModel(
        module=tc.ConstructedModule.construct(morphism),
        slot_names=tuple(name for name, is_grab in tape if is_grab))


def size_of(axis: cat.Axis, sizes: dict[str, int]) -> int:
    return sizes[axis.uid._name.to_bodies()]


def random_weights(model: cat.Morphism,
                   sizes: dict[str, int]) -> dict[str, torch.Tensor]:
    graph = hg.Multigraph.from_morphism(model)
    leaves = affine_slots.leaves_in_dependency_order(graph)
    return {affine_slots.slot_name(leaf.wraps.tape): torch.randn(
                *(size_of(axis, sizes) for axis in leaf.wraps.size.shape()))
            for leaf in leaves if isinstance(leaf.wraps, para.Grab)}


def random_inputs(model: cat.Morphism, sizes: dict[str, int]) -> torch.Tensor:
    return torch.randn(*(size_of(axis, sizes) for axis in model.dom()[0].shape()))


def relative_change(compiled: CompiledModel, inputs: torch.Tensor,
                    before: dict[str, torch.Tensor],
                    after: dict[str, torch.Tensor]) -> float:
    reference = compiled(inputs, before)
    return float((compiled(inputs, after) - reference).abs().max()
                 / reference.abs().max())


def largest_relative_change(
    case: ModelCase, compiled: CompiledModel,
    generator: symmetry_derivation.SymmetryGenerator,
) -> float:
    changes = []
    for _ in range(TRIALS):
        weights = random_weights(case.model, case.sizes)
        element = symmetry_group_elements.random_element_of(generator, weights)
        transformed = symmetry_group_elements.transformed_weights(
            weights, generator, element)
        changes.append(relative_change(
            compiled, random_inputs(case.model, case.sizes), weights, transformed))
    return max(changes)


def report(results: dict[str, bool], name: str, passed: bool, detail: str) -> None:
    results[name] = passed
    print(f'  {"ok  " if passed else "FAIL"}  {name:62} {detail}')


def model_group_cases() -> dict[str, bool]:
    results: dict[str, bool] = {}
    for name, case in model_cases().items():
        generators = symmetry_derivation.derive_symmetries_of_model(case.model)
        found = frozenset(signature_of(g) for g in generators)
        report(results, f'group of {name}', found == case.expected,
               '; '.join(g.describe() for g in generators))
        compiled = compiled_with_slots_as_inputs(case.model)
        for generator in generators:
            change = largest_relative_change(case, compiled, generator)
            report(results, f'{name}: {generator.kind.value} keeps the output',
                   change < RELATIVE_TOLERANCE, f'relative change {change:.1e}')
    return results


def generator_of_kind(model: cat.Morphism,
                      kind: GroupKind) -> symmetry_derivation.SymmetryGenerator:
    return next(g for g in symmetry_derivation.derive_symmetries_of_model(model)
                if g.kind is kind)


def negative_control_cases() -> dict[str, bool]:
    results: dict[str, bool] = {}
    gained = root_mean_square_between_linears(has_gain=True)
    refusal = symmetry_derivation.refusal_at_slot(
        hg.Multigraph.from_morphism(gained), 'W1', 1, GroupKind.ORTHOGONAL)
    report(results, 'rotation through RMSNorm with gain is refused',
           refusal is not None, str(refusal))
    permutation = generator_of_kind(gained, GroupKind.PERMUTATION)
    rotation = replace(permutation, kind=GroupKind.ORTHOGONAL, slot_transforms=tuple(
        t for t in permutation.slot_transforms if t.slot != '\\gamma'))
    weights = random_weights(gained, FEED_FORWARD_SIZES)
    change = relative_change(
        compiled_with_slots_as_inputs(gained), random_inputs(gained, FEED_FORWARD_SIZES),
        weights, symmetry_group_elements.transformed_weights(
            weights, rotation,
            symmetry_group_elements.random_element_of(rotation, weights)))
    report(results, 'rotation through RMSNorm with gain changes the output',
           change > CHANGED_THRESHOLD, f'relative change {change:.1e}')

    rectified = feed_forward(ops.ReLU.template())
    scaling = generator_of_kind(rectified, GroupKind.POSITIVE_SCALING)
    weights = random_weights(rectified, FEED_FORWARD_SIZES)
    signs = torch.where(torch.arange(FEED_FORWARD_SIZES['f']) % 2 == 0, -1.0, 1.0)
    negative_scaling = torch.diag(signs * torch.exp(torch.rand(FEED_FORWARD_SIZES['f'])))
    change = relative_change(
        compiled_with_slots_as_inputs(rectified),
        random_inputs(rectified, FEED_FORWARD_SIZES), weights,
        symmetry_group_elements.transformed_weights(weights, scaling, negative_scaling))
    report(results, 'scaling with negative entries through ReLU changes the output',
           change > CHANGED_THRESHOLD, f'relative change {change:.1e}')
    return results


def translation_cases() -> dict[str, bool]:
    results: dict[str, bool] = {}
    classifier = biased_classifier()
    finding, = symmetry_derivation.translation_findings(
        hg.Multigraph.from_morphism(classifier))
    report(results, 'translation of a biased classifier is parametric',
           finding.generator is not None
           and signature_of(finding.generator) == (
               GroupKind.TRANSLATION, (('b1', 0, G, ()),)),
           finding.generator.describe() if finding.generator else str(finding.refusal))
    if finding.generator is not None:
        sizes = FEED_FORWARD_SIZES
        compiled = compiled_with_slots_as_inputs(classifier)
        weights = random_weights(classifier, sizes)
        change = relative_change(
            compiled, random_inputs(classifier, sizes), weights,
            symmetry_group_elements.transformed_weights(
                weights, finding.generator,
                symmetry_group_elements.random_element_of(finding.generator, weights)))
        report(results, 'translation of a biased classifier keeps the output',
               change < RELATIVE_TOLERANCE, f'relative change {change:.1e}')

    attention = encoder_self_attention()
    finding, = symmetry_derivation.translation_findings(
        hg.Multigraph.from_morphism(attention))
    report(results, 'translation of attention scores is refused',
           finding.generator is None, str(finding.refusal))
    one, many = (query_translation_dimension(attention, count)
                 for count in (1, SEQUENCES_FOR_MANY_INPUTS))
    report(results, 'W^{Q} translation edits exist on one sequence only',
           one > 0 and many == 0,
           f'dimension per head {one} on one sequence, {many} on '
           f'{SEQUENCES_FOR_MANY_INPUTS}')
    return results


def query_translation_dimension(attention: cat.Morphism, sequences: int) -> int:
    '''The dimension of the edits of `W^{Q}` in one head under which every
    score of each query, on the given sequences, changes by one constant. The
    keys are computed by the compiled part of the model producing them.'''
    graph = hg.Multigraph.from_morphism(attention)
    key_wire = affine_slots.linear_fed_by_slot(graph, 'W^{K}').cod[0]
    keys_of = compiled_with_slots_as_inputs(
        affine_slots.morphism_producing_wire(graph, key_wire))
    weights = random_weights(attention, ATTENTION_SIZES)
    rows = []
    for _ in range(sequences):
        inputs = random_inputs(attention, ATTENTION_SIZES)
        head_keys = keys_of(inputs, weights)[:, 0, :]
        key_differences = head_keys[1:] - head_keys[:1]
        rows.append(torch.einsum('xm,yk->xymk', inputs, key_differences).reshape(
            -1, ATTENTION_SIZES['m'] * ATTENTION_SIZES['k']))
    constraints = torch.cat(rows)
    rank = int(torch.linalg.matrix_rank(constraints))
    return constraints.shape[1] - rank


def cases() -> dict[str, bool]:
    torch.manual_seed(0)
    torch.set_default_dtype(torch.float64)
    return model_group_cases() | negative_control_cases() | translation_cases()


if __name__ == '__main__':
    results = cases()
    failed = [name for name, passed in results.items() if not passed]
    print('all ok' if not failed else f'FAILED: {failed}')
    sys.exit(1 if failed else 0)
