# Claude Opus 5.5, effort 10.
'''Checking the joint degree of a wire in a set of slots against torch.

    python weight_space/validate_joint_slot_degree.py

`weight_space.algebra.joint_slot_degree` classifies seven models: a chain of two
`Linear`s, the feed-forward network, the encoder self-attention of
`notebooks/classic/attention_is_all_you_need.py` at its output and at the scores
its softmax reads, the same attention with a bias on its output projection, a
residual block around the chain, and a product of one projection with itself.

Each classification is then checked in double precision, independently of the
classifier. For a random direction over the slot set, the output along the line
`t ↦ f(θ + tΔ)` at nine values of `t` in `[-1, 1]` is fitted by a polynomial in
`t`. A polynomial classification of total degree `d` fits at degree `d` with a
relative residual below `1e-10` and leaves a residual above `1e-4` at degree
`d - 1`. A nonlinear classification leaves a residual above `1e-6` at degree
four. For every pair of slots, the mixed second difference
`f(θ + Δa + Δb) - f(θ + Δa) - f(θ + Δb) + f(θ)` is nonzero exactly when the
pair is a cross term.

The product of the two weights of the chain is computed by the morphism of
`product_slot_of_linear_chain`, and a single `Linear` of that product gives the
output of the chain, is classified affine in it, and fits at degree one.

The folder holds an `algebra` package, so the folder is replaced on `sys.path`
by the root of the repository, as `weight_space/validate_affine_slots.py` does.
'''
from __future__ import annotations
import pathlib
import sys
from collections.abc import Callable
from dataclasses import dataclass

FEATURE_FOLDER = pathlib.Path(__file__).resolve().parent
sys.path = [str(FEATURE_FOLDER.parent),
            *(entry for entry in sys.path
              if pathlib.Path(entry or '.').resolve() != FEATURE_FOLDER)]

import torch  # noqa: E402

import construction_helpers as ch  # noqa: E402, F401
import data_structure.Category as cat  # noqa: E402
import data_structure.Operators as ops  # noqa: E402
import graphs.data_structure.Hypergraph as hg  # noqa: E402
import para.processing.show_grabbed_parameters as show_grabbed_parameters  # noqa: E402
import term_utilities.generate_config as generate_config  # noqa: E402
import torch_compile.torch_compile as tc  # noqa: E402
import notebooks.classic.attention_is_all_you_need as attention_is_all_you_need  # noqa: E402
import notebooks.sota.DeepSeekV41Flash.construction_idioms as construction_idioms  # noqa: E402
import weight_space.algebra.affine_slots as affine_slots  # noqa: E402
import weight_space.algebra.joint_slot_degree as joint_slot_degree  # noqa: E402
import weight_space.validate_affine_slots as validate_affine_slots  # noqa: E402

FIT_POINTS = 9
FIT_RESIDUAL_LIMIT = 1e-10
UNDERFIT_RESIDUAL_FLOOR = 1e-4
NONLINEAR_RESIDUAL_FLOOR = 1e-6
NONLINEAR_TEST_DEGREE = 4
MIXED_DIFFERENCE_FLOOR = 1e-8
CHAIN_SIZES = {'q': 8, 'm': 12, 'f': 4}
FEED_FORWARD_SIZES = validate_affine_slots.FEED_FORWARD_SIZES
ATTENTION_SIZES = validate_affine_slots.ATTENTION_SIZES

R = cat.Reals()
q = cat.RawAxis.named('q')
m = cat.RawAxis.named('m')
f = cat.RawAxis.named('f')
n = cat.RawAxis.named('n')

Dependence = joint_slot_degree.JointDependence


def linear_chain() -> cat.Morphism:
    return q >> (ops.Linear.template((m,), (f,), name='1')
                 @ ops.Linear.template((f,), (m,), name='2'))


def chain_of_two_linears() -> cat.Morphism:
    return show_grabbed_parameters.grab_parameters(linear_chain())


def residual_around_chain() -> cat.Morphism:
    state = cat.Array(R, (q, m))
    return show_grabbed_parameters.grab_parameters(
        construction_idioms.route((0, 0), (state,))
        @ (linear_chain() * construction_idioms.hold(state))
        @ ops.AdditionOp.template())


def single_linear_of_product() -> cat.Morphism:
    '''A `Linear : R[m] -> R[n]` with `|n| = |m|`. A `Linear` from `m` to the
    same axis `m` compiles its weight `R[m, m]` as a diagonal.'''
    return show_grabbed_parameters.grab_parameters(
        q >> ops.Linear.template((m,), (n,), name='M'))


def encoder_self_attention_with_output_bias() -> cat.Morphism:
    model = attention_is_all_you_need
    keys = (model.x, model.h, model.k)
    block = (construction_idioms.route((0, 0, 0), (model.SOURCE_STATE,))
             @ (model.project_heads(model.x, 'W^{Q}')
                * model.project_heads(model.x, 'W^{K}')
                * model.project_heads(model.x, 'W^{V}'))
             @ model.scaled_dot_product_attention(model.x, keys, (model.x,))
             @ (model.x >> ops.Linear.template(
                 (model.h, model.k), (model.m,), 'W^{O}', bias=True)))
    config = generate_config.NumericConfig.template(block)
    config.assign_values(**ATTENTION_SIZES)
    return show_grabbed_parameters.grab_parameters(config.apply_context(block))


@dataclass(frozen=True)
class DegreeCase:
    '''A model, the wire classified, the slot set, the classification expected,
    and the sizes the numerical check draws its arrays at.'''
    model: cat.Morphism
    target_wire: Callable[[hg.Hypergraph], hg.HypergraphObject]
    slots: frozenset[str]
    expected: joint_slot_degree.JointClassification
    sizes: dict[str, int]
    input_shape: tuple[str, ...]


def output_wire(graph: hg.Hypergraph) -> hg.HypergraphObject:
    return graph.cod[0]


def softmax_scores_wire(graph: hg.Hypergraph) -> hg.HypergraphObject:
    return joint_slot_degree.operand_of_operator(graph, ops.SoftMax)


def expected_polynomial(
    dependence: joint_slot_degree.JointDependence,
    degree_of_slot: dict[str, int],
    total_degree: int,
    cross_terms: tuple[tuple[str, ...], ...] = (),
) -> joint_slot_degree.JointClassification:
    return joint_slot_degree.JointClassification(
        dependence=dependence, degree_of_slot=tuple(sorted(degree_of_slot.items())),
        total_degree=total_degree,
        cross_terms=frozenset(frozenset(term) for term in cross_terms))


EXPECTED_NONLINEAR = joint_slot_degree.JointClassification(
    dependence=Dependence.NONLINEAR, degree_of_slot=(), total_degree=None,
    cross_terms=frozenset())


def degree_cases() -> dict[str, DegreeCase]:
    attention = validate_affine_slots.encoder_self_attention()
    feed_forward = validate_affine_slots.feed_forward_network()
    return {
        'chain W2 W1 x in {W1,W2}': DegreeCase(
            model=chain_of_two_linears(), target_wire=output_wire,
            slots=frozenset({'W1', 'W2'}),
            expected=expected_polynomial(Dependence.MULTILINEAR, {'W1': 1, 'W2': 1},
                                         2, (('W1', 'W2'),)),
            sizes=CHAIN_SIZES, input_shape=('q', 'm')),
        'ffn in {W1,W2}': DegreeCase(
            model=feed_forward, target_wire=output_wire,
            slots=frozenset({'W1', 'W2'}), expected=EXPECTED_NONLINEAR,
            sizes=FEED_FORWARD_SIZES, input_shape=('q', 'm')),
        'ffn in {W2}': DegreeCase(
            model=feed_forward, target_wire=output_wire, slots=frozenset({'W2'}),
            expected=expected_polynomial(Dependence.JOINTLY_AFFINE, {'W2': 1}, 1),
            sizes=FEED_FORWARD_SIZES, input_shape=('q', 'm')),
        'attention in {W^V,W^O}': DegreeCase(
            model=attention, target_wire=output_wire,
            slots=frozenset({'W^{V}', 'W^{O}'}),
            expected=expected_polynomial(
                Dependence.MULTILINEAR, {'W^{V}': 1, 'W^{O}': 1}, 2,
                (('W^{V}', 'W^{O}'),)),
            sizes=ATTENTION_SIZES, input_shape=('x', 'm')),
        'attention in {W^Q,W^K}': DegreeCase(
            model=attention, target_wire=output_wire,
            slots=frozenset({'W^{Q}', 'W^{K}'}), expected=EXPECTED_NONLINEAR,
            sizes=ATTENTION_SIZES, input_shape=('x', 'm')),
        'attention scores in {W^Q,W^K}': DegreeCase(
            model=attention, target_wire=softmax_scores_wire,
            slots=frozenset({'W^{Q}', 'W^{K}'}),
            expected=expected_polynomial(
                Dependence.MULTILINEAR, {'W^{Q}': 1, 'W^{K}': 1}, 2,
                (('W^{Q}', 'W^{K}'),)),
            sizes=ATTENTION_SIZES, input_shape=('x', 'm')),
        'attention in {W^O,bW^O}': DegreeCase(
            model=encoder_self_attention_with_output_bias(), target_wire=output_wire,
            slots=frozenset({'W^{O}', 'bW^{O}'}),
            expected=expected_polynomial(
                Dependence.JOINTLY_AFFINE, {'W^{O}': 1, 'bW^{O}': 1}, 1),
            sizes=ATTENTION_SIZES, input_shape=('x', 'm')),
        'residual x + W2 W1 x in {W1,W2}': DegreeCase(
            model=residual_around_chain(), target_wire=output_wire,
            slots=frozenset({'W1', 'W2'}),
            expected=expected_polynomial(Dependence.MULTILINEAR, {'W1': 1, 'W2': 1},
                                         2, (('W1', 'W2'),)),
            sizes=CHAIN_SIZES, input_shape=('q', 'm')),
        'one projection squared in {W1}': DegreeCase(
            model=validate_affine_slots.product_of_one_projection_with_itself(),
            target_wire=output_wire, slots=frozenset({'W1'}),
            expected=expected_polynomial(Dependence.POLYNOMIAL, {'W1': 2}, 2),
            sizes=FEED_FORWARD_SIZES, input_shape=('q', 'm')),
    }


type Weights = dict[str, torch.Tensor]


@dataclass(frozen=True)
class WireEvaluation:
    '''The target wire of a case as a function of the slots of the set, with the
    inputs and the other slots drawn once.'''
    compiled: validate_affine_slots.CompiledModel
    inputs: torch.Tensor
    weights: Weights

    def __call__(self, displacement: Weights) -> torch.Tensor:
        return self.compiled(self.inputs, self.weights | {
            name: self.weights[name] + step
            for name, step in displacement.items()}).flatten()


def wire_evaluation(case: DegreeCase) -> WireEvaluation:
    graph = hg.Multigraph.from_morphism(case.model)
    return WireEvaluation(
        compiled=validate_affine_slots.compiled_with_slots_as_inputs(
            affine_slots.morphism_producing_wire(graph, case.target_wire(graph))),
        inputs=torch.randn(*(case.sizes[name] for name in case.input_shape)),
        weights=validate_affine_slots.random_weights(case.model, case.sizes))


def random_direction(evaluation: WireEvaluation, slots: frozenset[str]) -> Weights:
    return {name: torch.randn_like(evaluation.weights[name]) for name in slots}


def scaled(direction: Weights, factor: float) -> Weights:
    return {name: factor * step for name, step in direction.items()}


def relative_fit_residual(samples: torch.Tensor, steps: torch.Tensor,
                          degree: int) -> float:
    vandermonde = torch.stack([steps ** power for power in range(degree + 1)], dim=1)
    coefficients = torch.linalg.lstsq(vandermonde, samples).solution
    return float((vandermonde @ coefficients - samples).norm() / samples.norm())


@dataclass(frozen=True)
class LineFit:
    fit_residual: float
    underfit_residual: float | None

    def describe(self) -> str:
        if self.underfit_residual is None:
            return f'degree-{NONLINEAR_TEST_DEGREE} residual {self.fit_residual:.1e}'
        return (f'fit residual {self.fit_residual:.1e}, '
                f'one degree lower {self.underfit_residual:.1e}')


def line_fit(evaluation: WireEvaluation, slots: frozenset[str],
             total_degree: int | None) -> LineFit:
    direction = random_direction(evaluation, slots)
    steps = torch.linspace(-1.0, 1.0, FIT_POINTS)
    samples = torch.stack([evaluation(scaled(direction, float(t))) for t in steps])
    if total_degree is None:
        return LineFit(
            fit_residual=relative_fit_residual(samples, steps, NONLINEAR_TEST_DEGREE),
            underfit_residual=None)
    return LineFit(
        fit_residual=relative_fit_residual(samples, steps, total_degree),
        underfit_residual=relative_fit_residual(samples, steps, total_degree - 1))


def line_fit_agrees(fit: LineFit) -> bool:
    if fit.underfit_residual is None:
        return fit.fit_residual > NONLINEAR_RESIDUAL_FLOOR
    return (fit.fit_residual < FIT_RESIDUAL_LIMIT
            and fit.underfit_residual > UNDERFIT_RESIDUAL_FLOOR)


def relative_mixed_difference(evaluation: WireEvaluation, first: str,
                              second: str) -> float:
    first_step = {first: torch.randn_like(evaluation.weights[first])}
    second_step = {second: torch.randn_like(evaluation.weights[second])}
    at_origin = evaluation({})
    mixed = (evaluation(first_step | second_step) - evaluation(first_step)
             - evaluation(second_step) + at_origin)
    return float(mixed.norm() / at_origin.norm())


def slot_pairs(slots: frozenset[str]) -> tuple[tuple[str, str], ...]:
    ordered = sorted(slots)
    return tuple((ordered[i], ordered[j]) for i in range(len(ordered))
                 for j in range(i + 1, len(ordered)))


def cross_terms_agree(evaluation: WireEvaluation, case: DegreeCase,
                      found: joint_slot_degree.JointClassification) -> tuple[bool, str]:
    agreements = []
    descriptions = []
    for first, second in slot_pairs(case.slots):
        size = relative_mixed_difference(evaluation, first, second)
        predicted = frozenset({first, second}) in found.cross_terms
        agreements.append((size > MIXED_DIFFERENCE_FLOOR) == predicted)
        descriptions.append(f'mixed difference {first},{second} {size:.1e}')
    return all(agreements), ', '.join(descriptions)


def classification_cases() -> dict[str, bool]:
    results = {}
    for name, case in degree_cases().items():
        graph = hg.Multigraph.from_morphism(case.model)
        found = joint_slot_degree.classify_joint_dependence(
            graph, case.target_wire(graph), case.slots)
        results[f'classification {name}'] = found == case.expected
        report(f'classification {name}', found == case.expected, found.describe())
        evaluation = wire_evaluation(case)
        fit = line_fit(evaluation, case.slots, found.total_degree)
        report(f'line fit {name}', line_fit_agrees(fit), fit.describe())
        results[f'line fit {name}'] = line_fit_agrees(fit)
        if found.dependence is not Dependence.NONLINEAR and len(case.slots) > 1:
            agrees, description = cross_terms_agree(evaluation, case, found)
            report(f'cross terms {name}', agrees, description)
            results[f'cross terms {name}'] = agrees
    return results


def mixed_difference_equals_product_of_steps() -> bool:
    evaluation = wire_evaluation(degree_cases()['chain W2 W1 x in {W1,W2}'])
    first_step = torch.randn_like(evaluation.weights['W1'])
    second_step = torch.randn_like(evaluation.weights['W2'])
    mixed = (evaluation({'W1': first_step, 'W2': second_step})
             - evaluation({'W1': first_step}) - evaluation({'W2': second_step})
             + evaluation({}))
    product = (evaluation.inputs @ first_step @ second_step).flatten()
    error = float((mixed - product).abs().max())
    report('chain mixed difference is x ΔW1 ΔW2', error < 1e-12, f'error {error:.1e}')
    return error < 1e-12


def change_of_variables_cases() -> dict[str, bool]:
    chain = chain_of_two_linears()
    graph = hg.Multigraph.from_morphism(chain)
    product_slot = joint_slot_degree.product_slot_of_linear_chain(graph, graph.cod[0])
    evaluation = wire_evaluation(degree_cases()['chain W2 W1 x in {W1,W2}'])
    product, = validate_affine_slots.run(
        product_slot.product,
        *(evaluation.weights[name] for name in product_slot.slot_names))
    single = single_linear_of_product()
    single_evaluation = WireEvaluation(
        compiled=validate_affine_slots.compiled_with_slots_as_inputs(single),
        inputs=evaluation.inputs, weights={'WM': product})
    agreement = float((single_evaluation({}) - evaluation({})).abs().max())
    hidden_size = min(CHAIN_SIZES[axis.uid._name.to_bodies()]
                      for shape in product_slot.hidden_shapes for axis in shape)
    rank = int(torch.linalg.matrix_rank(product))
    single_classification = joint_slot_degree.classify_joint_dependence_at_output(
        single, frozenset({'WM'}))
    fit = line_fit(single_evaluation, frozenset({'WM'}), 1)
    results = {
        'product slot gives the chain output': agreement < 1e-12,
        'product slot rank at most |f|': rank <= hidden_size < CHAIN_SIZES['m'],
        'single Linear affine in the product': (
            single_classification.dependence is Dependence.JOINTLY_AFFINE),
        'line fit in the product': line_fit_agrees(fit),
        'residual block is no Linear chain': raises_not_a_linear_chain(
            residual_around_chain()),
        'ffn is no Linear chain': raises_not_a_linear_chain(
            validate_affine_slots.feed_forward_network()),
    }
    details = {
        'product slot gives the chain output': f'error {agreement:.1e}',
        'product slot rank at most |f|': f'rank {rank}, |f| {hidden_size}, '
                                         f'|m| {CHAIN_SIZES["m"]}',
        'single Linear affine in the product': single_classification.describe(),
        'line fit in the product': fit.describe(),
        'residual block is no Linear chain': 'NotALinearChain raised',
        'ffn is no Linear chain': 'NotALinearChain raised',
    }
    for name, passed in results.items():
        report(name, passed, details[name])
    return results


def raises_not_a_linear_chain(model: cat.Morphism) -> bool:
    graph = hg.Multigraph.from_morphism(model)
    try:
        joint_slot_degree.product_slot_of_linear_chain(graph, graph.cod[0])
    except joint_slot_degree.NotALinearChain:
        return True
    return False


def report(name: str, passed: bool, detail: str) -> None:
    print(f'  {"ok  " if passed else "FAIL"}  {name:44} {detail}')


def cases() -> dict[str, bool]:
    torch.manual_seed(0)
    torch.set_default_dtype(torch.float64)
    return (classification_cases()
            | {'chain mixed difference': mixed_difference_equals_product_of_steps()}
            | change_of_variables_cases())


if __name__ == '__main__':
    results = cases()
    failed = [name for name, passed in results.items() if not passed]
    print('all ok' if not failed else f'FAILED: {failed}')
    sys.exit(1 if failed else 0)
