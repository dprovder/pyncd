# Claude Opus 5.5, effort 10.
'''One GPT-2 block, the final layer normalisation and the unembedding, as a morphism in Br.

The block reads the residual stream `R[x, m]` and a causal mask `R[x, x]`, which
holds one where the key position is at or before the query position and zero
elsewhere. It returns the residual stream after the attention sublayer and the
feed-forward sublayer, each of which reads a layer normalisation of the stream
and adds its result back onto it, as `GPT2Block` does in `transformers`.

The masked softmax is written as `exp(s) c / sum_s exp(s) c`, an exponential of
the scores multiplied by the mask and divided by its sum over the key position.
An additive mask broadcast over the heads would make `symmetry_rules.addition_rule`
refuse every map of the head axis, and the relative read of
`notebooks/classic/shared_mechanisms.read_back_from_every_position` is a `View`,
which has no symmetry rule and which `torch_compile` does not compile with a
stride of minus one. The exponential subtracts no maximum, so a score above 88
overflows in float32. The scores of GPT-2 small on the sentences of
`weight_space/experiment_gpt2_surgery.py` stay below that.

The gain and the bias of every layer normalisation are learned arrays of their
own, named after the normalisation, because `show_grabbed_parameters` names the
gain of every `ops.LayerNorm` `\\gamma`, and three normalisations would then share
one slot name. The GELU is the tanh approximation of `gelu_new`, written through
the identity `(1 + tanh u) / 2 = sigma(2 u)`, because `Numeric` has a sigmoid and
no hyperbolic tangent.

The parameters are named after the arrays of the released checkpoint: `c_attn`
split into its query, key and value thirds, the attention `c_proj`, the
feed-forward `c_fc` and `c_proj`, and `lm_head`. `pretrained_gpt2_weights` reads
them out of a `GPT2LMHeadModel`. The experiment is
`obsidian/00-meta/logs/2026-12-02 Editing Pretrained GPT-2.md`.
'''
from dataclasses import dataclass

import algebra.einops_simplification as einops_simplification
import construction_helpers as ch  # noqa: F401
import data_structure.Category as cat
import data_structure.Numeric as nm
import data_structure.Operators as ops
import data_structure.Term as fd

R = cat.Reals()
LAYER_NORM_EPSILON = nm.Integer(1) / nm.Integer(100000)
GELU_CUBIC_COEFFICIENT = nm.Integer(44715) / nm.Integer(1000000)

QUERY_WEIGHT = 'c_attn^{Q}'
KEY_WEIGHT = 'c_attn^{K}'
VALUE_WEIGHT = 'c_attn^{V}'
ATTENTION_OUTPUT_WEIGHT = 'c_proj^{attn}'
EXPANSION_WEIGHT = 'c_fc'
CONTRACTION_WEIGHT = 'c_proj^{mlp}'
UNEMBEDDING_WEIGHT = 'lm_head'
ATTENTION_NORM = 'ln_1'
FEED_FORWARD_NORM = 'ln_2'
FINAL_NORM = 'ln_f'


@dataclass(frozen=True)
class GPT2Axes:
    positions: cat.RawAxis
    model_width: cat.RawAxis
    heads: cat.RawAxis
    head_width: cat.RawAxis
    feed_forward_width: cat.RawAxis
    vocabulary: cat.RawAxis


@dataclass(frozen=True)
class GPT2Sizes:
    positions: int
    model_width: int
    heads: int
    head_width: int
    feed_forward_width: int
    vocabulary: int

    def by_axis_name(self) -> dict[str, int]:
        return {'x': self.positions, 'm': self.model_width, 'h': self.heads,
                'k': self.head_width, 'f': self.feed_forward_width,
                'v': self.vocabulary}


def gpt2_axes() -> GPT2Axes:
    return GPT2Axes(
        positions=cat.RawAxis.named('x'), model_width=cat.RawAxis.named('m'),
        heads=cat.RawAxis.named('h'), head_width=cat.RawAxis.named('k'),
        feed_forward_width=cat.RawAxis.named('f'), vocabulary=cat.RawAxis.named('v'))


def gain_name(norm: str) -> str:
    return f'\\gamma^{{{norm}}}'


def shift_name(norm: str) -> str:
    return f'\\beta^{{{norm}}}'


def bias_name(weight: str) -> str:
    return f'b_{{{weight}}}'


def stream(axes: GPT2Axes) -> cat.Array:
    return cat.Array(R, (axes.positions, axes.model_width))


def hold(array: cat.Array) -> cat.Morphism:
    return cat.ProdObject((array,)).identity()


def contract(inputs: tuple[tuple[einops_simplification.Entry, ...], ...],
             output: tuple[einops_simplification.Entry, ...]) -> cat.Broadcasted:
    return einops_simplification.einsum(inputs, output, R)


def add(inputs: tuple[tuple[einops_simplification.Entry, ...], ...],
        output: tuple[einops_simplification.Entry, ...]) -> cat.Broadcasted:
    return einops_simplification.einsum(inputs, output, R, operator=ops.AdditionOp())


def learned_vector(axis: cat.RawAxis, name: str) -> cat.Broadcasted:
    '''A `Linear` with no operands, which `show_grabbed_parameters` grabs as the
    array `R[axis]` it stands for.'''
    return cat.Broadcasted(
        operator=ops.Linear(name=fd.DynamicName.from_str(name)),
        input_weaves=(), output_weaves=(cat.Weave(R, (axis,)),), reindexings=(),
        backup_degree=cat.ProdObject(()))


def layer_norm(axes: GPT2Axes, norm: str) -> cat.Morphism:
    '''`gamma (z - mean z) / sqrt(var z + 1e-5) + beta` over the model width.'''
    positions, width = axes.positions, axes.model_width
    normalised = positions >> ops.LayerNorm.template(
        (width,), gain=False, bias=False, epsilon=LAYER_NORM_EPSILON)
    return ((normalised * learned_vector(width, gain_name(norm)))
            @ contract(((positions, width), (width,)), (positions, width))
            @ (hold(stream(axes)) * learned_vector(width, shift_name(norm)))
            @ add(((positions, width), (width,)), (positions, width)))


def project_heads(axes: GPT2Axes, name: str) -> cat.Morphism:
    return axes.positions >> ops.Linear.template(
        (axes.model_width,), (axes.heads, axes.head_width), name, bias=True)


def exponential() -> cat.Broadcasted:
    return ops.Arithmetic.template(nm.Power.template(nm.E, nm.x), name='e^{x}')


def reciprocal() -> cat.Broadcasted:
    return ops.Arithmetic.template(nm.x ** -1)


def scaled_by_head_width(head_width: int) -> cat.Broadcasted:
    return ops.Arithmetic.template(
        nm.x * (nm.Integer(1) / nm.SquareRoot(nm.Integer(head_width))),
        name='x / \\sqrt{|k|}')


def masked_attention_core(axes: GPT2Axes, head_width: int) -> cat.Morphism:
    '''`(Q[x, h, k], K[x, h, k], V[x, h, k], C[x, x]) -> softmax over the keys
    allowed by C of Q K^T / sqrt(|k|), applied to V`, as `[x, h, k]`.'''
    query = einops_simplification.IndexVariable('query', axes.positions)
    key = einops_simplification.IndexVariable('key', axes.positions)
    head = einops_simplification.IndexVariable('head', axes.heads)
    channel = einops_simplification.IndexVariable('channel', axes.head_width)
    scores = (head, query, key)
    values = cat.Array(R, (axes.positions, axes.heads, axes.head_width))
    mask = cat.Array(R, (axes.positions, axes.positions))
    attention_weights = cat.Array(R, (axes.heads, axes.positions, axes.positions))
    weights_unnormalised = (
        (contract(((query, head, channel), (key, head, channel)), scores)
         @ (axes.heads >> (axes.positions >> (axes.positions >> scaled_by_head_width(
             head_width))))
         @ (axes.heads >> (axes.positions >> (axes.positions >> exponential()))))
        * hold(values) * hold(mask))
    return (weights_unnormalised @ (1, 0, 2)
            @ (hold(values) * contract((scores, (query, key)), scores))
            @ (0, 1, 1)
            @ (hold(values) * hold(attention_weights)
               * (contract((scores,), (head, query))
                  @ (axes.heads >> (axes.positions >> reciprocal()))))
            @ (hold(values) * contract((scores, (head, query)), scores))
            @ (1, 0)
            @ contract((scores, (key, head, channel)), (query, head, channel)))


def attention_sublayer(axes: GPT2Axes, head_width: int) -> cat.Morphism:
    '''`(z[x, m], C[x, x]) -> z + c_proj(attention(ln_1(z)))`.'''
    state = stream(axes)
    mask = cat.Array(R, (axes.positions, axes.positions))
    projections = (project_heads(axes, QUERY_WEIGHT) * project_heads(axes, KEY_WEIGHT)
                   * project_heads(axes, VALUE_WEIGHT))
    return (cat.Rearrangement((0, 0, 1), (state, mask))
            @ (hold(state) * (layer_norm(axes, ATTENTION_NORM)
                              @ cat.Rearrangement((0, 0, 0), (state,))
                              @ projections) * hold(mask))
            @ (hold(state) * (masked_attention_core(axes, head_width)
                              @ (axes.positions >> ops.Linear.template(
                                  (axes.heads, axes.head_width), (axes.model_width,),
                                  ATTENTION_OUTPUT_WEIGHT, bias=True))))
            @ add(((axes.positions, axes.model_width),) * 2,
                  (axes.positions, axes.model_width)))


def gelu_tanh_approximation() -> cat.Broadcasted:
    '''`x (1 + tanh(sqrt(2 / pi) (x + 0.044715 x^3))) / 2`, written as
    `x sigma(2 sqrt(2 / pi) (x + 0.044715 x^3))`.'''
    pi = nm.Constant(nm.ConstantSymbol.PI)
    scale = nm.Integer(2) * nm.SquareRoot(nm.Integer(2) * pi ** -1)
    argument = scale * (nm.x + GELU_CUBIC_COEFFICIENT * nm.x ** 3)
    return ops.Arithmetic.template(nm.x * nm.Sigmoid(argument),
                                   name='\\mathrm{GELU}_{\\tanh}(x)')


def feed_forward_sublayer(axes: GPT2Axes) -> cat.Morphism:
    '''`z[x, m] -> z + c_proj(gelu(c_fc(ln_2(z))))`.'''
    state = stream(axes)
    return (cat.Rearrangement((0, 0), (state,))
            @ (hold(state) * (
                layer_norm(axes, FEED_FORWARD_NORM)
                @ (axes.positions >> ops.Linear.template(
                    (axes.model_width,), (axes.feed_forward_width,),
                    EXPANSION_WEIGHT, bias=True))
                @ (axes.positions >> (axes.feed_forward_width
                                      >> gelu_tanh_approximation()))
                @ (axes.positions >> ops.Linear.template(
                    (axes.feed_forward_width,), (axes.model_width,),
                    CONTRACTION_WEIGHT, bias=True))))
            @ add(((axes.positions, axes.model_width),) * 2,
                  (axes.positions, axes.model_width)))


def gpt2_block(axes: GPT2Axes, head_width: int) -> cat.Morphism:
    '''`(z[x, m], C[x, x]) -> z'[x, m]`, one block of GPT-2.'''
    return attention_sublayer(axes, head_width) @ feed_forward_sublayer(axes)


def unembedding(axes: GPT2Axes) -> cat.Morphism:
    '''`z[x, m] -> logits[x, v]`, the final layer normalisation and `lm_head`.'''
    return (layer_norm(axes, FINAL_NORM)
            @ (axes.positions >> ops.Linear.template(
                (axes.model_width,), (axes.vocabulary,), UNEMBEDDING_WEIGHT)))


def gpt2_block_with_unembedding(axes: GPT2Axes, head_width: int) -> cat.Morphism:
    '''`(z[x, m], C[x, x]) -> logits[x, v]`.'''
    return gpt2_block(axes, head_width) @ unembedding(axes)


def contraction_sublayer_output(axes: GPT2Axes) -> cat.Morphism:
    '''`g[x, f] -> c_proj(g)[x, m]`, the feed-forward contraction alone, read
    at the activations after the GELU.'''
    return axes.positions >> ops.Linear.template(
        (axes.feed_forward_width,), (axes.model_width,), CONTRACTION_WEIGHT, bias=True)
