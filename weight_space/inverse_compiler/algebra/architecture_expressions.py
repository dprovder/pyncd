# Claude Opus 5.5, effort 10.
'''The expressions on which the inverse compiler is run without a rule written for
any one of them.

Each builder returns an expression before `show_grabbed_parameters.grab_parameters`
and the sizes of its axes. The feed-forward network and the windowed policy come
from `weight_space.algebra.solver_tasks` and `weight_space.algebra.square_tasks`,
softmax attention from `notebooks/classic/attention_is_all_you_need.py`, the
recurrence of linear attention from `linear_attention/`, and the transformer block
from `weight_space.algebra.pretrained_gpt2_expression`. The residual network, the
recurrent network with weights inside its loop, the tied network, the network
whose weight is a parameter array read by an `Einops`, and the gated convolution
feeding linear attention are composed here from the same operators.
No rule was written or changed for `gated_convolution_into_linear_attention`. The
rule for `AdditionOp` was added after it, for the shifts of the GPT-2 layer
normalisations, and no slot of the composition is read by an `AdditionOp`.
'''
from dataclasses import dataclass

import algebra.einops_simplification as einops_simplification
import construction_helpers as ch  # noqa: F401
import data_structure.Category as cat
import data_structure.Numeric as nm
import data_structure.Operators as ops
import data_structure.Term as fd
import linear_attention.algebra.express_recurrent_form as express_recurrent_form
import notebooks.classic.attention_is_all_you_need as attention_is_all_you_need
import para.data_structure.Para as para
import weight_space.algebra.commutative_square as commutative_square
import weight_space.algebra.pretrained_gpt2_expression as pretrained_gpt2_expression
import weight_space.algebra.solver_tasks as solver_tasks
from linear_attention.algebra.recurrence_variants import LINEAR_ATTENTION, RecurrenceAxes

R = cat.Reals()
HIDDEN_STATE_SLOT = fd.DynamicName('H').capture(para.TapeSlot())
HIDDEN_OUTPUT_SLOT = fd.DynamicName('Y').capture(para.TapeSlot())


@dataclass(frozen=True)
class ArchitectureExpression:
    name: str
    model: cat.Morphism
    sizes: dict[str, int]


def hold(shape: tuple[cat.Axis, ...]) -> cat.Morphism:
    return cat.ProdObject((cat.Array(R, shape),)).identity()


def copied(shape: tuple[cat.Axis, ...]) -> cat.Rearrangement:
    return cat.Rearrangement((0, 0), (cat.Array(R, shape),))


def added(shape: tuple[cat.Axis, ...]) -> cat.Broadcasted:
    return einops_simplification.einsum((shape, shape), shape, R, ops.AdditionOp())


def multiplied(shape: tuple[cat.Axis, ...]) -> cat.Broadcasted:
    return einops_simplification.einsum((shape, shape), shape, R)


def sigmoid() -> cat.Broadcasted:
    return ops.Arithmetic.template(nm.Sigmoid(nm.x), name='\\sigma(x)')


def feed_forward_network() -> ArchitectureExpression:
    return ArchitectureExpression('feed-forward network', solver_tasks.feed_forward_network(),
                                  {'q': 1, 'm': 16, 'f': 32})


def residual_network() -> ArchitectureExpression:
    '''Two residual blocks `z + ReLU(z W_a) W_b` and a biased read-out.'''
    rows, width, hidden, out = (cat.RawAxis.named(name) for name in ('q', 'm', 'f', 'o'))
    stream = (rows, width)

    def residual_block(first: str, second: str) -> cat.Morphism:
        return (copied(stream)
                @ (hold(stream) * (rows >> (ops.Linear.template('m', 'f', name=first)
                                            @ ops.ReLU.template(name='ReLU')
                                            @ ops.Linear.template('f', 'm', name=second))))
                @ added(stream))
    model = (residual_block('1', '2') @ residual_block('3', '4')
             @ (rows >> ops.Linear.template('m', 'o', name='5', bias=True)))
    return ArchitectureExpression('residual network', model,
                                  {'q': 1, 'm': 8, 'f': 16, 'o': 6})


def softmax_attention() -> ArchitectureExpression:
    return ArchitectureExpression('softmax attention',
                                  attention_is_all_you_need.encoder_self_attention(),
                                  {'x': 4, 'm': 12, 'h': 2, 'k': 4})


def projected_linear_attention(tokens: cat.RawAxis, width: cat.RawAxis
                               ) -> cat.Morphism:
    '''`x[t, m]` to the linear attention recurrence of its query, key and value
    projections, projected back to the width.'''
    heads, key_channels, value_channels = (cat.RawAxis.named(name) for name in 'hkd')
    axes = RecurrenceAxes(tokens=tokens, heads=heads, key_channels=key_channels,
                          value_channels=value_channels)
    return (cat.Rearrangement((0, 0, 0), (cat.Array(R, (tokens, width)),))
            @ ((tokens >> ops.Linear.template((width,), (heads, key_channels), name='Q'))
               * (tokens >> ops.Linear.template((width,), (heads, key_channels), name='K'))
               * (tokens >> ops.Linear.template((width,), (heads, value_channels), name='V')))
            @ express_recurrent_form.recurrent_form(LINEAR_ATTENTION, axes)
            @ (tokens >> ops.Linear.template((heads, value_channels), (width,), name='O')))


def linear_attention() -> ArchitectureExpression:
    tokens, width = cat.RawAxis.named('x'), cat.RawAxis.named('m')
    return ArchitectureExpression('linear attention', projected_linear_attention(tokens, width),
                                  {'x': 5, 'm': 6, 'h': 2, 'k': 3, 'd': 3})


def windowed_convolution() -> ArchitectureExpression:
    '''A centred window of three positions over `p`, a `Linear` over the window and
    the channels at every position, and a `Linear` over every position.'''
    batch, positions, offsets, channels = (cat.RawAxis.named(name) for name in 'qpkc')
    window = commutative_square.window_row(positions, offsets, -1)
    window_view = ops.View.template(
        reindexing=(cat.ProdObject((batch,)).identity(), window,
                    cat.ProdObject((channels,)).identity()), name='win')
    model = window_view @ (batch >> (
        (positions >> (ops.Linear.template(('k', 'c'), ('h',), name='1')
                       @ ops.ReLU.template(name='ReLU')))
        @ ops.Linear.template(('p', 'h'), ('a',), name='2')))
    return ArchitectureExpression('convolutional network', model,
                                  {'q': 1, 'p': 6, 'k': 3, 'c': 3, 'h': 5, 'a': 4})


def one_step_of_the_recurrent_network(tokens: cat.RawAxis, width: cat.RawAxis,
                                      hidden: cat.RawAxis, counter: nm.Numeric
                                      ) -> cat.Morphism:
    '''`h' = ReLU(x_t W_in + h W_rec)`, written at token `t` of the outputs.'''
    state, outputs = (hidden,), (tokens, hidden)
    return (
        (express_recurrent_form.read_at(tokens, counter, (width,))
         * para.StreamGrab(tape=HIDDEN_STATE_SLOT, size=cat.Array(R, state))
         * para.StreamGrab(tape=HIDDEN_OUTPUT_SLOT, size=cat.Array(R, outputs)))
        @ (ops.Linear.template('m', 'n', name='in') * ops.Linear.template('n', 'n', name='rec')
           * hold(outputs))
        @ ((added(state) @ ops.ReLU.template(name='ReLU')) * hold(outputs))
        @ cat.Rearrangement((0, 0, 1), (cat.Array(R, state), cat.Array(R, outputs)))
        @ (hold(state) * express_recurrent_form.write_at(tokens, counter, state)
           * hold(outputs))
        @ (hold(state) * added(outputs))
        @ (copied(state) * copied(outputs))
        @ (para.StreamDrop(tape=HIDDEN_STATE_SLOT, size=cat.Array(R, state)) * hold(state)
           * para.StreamDrop(tape=HIDDEN_OUTPUT_SLOT, size=cat.Array(R, outputs))
           * hold(outputs)))


def recurrent_network() -> ArchitectureExpression:
    '''An Elman network over the tokens, whose input and recurrent weights are read
    inside the loop, and a read-out after it.'''
    tokens, width, hidden, out = (cat.RawAxis.named(name) for name in 'xmno')
    counter_name = express_recurrent_form.counter_named(tokens)
    loop = cat.Block.template(
        one_step_of_the_recurrent_network(tokens, width, hidden,
                                          nm.FreeNumeric.named(counter_name)),
        title='\\text{One Token}', repetition=tokens.local_size(), index_name=counter_name)
    starting = ((express_recurrent_form.zeros_over((hidden,))
                 @ para.Drop(tape=HIDDEN_STATE_SLOT, size=cat.Array(R, (hidden,))))
                * (express_recurrent_form.zeros_over((tokens, hidden))
                   @ para.Drop(tape=HIDDEN_OUTPUT_SLOT, size=cat.Array(R, (tokens, hidden)))))
    model = ((starting * hold((tokens, width))) @ loop
             @ cat.Rearrangement((1,), (cat.Array(R, (hidden,)),
                                        cat.Array(R, (tokens, hidden))))
             @ (tokens >> ops.Linear.template('n', 'o', name='out')))
    return ArchitectureExpression('recurrent network', model,
                                  {'x': 4, 'm': 5, 'n': 6, 'o': 3})


def tied_network() -> ArchitectureExpression:
    '''`ReLU(x T) + x T`, two `Linear`s of one name, so one slot read twice at the
    same key.'''
    rows, width = cat.RawAxis.named('q'), cat.RawAxis.named('m')
    stream = (rows, width)
    model = (copied(stream)
             @ ((rows >> (ops.Linear.template('m', 'm', name='T')
                          @ ops.ReLU.template(name='ReLU')))
                * (rows >> ops.Linear.template('m', 'm', name='T')))
             @ added(stream)
             @ (rows >> ops.Linear.template('m', 'm', name='out')))
    return ArchitectureExpression('tied network', model, {'q': 1, 'm': 6})


def self_composed_network() -> ArchitectureExpression:
    '''`ReLU(x T) T`, one slot read a second time at a key it reaches.'''
    rows = cat.RawAxis.named('q')
    model = rows >> (ops.Linear.template('m', 'm', name='T') @ ops.ReLU.template(name='ReLU')
                     @ ops.Linear.template('m', 'm', name='T'))
    return ArchitectureExpression('self-composed network', model, {'q': 1, 'm': 6})


def learned_array(shape: tuple[cat.Axis, ...], name: str) -> cat.Broadcasted:
    '''A `Linear` with no operands, which `show_grabbed_parameters` grabs as the
    array `R[shape]` it stands for.'''
    return cat.Broadcasted(
        operator=ops.Linear(name=fd.DynamicName.from_str(name)),
        input_weaves=(), output_weaves=(cat.Weave(R, shape),), reindexings=(),
        backup_degree=cat.ProdObject(()))


def contracted_parameter_network() -> ArchitectureExpression:
    '''`ReLU(x P) W_out`, with `P` a parameter array contracted against `x` by an
    `Einops`, so that the slot `P` is read by a contraction and not by a `Linear`.'''
    rows, width, hidden = (cat.RawAxis.named(name) for name in 'qmf')
    contraction = einops_simplification.einsum(((rows, width), (width, hidden)),
                                               (rows, hidden), R)
    model = ((hold((rows, width)) * learned_array((width, hidden), 'P')) @ contraction
             @ (rows >> (ops.ReLU.template(name='ReLU')
                         @ ops.Linear.template('f', 'm', name='out'))))
    return ArchitectureExpression('contracted parameter network', model,
                                  {'q': 1, 'm': 8, 'f': 12})


def small_transformer_block() -> ArchitectureExpression:
    '''One GPT-2 block with the final normalisation and the unembedding, at random
    small sizes: biased `Linear`s, learned gains and shifts, masked softmax.'''
    axes = pretrained_gpt2_expression.gpt2_axes()
    head_width = 3
    return ArchitectureExpression(
        'transformer block', pretrained_gpt2_expression.gpt2_block_with_unembedding(
            axes, head_width),
        {'x': 4, 'm': 6, 'h': 2, 'k': head_width, 'f': 12, 'v': 7})


def gated_convolution_into_linear_attention() -> ArchitectureExpression:
    '''`y = x + LA(σ(x W_g) ⊙ conv(x))`, a causal window of three tokens with a
    `Linear` over the window and the channels, gated elementwise by a sigmoid of
    another projection, fed to linear attention, and added back to its input.'''
    tokens, offsets, width = (cat.RawAxis.named(name) for name in ('x', 'w', 'm'))
    stream = (tokens, width)
    causal_window = commutative_square.window_row(tokens, offsets, -2)
    windowed = ops.View.template(
        reindexing=(causal_window, cat.ProdObject((width,)).identity()), name='win')
    convolution = windowed @ (tokens >> ops.Linear.template(('w', 'm'), ('m',), name='conv'))
    gate = tokens >> (ops.Linear.template('m', 'm', name='gate')
                      @ (width >> sigmoid()))
    gated = (cat.Rearrangement((0, 0), (cat.Array(R, stream),))
             @ (gate * convolution) @ multiplied(stream))
    model = (copied(stream)
             @ (hold(stream) * (gated @ projected_linear_attention(tokens, width)))
             @ added(stream))
    return ArchitectureExpression('gated convolution into linear attention', model,
                                  {'x': 6, 'w': 3, 'm': 4, 'h': 2, 'k': 2, 'd': 2})
