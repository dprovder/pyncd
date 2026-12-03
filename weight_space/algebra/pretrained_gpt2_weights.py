# Claude Opus 5.5, effort 10.
'''The weights of a `transformers` GPT-2 model as values of the slots of
`weight_space.algebra.pretrained_gpt2_expression`, and the compiled expression.

`transformers` stores every projection as a `Conv1D`, whose weight is
`[input, output]`, which is the order of the weight of an `ops.Linear` here. The
`c_attn` weight of a layer holds the query, key and value projections side by
side, each with its heads in contiguous blocks of the head width, so its thirds
are reshaped to `[m, h, k]`. `lm_head` is stored as `[v, m]` and transposed.

`compiled_expression` compiles a grabbed expression with every slot as an
operand, in the order of `structured_jacobian.FlatParametrisedModel.slot_wires`,
and `compiled_wire` compiles the operations reaching one wire. The size of each
axis is bound only in the `Arithmetic` formulas, as `structured_jacobian` does.
'''
import copy
from collections.abc import Callable
from dataclasses import dataclass

import torch
import transformers

import data_structure.Category as cat
import data_structure.Term as fd
import graphs.data_structure.Hypergraph as hg
import para.processing.show_grabbed_parameters as show_grabbed_parameters
import weight_space.algebra.pretrained_gpt2_expression as pretrained_gpt2_expression
import weight_space.algebra.structured_jacobian as structured_jacobian

type SlotWeights = dict[str, torch.Tensor]
type CompiledFunction = Callable[..., torch.Tensor]

HUGGING_FACE_REPOSITORY = 'openai-community/gpt2'
HUGGING_FACE_COMMIT = '607a30d783dfa663caf39e06633721c8d4cfcd7e'


class SlotNotInExpression(KeyError):
    pass


def learned_array_slot_of(array_name: str) -> str:
    return show_grabbed_parameters.learned_array_name(
        fd.DynamicName.from_str(array_name)).to_bodies()


def weight_slot_of(operator_name: str) -> str:
    return show_grabbed_parameters.parameter_name(
        'W', 'weight', fd.DynamicName.from_str(operator_name)).to_bodies()


def bias_slot_of(operator_name: str) -> str:
    return show_grabbed_parameters.parameter_name(
        'b', 'bias', fd.DynamicName.from_str(operator_name)).to_bodies()


def sizes_of(config: transformers.GPT2Config,
             positions: int) -> pretrained_gpt2_expression.GPT2Sizes:
    return pretrained_gpt2_expression.GPT2Sizes(
        positions=positions, model_width=config.n_embd, heads=config.n_head,
        head_width=config.n_embd // config.n_head,
        feed_forward_width=config.n_inner or 4 * config.n_embd,
        vocabulary=config.vocab_size)


def block_weights(model: transformers.GPT2LMHeadModel, layer: int) -> SlotWeights:
    expression = pretrained_gpt2_expression
    block = model.transformer.h[layer]
    width, heads = model.config.n_embd, model.config.n_head
    head_width = width // heads
    attention_weight = block.attn.c_attn.weight.detach()
    attention_bias = block.attn.c_attn.bias.detach()
    learned_arrays = {
        expression.gain_name(expression.ATTENTION_NORM): block.ln_1.weight,
        expression.shift_name(expression.ATTENTION_NORM): block.ln_1.bias,
        expression.gain_name(expression.FEED_FORWARD_NORM): block.ln_2.weight,
        expression.shift_name(expression.FEED_FORWARD_NORM): block.ln_2.bias,
    }
    slots = {learned_array_slot_of(name): value.detach()
             for name, value in learned_arrays.items()}
    slots |= {
        weight_slot_of(expression.EXPANSION_WEIGHT): block.mlp.c_fc.weight.detach(),
        weight_slot_of(expression.CONTRACTION_WEIGHT): block.mlp.c_proj.weight.detach(),
        weight_slot_of(expression.ATTENTION_OUTPUT_WEIGHT):
            block.attn.c_proj.weight.detach().reshape(heads, head_width, width),
        bias_slot_of(expression.EXPANSION_WEIGHT): block.mlp.c_fc.bias.detach(),
        bias_slot_of(expression.CONTRACTION_WEIGHT): block.mlp.c_proj.bias.detach(),
        bias_slot_of(expression.ATTENTION_OUTPUT_WEIGHT): block.attn.c_proj.bias.detach(),
    }
    for third, name in enumerate((expression.QUERY_WEIGHT, expression.KEY_WEIGHT,
                                  expression.VALUE_WEIGHT)):
        columns = slice(third * width, (third + 1) * width)
        slots[weight_slot_of(name)] = attention_weight[:, columns].reshape(width, heads, head_width)
        slots[bias_slot_of(name)] = attention_bias[columns].reshape(heads, head_width)
    return slots


def unembedding_weights(model: transformers.GPT2LMHeadModel) -> SlotWeights:
    expression = pretrained_gpt2_expression
    return {
        learned_array_slot_of(expression.gain_name(expression.FINAL_NORM)):
            model.transformer.ln_f.weight.detach(),
        learned_array_slot_of(expression.shift_name(expression.FINAL_NORM)):
            model.transformer.ln_f.bias.detach(),
        weight_slot_of(expression.UNEMBEDDING_WEIGHT): model.lm_head.weight.detach().T,
    }


def ordered_weights(flat: structured_jacobian.FlatParametrisedModel,
                    weights: SlotWeights) -> tuple[torch.Tensor, ...]:
    missing = [name for name in flat.slot_names() if name not in weights]
    if missing:
        raise SlotNotInExpression(f'no value for slots {missing} among {sorted(weights)}')
    return tuple(weights[name] for name in flat.slot_names())


@dataclass(frozen=True)
class CompiledExpression:
    flat: structured_jacobian.FlatParametrisedModel
    output_of: CompiledFunction

    def __call__(self, model_inputs: tuple[torch.Tensor, ...],
                 weights: SlotWeights) -> torch.Tensor:
        return self.output_of(*model_inputs, *ordered_weights(self.flat, weights))


def compiled_expression(model: cat.Morphism,
                        sizes: pretrained_gpt2_expression.GPT2Sizes) -> CompiledExpression:
    flat = structured_jacobian.flatten_parametrised_model(model)
    return CompiledExpression(flat=flat, output_of=compiled_wire(flat, flat.model_outputs,
                                                                 sizes))


def compiled_wire(flat: structured_jacobian.FlatParametrisedModel,
                  wires: tuple[hg.HypergraphObject, ...],
                  sizes: pretrained_gpt2_expression.GPT2Sizes) -> CompiledFunction:
    return structured_jacobian.compile_subgraph(
        flat.operations, (*flat.model_inputs, *(wire for _, wire in flat.slot_wires)),
        wires, sizes.by_axis_name())


def causal_mask(positions: int, dtype: torch.dtype) -> torch.Tensor:
    return torch.tril(torch.ones(positions, positions, dtype=dtype))


def residual_streams(model: transformers.GPT2LMHeadModel,
                     token_ids: torch.Tensor) -> tuple[torch.Tensor, ...]:
    '''The residual stream entering each block, for one sequence, and the stream
    leaving the last block before the final layer normalisation.'''
    captured: list[torch.Tensor] = []
    handle = model.transformer.ln_f.register_forward_hook(
        lambda module, inputs, output: captured.append(inputs[0].detach()))
    with torch.no_grad():
        outputs = model(token_ids.unsqueeze(0), output_hidden_states=True)
    handle.remove()
    entering = tuple(state[0] for state in outputs.hidden_states[:-1])
    return (*entering, captured[0][0])


def with_block_weights(model: transformers.GPT2LMHeadModel, layer: int,
                       slots: SlotWeights) -> transformers.GPT2LMHeadModel:
    '''A copy of `model` whose block `layer` holds `slots`, written back in the
    layout `block_weights` reads.'''
    expression = pretrained_gpt2_expression
    changed = copy.deepcopy(model)
    block = changed.transformer.h[layer]
    width = model.config.n_embd
    attention_thirds = [slots[weight_slot_of(name)].reshape(width, width)
                        for name in (expression.QUERY_WEIGHT, expression.KEY_WEIGHT,
                                     expression.VALUE_WEIGHT)]
    attention_biases = [slots[bias_slot_of(name)].reshape(width)
                        for name in (expression.QUERY_WEIGHT, expression.KEY_WEIGHT,
                                     expression.VALUE_WEIGHT)]
    written = {
        block.ln_1.weight: slots[learned_array_slot_of(
            expression.gain_name(expression.ATTENTION_NORM))],
        block.ln_1.bias: slots[learned_array_slot_of(
            expression.shift_name(expression.ATTENTION_NORM))],
        block.ln_2.weight: slots[learned_array_slot_of(
            expression.gain_name(expression.FEED_FORWARD_NORM))],
        block.ln_2.bias: slots[learned_array_slot_of(
            expression.shift_name(expression.FEED_FORWARD_NORM))],
        block.attn.c_attn.weight: torch.cat(attention_thirds, dim=1),
        block.attn.c_attn.bias: torch.cat(attention_biases),
        block.attn.c_proj.weight: slots[weight_slot_of(
            expression.ATTENTION_OUTPUT_WEIGHT)].reshape(width, width),
        block.attn.c_proj.bias: slots[bias_slot_of(expression.ATTENTION_OUTPUT_WEIGHT)],
        block.mlp.c_fc.weight: slots[weight_slot_of(expression.EXPANSION_WEIGHT)],
        block.mlp.c_fc.bias: slots[bias_slot_of(expression.EXPANSION_WEIGHT)],
        block.mlp.c_proj.weight: slots[weight_slot_of(expression.CONTRACTION_WEIGHT)],
        block.mlp.c_proj.bias: slots[bias_slot_of(expression.CONTRACTION_WEIGHT)],
    }
    with torch.no_grad():
        for parameter, value in written.items():
            parameter.copy_(value.to(parameter.dtype))
    return changed
