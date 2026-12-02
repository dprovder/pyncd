# Claude Opus 5.5, effort 10.
'''Random constrained edits of a feed-forward network and of the encoder
self-attention of `notebooks/classic/attention_is_all_you_need.py`, for the
validator and the benchmark of `weight_space.algebra.constrained_edit`.

A Gaussian weight is drawn from a normal distribution scaled by the inverse
square root of the size of its input positions. An orthogonal weight, read as a
matrix from its input positions to its output positions, has orthonormal columns
or orthonormal rows, whichever its shape allows, and is the factor `Q` of the QR
decomposition of a Gaussian matrix. Each target is the unedited output at
the edited input plus normal noise of standard deviation `TARGET_SHIFT`, unless
another shift is given.
'''
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum

import torch

import construction_helpers as ch  # noqa: F401
import data_structure.Category as cat
import data_structure.Operators as ops
import notebooks.classic.attention_is_all_you_need as attention_is_all_you_need
import weight_space.algebra.constrained_edit as constrained_edit
import weight_space.algebra.structured_jacobian as structured_jacobian

TARGET_SHIFT = 0.1


class WeightDistribution(Enum):
    GAUSSIAN = 'gaussian'
    ORTHOGONAL = 'orthogonal'


@dataclass(frozen=True)
class CompiledEditSetting:
    '''A flattened model with its sizes, and a sampler of random inputs.
    `draw_inputs(count)` returns one input of `count` rows for the feed-forward
    network, and `count` inputs of one sequence each for attention.'''
    flat: structured_jacobian.FlatParametrisedModel
    sizes: dict[str, int]
    draw_inputs: Callable[[int], list[constrained_edit.ModelInputs]]


def feed_forward_network() -> cat.Morphism:
    return cat.RawAxis.named('q') >> (
        ops.Linear.template('m', 'f', name='1')
        @ ops.ReLU.template(name='ReLU')
        @ ops.Linear.template('f', 'm', name='2'))


def array_shape(array: cat.Array, sizes: dict[str, int]) -> list[int]:
    return [sizes[axis.uid._name.to_bodies()] for axis in array.shape()]


def random_weight(shape: list[int], input_rank: int,
                  distribution: WeightDistribution) -> torch.Tensor:
    fan_in = int(torch.tensor(shape[:input_rank]).prod())
    fan_out = int(torch.tensor(shape[input_rank:]).prod())
    match distribution:
        case WeightDistribution.GAUSSIAN:
            return torch.randn(*shape, dtype=torch.float64) / fan_in ** 0.5
        case WeightDistribution.ORTHOGONAL:
            tall, _ = torch.linalg.qr(torch.randn(
                max(fan_in, fan_out), min(fan_in, fan_out), dtype=torch.float64))
            return (tall if fan_in >= fan_out else tall.T).reshape(shape)


def random_weights(flat: structured_jacobian.FlatParametrisedModel,
                   sizes: dict[str, int],
                   distribution: WeightDistribution) -> constrained_edit.Weights:
    return {name: random_weight(
        array_shape(wire.obj, sizes),
        structured_jacobian.find_slot_site(flat, name).input_rank, distribution)
        for name, wire in flat.slot_wires}


def feed_forward_setting(model_size: int, hidden_size: int) -> CompiledEditSetting:
    sizes = {'q': 1, 'm': model_size, 'f': hidden_size}

    def draw_inputs(count: int) -> list[constrained_edit.ModelInputs]:
        return [(torch.randn(count, model_size, dtype=torch.float64),)]
    return CompiledEditSetting(
        flat=structured_jacobian.flatten_parametrised_model(feed_forward_network()),
        sizes=sizes, draw_inputs=draw_inputs)


def attention_setting(sizes: dict[str, int]) -> CompiledEditSetting:
    flat = structured_jacobian.flatten_parametrised_model(
        attention_is_all_you_need.encoder_self_attention())

    def draw_inputs(count: int) -> list[constrained_edit.ModelInputs]:
        return [tuple(torch.randn(*array_shape(wire.obj, sizes), dtype=torch.float64)
                      for wire in flat.model_inputs) for _ in range(count)]
    return CompiledEditSetting(flat=flat, sizes=sizes, draw_inputs=draw_inputs)


@dataclass(frozen=True)
class SlotEditCase:
    factors: structured_jacobian.CompiledSlotFactors
    problem: constrained_edit.ConstrainedEditProblem


def random_slot_edit(setting: CompiledEditSetting, slot_name: str, edited_count: int,
                     protected_count: int, target_shift: float = TARGET_SHIFT,
                     distribution: WeightDistribution = WeightDistribution.GAUSSIAN
                     ) -> SlotEditCase:
    factors = structured_jacobian.compile_slot_factors(
        setting.flat, slot_name, setting.sizes)
    weights = random_weights(setting.flat, setting.sizes, distribution)
    edited_inputs = setting.draw_inputs(edited_count)
    unedited_outputs = [factors.model_of(*inputs, *weights.values())
                        for inputs in edited_inputs]
    targets = [output + target_shift * torch.randn_like(output)
               for output in unedited_outputs]
    return SlotEditCase(
        factors=factors,
        problem=constrained_edit.constrained_edit_problem(
            factors.model_of, weights, edited_inputs, targets,
            setting.draw_inputs(protected_count)))
