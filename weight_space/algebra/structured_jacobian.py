'''The Jacobian of a model's output with respect to one weight slot, in factored form.

Written by Claude Opus 5.5, effort 10.

A slot is a `Grab` written by `show_grabbed_parameters.grab_parameters`. Its
weight is the first operand of one `Linear`, and the second operand of that
`Linear` is the activation the weight is applied to. The `Linear` is linear in the
weight, so the derivative of its result `z` with respect to the weight is the
activation tensored with the identity on the weight's output positions. The
derivative of the model output with respect to `z` is the derivative of the rest
of the model, here called the downstream map. When the result of the `Linear` is
itself a model output, the downstream map is the identity.

The edits of the weight that leave the outputs at a set of protected inputs
unchanged to first order are the null space of the Jacobian. The Jacobian is the
downstream map composed with the activation tensored with the identity. Let `A`
stack the activation at every protected input and every broadcast position, one
row each, and let the columns of `V` span the row space of `A`. An edit whose
input side lies orthogonal to `V` leaves every `z` unchanged. The other edits are
`V C`, and `C` must lie in the null space of the small matrix `M` formed by the
downstream map applied to `A V C`. `M` has `rank(A)` times the output size of the
weight columns, and is not formed at all when the downstream map is the identity,
because `M` is then injective.

The note is `obsidian/06-practice/research/weight-space-programming.md`.
'''
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch

import construction_helpers as ch  # noqa: F401
import data_structure.Category as cat
import data_structure.Numeric as nm
import data_structure.Operators as ops
import data_structure.Term as fd
import graphs.data_structure.Hypergraph as hg
import graphs.processing.Hypergraph2Morphism as h2m
import graphs.processing.leaf_splicing as leaf_splicing
import para.data_structure.Para as para
import para.processing.show_grabbed_parameters as show_grabbed_parameters
import torch_compile.torch_compile as tc

RELATIVE_RANK_TOLERANCE = 1e-9


class SlotSiteError(ValueError):
    pass


@dataclass(frozen=True)
class FlatParametrisedModel:
    '''A grabbed model with its blocks removed and its `Grab` roots taken out.
    `slot_wires` holds the wire each slot's `Grab` wrote, by slot name, sorted.'''
    model_inputs: fd.Prod[hg.HypergraphObject]
    model_outputs: fd.Prod[hg.HypergraphObject]
    slot_wires: tuple[tuple[str, hg.HypergraphObject], ...]
    operations: fd.Prod[hg.HypergraphRoot]

    def slot_wire(self, slot_name: str) -> hg.HypergraphObject:
        for name, wire in self.slot_wires:
            if name == slot_name:
                return wire
        raise SlotSiteError(
            f'slot {slot_name!r} is not among {[name for name, _ in self.slot_wires]}')

    def slot_names(self) -> tuple[str, ...]:
        return tuple(name for name, _ in self.slot_wires)


@dataclass(frozen=True)
class SlotSite:
    '''The `Linear` consuming a slot's weight at operand position 0, with the
    activation at operand position 1. The weight's first `input_rank` positions
    are contracted with the activation's target, and the rest are the target of
    `slot_output`.'''
    slot_name: str
    consumer: hg.HypergraphRoot
    weight: hg.HypergraphObject
    activation: hg.HypergraphObject
    slot_output: hg.HypergraphObject
    input_rank: int
    activation_target_positions: tuple[int, ...]
    downstream_is_identity: bool


@dataclass(frozen=True)
class CompiledSlotFactors:
    '''The compiled pieces of the factored Jacobian of one slot.

    Each function reads the model inputs followed by every slot's weight in slot
    order. `activation_of` returns the slot's activation. `consumer_of` returns
    the slot's `Linear` applied to a weight and an activation. `downstream_of`
    reads the model inputs, the slot output and the weights, and returns the model
    output. It is `None` when the slot output is a model output.'''
    site: SlotSite
    model_of: Callable[..., torch.Tensor]
    activation_of: Callable[..., torch.Tensor]
    consumer_of: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
    downstream_of: Callable[..., torch.Tensor] | None


@dataclass(frozen=True)
class FactoredJacobian:
    '''The Jacobian of the protected outputs with respect to one slot.

    `stacked_activation` is `A`, with one row per protected input and broadcast
    position and one column per entry of the weight's input positions.
    `activation_row_space` is `V`, with `rank(A)` orthonormal columns.
    `downstream_on_row_space` is `M`, the protected outputs as a linear map of the
    coefficients `C` of an edit `V C`, with `C` flattened in row-major order over
    (rank, weight output entries). It is `None` when the downstream map is the
    identity.'''
    slot_name: str
    weight_input_axes: tuple[str, ...]
    weight_output_axes: tuple[str, ...]
    weight_shape: tuple[int, ...]
    stacked_activation: torch.Tensor
    activation_row_space: torch.Tensor
    downstream_on_row_space: torch.Tensor | None

    def input_size(self) -> int:
        return self.stacked_activation.shape[1]

    def output_size(self) -> int:
        return int(torch.tensor(self.weight_shape).prod()) // self.input_size()

    def stored_entries(self) -> int:
        stored = self.stacked_activation.numel() + self.activation_row_space.numel()
        if self.downstream_on_row_space is not None:
            stored += self.downstream_on_row_space.numel()
        return stored


@dataclass(frozen=True)
class ProtectedNullSpace:
    '''The edits of one slot that leave the protected outputs unchanged to first
    order. `free_input_directions` spans the complement of the activation row
    space. `row_space` is `V`, and `row_space_null_coefficients` has orthonormal
    columns spanning the null space of `M`, empty when `M` is injective.'''
    weight_shape: tuple[int, ...]
    free_input_directions: torch.Tensor
    row_space: torch.Tensor
    row_space_null_coefficients: torch.Tensor

    def project_onto_free_input_directions(self, edit: torch.Tensor) -> torch.Tensor:
        '''The part of the null space that leaves every slot output unchanged.'''
        as_matrix = edit.reshape(self.row_space.shape[0], -1)
        return (self.free_input_directions @ (
            self.free_input_directions.T @ as_matrix)).reshape(self.weight_shape)

    def project_onto_row_space_null(self, edit: torch.Tensor) -> torch.Tensor:
        '''The part of the null space that changes the slot outputs and relies on
        the downstream map to cancel the change.'''
        as_matrix = edit.reshape(self.row_space.shape[0], -1)
        coefficients = (self.row_space.T @ as_matrix).reshape(-1)
        kept_coefficients = self.row_space_null_coefficients @ (
            self.row_space_null_coefficients.T @ coefficients)
        return (self.row_space @ kept_coefficients.reshape(
            self.row_space.shape[1], -1)).reshape(self.weight_shape)

    def project(self, edit: torch.Tensor) -> torch.Tensor:
        return (self.project_onto_free_input_directions(edit)
                + self.project_onto_row_space_null(edit))

    def dimension(self) -> int:
        output_size = (int(torch.tensor(self.weight_shape).prod())
                       // self.row_space.shape[0])
        return (self.free_input_directions.shape[1] * output_size
                + self.row_space_null_coefficients.shape[1])

    def as_matrix(self) -> torch.Tensor:
        entries = int(torch.tensor(self.weight_shape).prod())
        identity = torch.eye(entries, dtype=self.row_space.dtype)
        return torch.stack([self.project(column.reshape(self.weight_shape)).reshape(-1)
                            for column in identity], dim=1)


def flatten_parametrised_model(model: cat.Morphism) -> FlatParametrisedModel:
    graph = hg.Multigraph.from_morphism(show_grabbed_parameters.grab_parameters(model))
    leaves = tuple(leaf_splicing.all_leaves(graph))
    grabs = sorted((leaf for leaf in leaves if isinstance(leaf.wraps, para.Grab)),
                   key=lambda leaf: leaf.wraps.tape.uid._name.to_bodies())
    return FlatParametrisedModel(
        model_inputs=graph.dom,
        model_outputs=graph.cod,
        slot_wires=tuple((grab.wraps.tape.uid._name.to_bodies(), grab.cod[0])
                         for grab in grabs),
        operations=tuple(leaf for leaf in leaves if leaf not in grabs))


def find_slot_site(flat: FlatParametrisedModel, slot_name: str) -> SlotSite:
    weight = flat.slot_wire(slot_name)
    consumers = [operation for operation in flat.operations if weight in operation.dom]
    if len(consumers) != 1:
        raise SlotSiteError(
            f'slot {slot_name!r} is read by {len(consumers)} operations, where the '
            f'factored Jacobian is written for one')
    consumer = consumers[0]
    linear = consumer.wraps
    if not (isinstance(linear, cat.Broadcasted) and isinstance(linear.operator, ops.Linear)
            and len(consumer.dom) == 2 and consumer.dom[0] == weight):
        raise SlotSiteError(
            f'slot {slot_name!r} is read by {type(linear).__name__} at operand '
            f'positions {[i for i, wire in enumerate(consumer.dom) if wire == weight]}'
            f', where a Linear reading it at position 0 of two operands is required')
    activation_weave = linear.input_weaves[1]
    activation_target_positions = tuple(
        i for i, entry in enumerate(activation_weave._shape)
        if entry is not cat.WeaveMode.TILED)
    return SlotSite(
        slot_name=slot_name,
        consumer=consumer,
        weight=weight,
        activation=consumer.dom[1],
        slot_output=consumer.cod[0],
        input_rank=len(activation_target_positions),
        activation_target_positions=activation_target_positions,
        downstream_is_identity=consumer.cod[0] in flat.model_outputs)


def operations_reaching(
        operations: Sequence[hg.HypergraphRoot],
        outputs: Sequence[hg.HypergraphObject]) -> fd.Prod[hg.HypergraphRoot]:
    needed = set(outputs)
    kept: list[hg.HypergraphRoot] = []
    for operation in reversed(operations):
        if any(wire in needed for wire in operation.cod):
            kept.append(operation)
            needed.update(operation.dom)
    return tuple(reversed(kept))


def substitute_size_symbols[T: nm.Numeric | fd.Prod[nm.Numeric]](
        formula: T, sizes: dict[str, int]) -> T:
    '''The formula with each size symbol named in `sizes` replaced by its integer,
    which `torch_compile` can evaluate.'''
    match formula:
        case nm.FreeNumeric(uid=uid) if uid._name.to_bodies() in sizes:
            return nm.Integer(sizes[uid._name.to_bodies()])
        case nm.Numeric() | tuple():
            return fd.deep_reconstruct(
                formula, lambda part: substitute_size_symbols(part, sizes))
    return formula


def with_numeric_sizes(operation: hg.HypergraphRoot, sizes: dict[str, int]) -> hg.HypergraphRoot:
    match operation.wraps:
        case cat.Broadcasted(operator=ops.Arithmetic() as arithmetic) as broadcasted:
            numeric_arithmetic = arithmetic.reconstruct(
                formula=substitute_size_symbols(arithmetic.formula, sizes))
            return operation.reconstruct(
                wraps=broadcasted.reconstruct(operator=numeric_arithmetic))
    return operation


def compile_subgraph(
        operations: Sequence[hg.HypergraphRoot],
        inputs: Sequence[hg.HypergraphObject],
        outputs: Sequence[hg.HypergraphObject],
        sizes: dict[str, int]) -> Callable[..., torch.Tensor]:
    kept = tuple(with_numeric_sizes(operation, sizes)
                 for operation in operations_reaching(operations, outputs))
    morphism = h2m.hypergraph_to_morphism(
        hg.Multigraph.template(tuple(inputs), tuple(outputs), kept))
    module = tc.ConstructedModule.construct(morphism)

    def first_output(*tensors: torch.Tensor) -> torch.Tensor:
        result = module(*tensors)
        return result[0] if isinstance(result, tuple) else result
    return first_output


def compile_slot_factors(
        flat: FlatParametrisedModel, slot_name: str,
        sizes: dict[str, int]) -> CompiledSlotFactors:
    site = find_slot_site(flat, slot_name)
    weights = tuple(wire for _, wire in flat.slot_wires)
    model_and_weights = (*flat.model_inputs, *weights)
    downstream_of = None
    if not site.downstream_is_identity:
        remaining = tuple(operation for operation in flat.operations
                          if operation != site.consumer)
        downstream_of = compile_subgraph(
            remaining, (*flat.model_inputs, site.slot_output, *weights),
            flat.model_outputs, sizes)
    return CompiledSlotFactors(
        site=site,
        model_of=compile_subgraph(
            flat.operations, model_and_weights, flat.model_outputs, sizes),
        activation_of=compile_subgraph(
            flat.operations, model_and_weights, (site.activation,), sizes),
        consumer_of=compile_subgraph(
            (site.consumer,), (site.weight, site.activation), (site.slot_output,), sizes),
        downstream_of=downstream_of)


def activation_rows(activation: torch.Tensor, site: SlotSite) -> torch.Tensor:
    broadcast_positions = tuple(i for i in range(activation.dim())
                                if i not in site.activation_target_positions)
    arranged = activation.permute(*broadcast_positions, *site.activation_target_positions)
    input_size = int(torch.tensor(
        [activation.shape[i] for i in site.activation_target_positions]).prod())
    return arranged.reshape(-1, input_size)


def orthonormal_row_space(matrix: torch.Tensor) -> torch.Tensor:
    _, singular_values, right = torch.linalg.svd(matrix, full_matrices=False)
    rank = int((singular_values > RELATIVE_RANK_TOLERANCE * singular_values.max()).sum())
    return right[:rank].T


def orthonormal_null_space(matrix: torch.Tensor) -> torch.Tensor:
    _, singular_values, right = torch.linalg.svd(matrix, full_matrices=True)
    largest = singular_values.max() if singular_values.numel() else torch.tensor(0.0)
    rank = int((singular_values > RELATIVE_RANK_TOLERANCE * largest).sum())
    return right[rank:].T


def downstream_on_row_space(
        factors: CompiledSlotFactors,
        protected_inputs: Sequence[tuple[torch.Tensor, ...]],
        weights: dict[str, torch.Tensor],
        row_space: torch.Tensor) -> torch.Tensor:
    weight = weights[factors.site.slot_name]
    input_size = row_space.shape[0]
    output_size = weight.numel() // input_size
    basis_edits = [
        (row_space[:, rank_index:rank_index + 1]
         * torch.eye(output_size, dtype=weight.dtype)[output_index]).reshape(weight.shape)
        for rank_index in range(row_space.shape[1]) for output_index in range(output_size)]
    ordered_weights = tuple(weights.values())
    blocks = []
    for model_inputs in protected_inputs:
        activation = factors.activation_of(*model_inputs, *ordered_weights)
        slot_output = factors.consumer_of(weight, activation)
        columns = []
        for edit in basis_edits:
            slot_output_change = factors.consumer_of(edit, activation)
            _, output_change = torch.func.jvp(
                lambda changed: factors.downstream_of(
                    *model_inputs, changed, *ordered_weights),
                (slot_output,), (slot_output_change,))
            columns.append(output_change.reshape(-1))
        blocks.append(torch.stack(columns, dim=1))
    return torch.cat(blocks, dim=0)


def factored_jacobian(
        factors: CompiledSlotFactors,
        protected_inputs: Sequence[tuple[torch.Tensor, ...]],
        weights: dict[str, torch.Tensor]) -> FactoredJacobian:
    '''`weights` is keyed by slot name in slot order.'''
    site = factors.site
    ordered_weights = tuple(weights.values())
    stacked_activation = torch.cat([
        activation_rows(factors.activation_of(*model_inputs, *ordered_weights), site)
        for model_inputs in protected_inputs], dim=0)
    row_space = orthonormal_row_space(stacked_activation)
    weight_axes = tuple(axis.uid._name.to_bodies() for axis in site.weight.obj.shape())
    return FactoredJacobian(
        slot_name=site.slot_name,
        weight_input_axes=weight_axes[:site.input_rank],
        weight_output_axes=weight_axes[site.input_rank:],
        weight_shape=tuple(weights[site.slot_name].shape),
        stacked_activation=stacked_activation,
        activation_row_space=row_space,
        downstream_on_row_space=None if site.downstream_is_identity
        else downstream_on_row_space(factors, protected_inputs, weights, row_space))


def protected_null_space(jacobian: FactoredJacobian) -> ProtectedNullSpace:
    row_space = jacobian.activation_row_space
    free_input_directions = orthonormal_null_space(row_space.T)
    coefficient_count = row_space.shape[1] * jacobian.output_size()
    if jacobian.downstream_on_row_space is None:
        null_coefficients = torch.zeros(coefficient_count, 0, dtype=row_space.dtype)
    else:
        null_coefficients = orthonormal_null_space(jacobian.downstream_on_row_space)
    return ProtectedNullSpace(
        weight_shape=jacobian.weight_shape,
        free_input_directions=free_input_directions,
        row_space=row_space,
        row_space_null_coefficients=null_coefficients)


def explicit_jacobian(
        factors: CompiledSlotFactors,
        protected_inputs: Sequence[tuple[torch.Tensor, ...]],
        weights: dict[str, torch.Tensor]) -> torch.Tensor:
    '''The Jacobian of the stacked protected outputs with respect to the slot's
    weight, from `torch.autograd.functional.jacobian`, one row per output entry.'''
    slot_name = factors.site.slot_name

    def protected_outputs(weight: torch.Tensor) -> torch.Tensor:
        replaced = tuple(weight if name == slot_name else value
                         for name, value in weights.items())
        return torch.cat([factors.model_of(*model_inputs, *replaced).reshape(-1)
                          for model_inputs in protected_inputs])
    jacobian = torch.autograd.functional.jacobian(protected_outputs, weights[slot_name])
    return jacobian.reshape(jacobian.shape[0], -1)


def project_onto_explicit_null_space(
        jacobian: torch.Tensor, edit: torch.Tensor) -> torch.Tensor:
    row_space = orthonormal_row_space(jacobian)
    flat_edit = edit.reshape(-1)
    return (flat_edit - row_space @ (row_space.T @ flat_edit)).reshape(edit.shape)


def explicit_null_projector(jacobian: torch.Tensor) -> torch.Tensor:
    row_space = orthonormal_row_space(jacobian)
    return torch.eye(jacobian.shape[1], dtype=jacobian.dtype) - row_space @ row_space.T
