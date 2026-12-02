# Claude Opus 5.5, effort 10.
'''A grabbed expression evaluated on numbers, differentiable in its slots, with the
operands of chosen operations recorded and their results offset.

`structured_jacobian.compile_slot_factors` compiles a model through `torch_compile`,
which maps every `View` to a broadcastable view, so it cannot read a convolution
window, and which never binds the counter of a loop. The evaluation of
`notebooks/caching/mamba/evaluate_numerically.py` reads every operand through its
reindexing as one `StrideMorphism`, binds loop counters and carries loop variables,
and reads a `Grab` from its tape. `GrabbedEvaluation` extends it with the grabbed
`Linear`, which reads its weight and bias as operands, and hands every other operator
to the module `torch_compile` builds for it.

An operation can be watched. The evaluation then records the operands it read, after
their reindexings, at every occurrence, and adds an offset to its result at every
occurrence. The derivative of the model output in the offset is the derivative in the
result of that operation, so the rest of the model need not be cut out of the graph.
An operation inside a loop occurs once per iteration, and a slot read by two
operations has two watched operations.

The note is `obsidian/06-practice/research/Compositional Inverse Compiler.md`.
'''
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

import torch

import advanced_axis_dynamics.data_structure.Operators as aops
import caching.data_structure.Caching as Caching
import data_structure.Category as cat
import data_structure.Numeric as nm
import data_structure.Operators as ops
import graphs.data_structure.Hypergraph as hg
import graphs.processing.leaf_splicing as leaf_splicing
import notebooks.caching.mamba.evaluate_numerically as evaluate_numerically
import para.data_structure.Para as para
import para.processing.show_grabbed_parameters as show_grabbed_parameters
import torch_compile.torch_compile as torch_compile
import weight_space.algebra.affine_slots as affine_slots
import weight_space.algebra.structured_jacobian as structured_jacobian

type Tensors = tuple[torch.Tensor, ...]
type SlotWeights = dict[str, torch.Tensor]

READ_THROUGH_OPERATORS = (ops.View, ops.Einops, ops.AdditionOp, ops.Arithmetic,
                          aops.CovariantView, ops.ConstantOp, Caching.Caching, ops.Linear)


class IndexedLinear(NotImplementedError):
    '''A grabbed `Linear` with an index operand, which selects a slab of its weight.'''


@dataclass
class OperationWatch:
    '''The operands read at each occurrence of a watched operation, after their
    reindexings, with the degree first and the target after it, and the offset to
    add to its result at each occurrence. An occurrence with no offset given adds
    nothing.'''
    reads: list[Tensors] = field(default_factory=list)
    results: list[torch.Tensor] = field(default_factory=list)
    offsets: Sequence[torch.Tensor] = ()


def grabbed_linear(target: cat.Broadcasted, raw: Tensors, read: Tensors) -> torch.Tensor:
    parameter_count = 2 if target.operator.bias else 1
    data_weaves = target.input_weaves[parameter_count:]
    if any(isinstance(weave.target().datatype, cat.Natural) for weave in data_weaves):
        raise IndexedLinear(f'the Linear {target.operator.name} reads an index operand')
    weight_is_whole = not any(isinstance(entry, cat.WeaveMode)
                              for entry in target.input_weaves[0]._shape)
    weight = raw[0] if weight_is_whole else read[0]
    bias = None if parameter_count == 1 else read[1]
    keys = read[parameter_count:]
    if not keys:
        result = read[0]
    else:
        contracted = sum(len(weave.target().shape()) for weave in data_weaves)
        key = keys[0]
        if weight_is_whole:
            result = torch.tensordot(key, weight, dims=contracted)
        else:
            degree_rank = key.dim() - contracted
            flat_key = key.reshape(*key.shape[:degree_rank], -1)
            flat_weight = weight.reshape(*key.shape[:degree_rank], flat_key.shape[-1], -1)
            result = torch.einsum('...i,...io->...o', flat_key, flat_weight).reshape(
                *key.shape[:degree_rank], *weight.shape[key.dim():])
    return result if bias is None else result + bias


@dataclass
class GrabbedEvaluation(evaluate_numerically.Evaluation):
    '''One pass of a grabbed expression, with `watched` keyed by the operation.'''
    sizes: Mapping[str, int] = field(default_factory=dict)
    watched: dict[cat.Broadcasted, OperationWatch] = field(default_factory=dict)
    compiled_operations: dict[cat.Broadcasted, Callable[..., torch.Tensor]] = field(
        default_factory=dict)

    def broadcasted(self, target: cat.Broadcasted, inputs: Tensors) -> Tensors:
        result = self.unwatched_result(target, inputs)
        watch = self.watched.get(target)
        if watch is None:
            return (result,)
        occurrence = len(watch.results)
        watch.results.append(result)
        if occurrence < len(watch.offsets):
            result = result + watch.offsets[occurrence]
        return (result,)

    def unwatched_result(self, target: cat.Broadcasted, inputs: Tensors) -> torch.Tensor:
        if not isinstance(target.operator, READ_THROUGH_OPERATORS):
            return self.compiled(target)(*inputs)
        if isinstance(target.operator, ops.Arithmetic):
            target = target.reconstruct(operator=target.operator.reconstruct(
                formula=structured_jacobian.substitute_size_symbols(
                    target.operator.formula, dict(self.sizes))))
        degree_sizes = tuple(self.size(axis) for axis in target.degree())
        grids = (tuple(torch.meshgrid(*(torch.arange(size) for size in degree_sizes),
                                      indexing='ij')) if degree_sizes else ())
        read = tuple(self.read_through(operand, weave, reindexing, grids, degree_sizes)
                     for operand, weave, reindexing
                     in zip(inputs, target.input_weaves, target.reindexings))
        watch = self.watched.get(target)
        if watch is not None:
            watch.reads.append(read)
        if isinstance(target.operator, ops.Linear):
            result = grabbed_linear(target, inputs, read)
        else:
            result = self.operator(target, read, degree_sizes)
        return self.placed(result, target.output_weaves[0])

    def compiled(self, target: cat.Broadcasted) -> Callable[..., torch.Tensor]:
        if target not in self.compiled_operations:
            module = torch_compile.ConstructedModule.construct(target)

            def first(*tensors: torch.Tensor) -> torch.Tensor:
                result = module(*tensors)
                return result[0] if isinstance(result, tuple) else result
            self.compiled_operations[target] = first
        return self.compiled_operations[target]


@dataclass(frozen=True, eq=False)
class EvaluatedModel:
    '''A grabbed model ready to evaluate. `slot_uids` pairs each slot name with a
    uid its `Grab`s read, in slot-name order. Two operations of one name are grabbed
    under two uids of one name, which are one slot. `sizes` binds every named size.'''
    grabbed: cat.Morphism
    graph: hg.Hypergraph
    slot_uids: tuple[tuple[str, object], ...]
    sizes: dict[str, int]
    compiled_operations: dict[cat.Broadcasted, Callable[..., torch.Tensor]] = field(
        default_factory=dict)

    def slot_names(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(name for name, _ in self.slot_uids))

    def run(self, model_inputs: Tensors, weights: Mapping[str, torch.Tensor],
            watched: dict[cat.Broadcasted, OperationWatch] | None = None) -> torch.Tensor:
        evaluation = GrabbedEvaluation(
            weights={},
            bindings=self.bindings_for(model_inputs),
            caches=evaluate_numerically.CachesBetweenPasses(),
            tape={uid: weights[name] for name, uid in self.slot_uids},
            sizes=self.sizes, watched=watched if watched is not None else {},
            compiled_operations=self.compiled_operations)
        results = evaluation.morphism(self.grabbed, model_inputs)
        if len(results) != 1:
            raise ValueError(f'the model returns {len(results)} outputs')
        return results[0]

    def bindings_for(self, model_inputs: Tensors) -> dict[nm.Numeric, int]:
        '''Every named size, with the size of each axis of a model input read from
        the tensor given for it, so one model takes inputs of any number of rows.'''
        bindings = evaluate_numerically.sizes_by_symbol(self.grabbed, self.sizes)
        for wire, tensor in zip(self.graph.dom, model_inputs):
            for axis, size in zip(wire.obj.shape(), tensor.shape):
                if isinstance(axis.local_size(), nm.FreeNumeric):
                    bindings[axis.local_size()] = size
        return bindings

    def outputs_at(self, inputs: Sequence[Tensors],
                   weights: Mapping[str, torch.Tensor]) -> torch.Tensor:
        return torch.cat([self.run(model_inputs, weights).reshape(-1)
                          for model_inputs in inputs])


def evaluated_model(model: cat.Morphism, sizes: dict[str, int]) -> EvaluatedModel:
    grabbed = show_grabbed_parameters.grab_parameters(model)
    graph = hg.Multigraph.from_morphism(grabbed)
    uids = {(affine_slots.slot_name(leaf.wraps.tape), leaf.wraps.tape.uid)
            for leaf in leaf_splicing.all_leaves(graph)
            if isinstance(leaf.wraps, para.Grab)
            and isinstance(leaf.wraps.tape, para.OuterTapeSlot)}
    return EvaluatedModel(grabbed=grabbed, graph=graph,
                          slot_uids=tuple(sorted(uids, key=lambda entry: (entry[0], entry[1]._id))),
                          sizes=sizes)
