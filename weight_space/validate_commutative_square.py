'''Grading the derived completions of commutative square tasks.

Written by Claude Opus 5.5, effort 10.

    python weight_space/validate_commutative_square.py

A task labelled derived passes when `f_θ'` and `ψ ∘ f_θ ∘ φ` agree to 1e-5 on random
inputs. The feed-forward network and the pointwise policy run compiled by
`torch_compile`. The windowed policy runs in torch directly, because `torch_compile`
compiles no `View` whose reindexing has a stride other than one. A task labelled
impossible passes when the least-squares fit of the last weight alone, with the
earlier weights held at `θ`, leaves a relative error above 1e-3. Each task is also
written as a JSON record into a temporary directory.
'''
import json
import pathlib
import sys
import tempfile
from collections.abc import Callable, Mapping

import torch

sys.path[0] = str(pathlib.Path(__file__).resolve().parents[1])

import construction_helpers as ch  # noqa: F401, E402
import algebra.reindexing_absorption as reindexing_absorption  # noqa: E402
import data_structure.Category as cat  # noqa: E402
import data_structure.Numeric as nm  # noqa: E402
import data_structure.Operators as ops  # noqa: E402
import para.algebra.detape as detape  # noqa: E402
import para.processing.show_grabbed_parameters as show_grabbed_parameters  # noqa: E402
import torch_compile.torch_compile as torch_compile  # noqa: E402
import weight_space.algebra.commutative_square as commutative_square  # noqa: E402
import weight_space.algebra.square_tasks as square_tasks  # noqa: E402

TOLERANCE = 1e-5
IMPOSSIBLE_RESIDUAL = 1e-3
Feasibility = commutative_square.Feasibility
ArchitectureKind = square_tasks.ArchitectureKind


def compiled_forward(
    square_model: square_tasks.SquareModel,
) -> Callable[[torch.Tensor, Mapping[str, torch.Tensor]], torch.Tensor]:
    pure, tape = detape.detape(square_model.grabbed)
    module = torch_compile.ConstructedModule.construct(pure)
    slot_names = [name for name, is_grab in tape if is_grab]

    def forward(inputs: torch.Tensor, weights: Mapping[str, torch.Tensor]) -> torch.Tensor:
        result = module(inputs, *(weights[name] for name in slot_names))
        return result[0] if isinstance(result, tuple) else result
    return forward


def windowed_inputs(square_model: square_tasks.SquareModel,
                    inputs: torch.Tensor) -> torch.Tensor:
    window = square_model.window.row
    positions, offsets = window._dom
    _, _, shift = window._cod_stride_shift[0]
    position_count = square_model.sizes[positions.local_size()]
    offset_count = square_model.sizes[offsets.local_size()]
    window_shift = nm.evaluate_integer(shift, square_model.sizes)
    return torch.stack([
        commutative_square.gather_along_dim(
            inputs, 1, commutative_square.ConcreteAffineMap(
                stride=1, shift=offset + window_shift, size=position_count
            ).index_map())
        for offset in range(offset_count)], dim=2)


def hidden_features(square_model: square_tasks.SquareModel, inputs: torch.Tensor,
                    first_weight: torch.Tensor) -> torch.Tensor:
    match square_model.architecture:
        case ArchitectureKind.FEED_FORWARD:
            return torch.relu(inputs @ first_weight)
        case ArchitectureKind.POINTWISE_POLICY:
            return torch.relu(torch.einsum('qpc,ch->qph', inputs, first_weight))
        case ArchitectureKind.WINDOWED_POLICY:
            return torch.relu(torch.einsum(
                'qpkc,kch->qph', windowed_inputs(square_model, inputs), first_weight))


def model_forward(
    square_model: square_tasks.SquareModel,
) -> Callable[[torch.Tensor, Mapping[str, torch.Tensor]], torch.Tensor]:
    if square_model.window is None:
        return compiled_forward(square_model)

    def forward(inputs: torch.Tensor, weights: Mapping[str, torch.Tensor]) -> torch.Tensor:
        hidden = hidden_features(square_model, inputs, weights['W1'])
        return torch.einsum('qph,pha->qa', hidden, weights['W2'])
    return forward


def random_inputs(square_model: square_tasks.SquareModel,
                  generator: torch.Generator) -> torch.Tensor:
    shape = tuple(square_model.sizes[axis.local_size()]
                  for axis in square_model.model.dom()[0].shape())
    return torch.randn(*shape, generator=generator, dtype=torch.float64)


def target_outputs(task: square_tasks.SquareTask, inputs: torch.Tensor) -> torch.Tensor:
    forward = model_forward(task.square_model)
    mapped_inputs = task.input_map.apply(inputs) if task.input_map else inputs
    outputs = forward(mapped_inputs, task.weights)
    return task.output_map.apply(outputs) if task.output_map else outputs


def last_weight_residual(task: square_tasks.SquareTask, inputs: torch.Tensor) -> float:
    first_weight = task.weights['W1']
    candidates = [first_weight]
    if task.square_model.window is not None:
        candidates.append(first_weight.flip(0))
    targets = target_outputs(task, inputs).flatten(1)
    residuals = []
    for candidate in candidates:
        features = hidden_features(task.square_model, inputs, candidate).flatten(1)
        solution = torch.linalg.lstsq(features, targets).solution
        residuals.append(float(torch.linalg.norm(features @ solution - targets)
                               / torch.linalg.norm(targets)))
    return min(residuals)


def grade_task(task: square_tasks.SquareTask,
               generator: torch.Generator) -> tuple[bool, str]:
    derivation = commutative_square.complete_square(
        task.square_model.grabbed, task.weights, task.input_map, task.output_map,
        task.square_model.sizes, task.square_model.window)
    if derivation.feasibility is not task.expected:
        return False, (f'derived {derivation.feasibility.value}, expected '
                       f'{task.expected.value}: {derivation.method}')
    inputs = random_inputs(task.square_model, generator)
    match derivation.feasibility:
        case Feasibility.DERIVED:
            completed = model_forward(task.square_model)(inputs, derivation.weights)
            error = float((completed - target_outputs(task, inputs)).abs().max())
            return error < TOLERANCE, f'max error {error:.1e} by {derivation.method}'
        case Feasibility.IMPOSSIBLE:
            residual = last_weight_residual(task, inputs)
            return residual > IMPOSSIBLE_RESIDUAL, (
                f'last-weight fit leaves relative error {residual:.3f}: '
                f'{derivation.method}')
        case Feasibility.UNDECIDED:
            return True, f'not graded: {derivation.method}'


def check_absorption_refuses_a_flip() -> tuple[bool, str]:
    square_model = square_tasks.pointwise_policy_model()
    model_input = square_model.model.dom()[0]
    batch, positions, channels = model_input.shape()
    mirror = ops.View.template(
        reindexing=(cat.ProdObject((batch,)).identity(),
                    commutative_square.flip_row(positions),
                    cat.ProdObject((channels,)).identity()),
        name='flip')
    grabbed = show_grabbed_parameters.grab_parameters(mirror @ square_model.model)
    node, first_linear = commutative_square.chain_operations(grabbed)[:2]
    absorbed = reindexing_absorption.absorb(node, first_linear, 1)
    return (reindexing_absorption.is_node(node) and absorbed is None,
            'absorb returns None for a mirror of the shared position axis')


def main() -> int:
    generator = torch.Generator().manual_seed(0)
    tasks = square_tasks.generate_square_tasks(generator)
    tasks = tuple(
        square_tasks.SquareTask(
            name=task.name, level=task.level, expected=task.expected,
            square_model=task.square_model,
            weights={name: weight.double() for name, weight in task.weights.items()},
            input_map=task.input_map, output_map=task.output_map)
        for task in tasks)
    results = {'absorption refuses a flip': check_absorption_refuses_a_flip()}
    for task in tasks:
        passed, detail = grade_task(task, generator)
        results[f'{task.level.value} {task.expected.value:10} {task.name}'] = (
            passed, detail)
    record_directory = pathlib.Path(tempfile.mkdtemp(prefix='commutative_square_'))
    for index, task in enumerate(tasks):
        (record_directory / f'task_{index:02d}.json').write_text(
            json.dumps(square_tasks.task_record(task), indent=2))
    results['records are JSON'] = (
        len(list(record_directory.glob('*.json'))) == len(tasks),
        f'{len(tasks)} records in {record_directory}')
    for name, (passed, detail) in results.items():
        print(f'{"ok  " if passed else "FAIL"} {name:58} {detail}')
    failed = [name for name, (passed, _) in results.items() if not passed]
    print('all ok' if not failed else f'FAILED: {failed}')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
