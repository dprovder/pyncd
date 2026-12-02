# Claude Opus 5.5, effort 10.
'''Penalised fine-tuning of every slot, the baseline for `solver_plan`.

The loss is the mean squared edit residual plus `penalty` times the mean squared
change of the protected outputs, minimised with Adam for a fixed number of steps.
Every step passes each example forward once and backward once.
'''
import time
from dataclasses import dataclass

import torch

import weight_space.algebra.solver_execution as solver_execution
import weight_space.algebra.solver_plan as solver_plan


@dataclass(frozen=True)
class FineTuningSettings:
    penalty: float
    steps: int
    learning_rate: float


def penalised_finetuning(model: solver_plan.ParametrisedModel,
                         request: solver_plan.EditRequest,
                         weights: solver_plan.SlotWeights,
                         settings: FineTuningSettings) -> solver_execution.EditOutcome:
    start_passes = model.counter.example_passes
    start = time.perf_counter()
    reference_protected_outputs = model.outputs_at(request.protected_inputs, weights)
    targets = torch.cat([target.reshape(-1) for target in request.edit_targets])
    trained = {name: value.clone().requires_grad_(True) for name, value in weights.items()}
    optimiser = torch.optim.Adam(trained.values(), lr=settings.learning_rate)
    for _ in range(settings.steps):
        optimiser.zero_grad()
        edit_loss = (model.outputs_at(request.edit_inputs, trained) - targets).pow(2).mean()
        protect_loss = (model.outputs_at(request.protected_inputs, trained)
                        - reference_protected_outputs).pow(2).mean()
        (edit_loss + settings.penalty * protect_loss).backward()
        optimiser.step()
    forward_passes = model.counter.example_passes - start_passes
    final = {name: value.detach() for name, value in trained.items()}
    return solver_execution.EditOutcome(
        weights=final, records=(),
        example_passes=2 * forward_passes,
        seconds=time.perf_counter() - start)
