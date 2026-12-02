# Claude Opus 5.5, effort 10.
'''Checking the factored two-slot edit of `weight_space.algebra.factored_upstream_edit` on a small random GPT-2.

    python weight_space/validate_two_layer_edit.py

The model is a `transformers.GPT2LMHeadModel` in float64 with two layers, two
heads, a width of 32, a feed-forward width of 128 and a vocabulary of 100, with
every parameter drawn at random and `lm_head` untied from the token embedding.
The target logits of an edit prompt are those of the model with a random change
added to the `c_proj` output of the first block at every position of the prompt,
so that a change of either `c_proj` can reach them. A second set of targets
raises one logit 2 above the largest, as the GPT-2 experiment does. In this small
model the final layer normalisation bounds the logits so that no residual stream
reaches those targets, and the validator checks that the upstream step then keeps
every protected logit and reports the residual it leaves. The validator checks that the planner keeps the closed form at `lm_head` alone
when it is feasible and well conditioned, and plans an upstream Gauss–Newton step
and a correction when the closed form is infeasible or poorly conditioned. It
checks that the upstream step at either `c_proj`, including the one in the first
block whose change passes through the attention of the second, reaches the
watched logits while every protected logit stays the same to 1e-10. It checks
that the weight change written into the model reproduces the change of the
`c_proj` output added at the edit positions, that the correction reaches the
whole target logits, and that the planner falls back to the closed form alone or
raises `solver_plan.NoUpstreamSlot` when every upstream edit key lies in the
protected span. `weight_space/experiment_gpt2_two_layer_edit.py` runs the same
steps on the released GPT-2 small. A correction fitting only the watched logits
after a converged upstream step is checked to be zero.

The folder of this file is taken off the import path, because its `algebra`
folder would otherwise hide the package's top-level `algebra`.
'''
import pathlib
import sys
from dataclasses import dataclass

FEATURE_FOLDER = pathlib.Path(__file__).resolve().parent
sys.path = [str(FEATURE_FOLDER.parent),
            *(entry for entry in sys.path
              if pathlib.Path(entry or '.').resolve() != FEATURE_FOLDER)]

import torch  # noqa: E402
import transformers  # noqa: E402

import weight_space.algebra.factored_upstream_edit as factored_upstream_edit  # noqa: E402
import weight_space.algebra.pretrained_edits as pretrained_edits  # noqa: E402
import weight_space.algebra.solver_plan as solver_plan  # noqa: E402

SEQUENCE_LENGTH = 6
VOCABULARY = 100
PARAMETER_SCALE = 0.3
LOGIT_MARGIN = 2.0
COMPETITOR_COUNT = 5
EDIT_COUNT = 2
EDIT_TARGET_TOKENS = (7, 11)
REACHABLE_CHANGE_SCALE = 0.5
UNREACHED_RESIDUAL = 0.1
WELL_CONDITIONED_PROTECTED_SEQUENCES = 2
INFEASIBLE_PROTECTED_SEQUENCES = 12
EVERY_KEY_PROTECTED_SEQUENCES = 30
WATCHED_RESIDUAL_TOLERANCE = 1e-9
PROTECTED_DRIFT_TOLERANCE = 1e-10
TARGET_TOLERANCE = 1e-8
GAUSS_NEWTON = factored_upstream_edit.GaussNewtonSettings(
    iteration_limit=30, residual_tolerance=1e-11)
CLOSED_FORM = solver_plan.EditSolver.CLOSED_FORM_NULL_SPACE
PROJECTED_GAUSS_NEWTON = solver_plan.EditSolver.PROJECTED_GAUSS_NEWTON


@dataclass(frozen=True)
class EditSetting:
    model: transformers.GPT2LMHeadModel
    edit_prompts: tuple[torch.Tensor, ...]
    edit_targets: tuple[torch.Tensor, ...]
    edits: tuple[factored_upstream_edit.WatchedEdit, ...]
    unembedding_model: solver_plan.ParametrisedModel
    unembedding: solver_plan.SlotWeights


def report(label: str, holds: bool, detail: str) -> dict[str, bool]:
    print(f'  {label:62} {"ok" if holds else "FAIL"}  {detail}')
    return {label: holds}


def random_untied_gpt2() -> transformers.GPT2LMHeadModel:
    config = transformers.GPT2Config(
        n_layer=2, n_head=2, n_embd=32, vocab_size=VOCABULARY, n_positions=64,
        activation_function='gelu_new', bos_token_id=0, eos_token_id=0)
    model = transformers.GPT2LMHeadModel(config).eval().double()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(torch.randn_like(parameter) * PARAMETER_SCALE)
    pretrained_edits.untie_in_place(model)
    return model.double()


def random_sequences(count: int) -> tuple[torch.Tensor, ...]:
    return tuple(torch.randint(0, VOCABULARY, (SEQUENCE_LENGTH,)) for _ in range(count))


def reachable_targets(model: transformers.GPT2LMHeadModel,
                      prompts: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
    def changed_logits(prompt: torch.Tensor) -> torch.Tensor:
        change = REACHABLE_CHANGE_SCALE * torch.randn(len(prompt), model.config.n_embd,
                                                      dtype=torch.float64)
        with factored_upstream_edit.contraction_output_changed(model, 0, change):
            return pretrained_edits.logits_of(model, prompt)[-1:]
    return tuple(changed_logits(prompt) for prompt in prompts)


def raised_targets(model: transformers.GPT2LMHeadModel,
                   prompts: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
    return tuple(pretrained_edits.raised_target_logits(
        pretrained_edits.logits_of(model, prompt)[-1], token, LOGIT_MARGIN).unsqueeze(0)
        for prompt, token in zip(prompts, EDIT_TARGET_TOKENS))


def edit_setting(model: transformers.GPT2LMHeadModel, prompts: tuple[torch.Tensor, ...],
                 targets: tuple[torch.Tensor, ...]) -> EditSetting:
    unembedding_model = pretrained_edits.single_linear_model(
        model.config.n_embd, VOCABULARY, factored_upstream_edit.OUTPUT_SLOT_NAME)
    return EditSetting(
        model=model, edit_prompts=prompts, edit_targets=targets,
        edits=tuple(factored_upstream_edit.watched_edit(model, prompt, target[0],
                                                        COMPETITOR_COUNT)
                    for prompt, target in zip(prompts, targets)),
        unembedding_model=unembedding_model,
        unembedding={unembedding_model.slot_names()[0]:
                     model.lm_head.weight.detach().T.clone()})


def unembedding_keys(model: transformers.GPT2LMHeadModel,
                     sequences: tuple[torch.Tensor, ...]) -> torch.Tensor:
    return torch.cat([pretrained_edits.unembedding_keys(model, sequence)
                      for sequence in sequences])


def contraction_keys(model: transformers.GPT2LMHeadModel, layer: int,
                     sequences: tuple[torch.Tensor, ...]) -> torch.Tensor:
    return torch.cat([pretrained_edits.contraction_keys(model, layer, sequence)
                      for sequence in sequences])


def output_feasibility(setting: EditSetting, protected: tuple[torch.Tensor, ...]
                       ) -> solver_plan.FeasibilityReport:
    return solver_plan.affine_feasibility(
        setting.unembedding_model, setting.unembedding_model.slot_names()[0],
        solver_plan.EditRequest(
            edit_inputs=tuple((pretrained_edits.unembedding_keys(setting.model, prompt)[-1:],)
                              for prompt in setting.edit_prompts),
            edit_targets=setting.edit_targets,
            protected_inputs=((unembedding_keys(setting.model, protected),),)),
        setting.unembedding)


def problems_of(setting: EditSetting, protected: tuple[torch.Tensor, ...]
                ) -> dict[str, factored_upstream_edit.UpstreamProblem]:
    problems = (factored_upstream_edit.upstream_problem(
        setting.model, layer, setting.edits,
        contraction_keys(setting.model, layer, protected))
        for layer in range(setting.model.config.n_layer))
    return {problem.slot_name(): problem for problem in problems}


def candidates_of(setting: EditSetting,
                  problems: dict[str, factored_upstream_edit.UpstreamProblem]
                  ) -> tuple[factored_upstream_edit.FactoredUpstreamCandidate, ...]:
    return tuple(factored_upstream_edit.linearised_candidate(setting.model, problem)
                 for problem in problems.values())


def solvers_of(plan: solver_plan.EditPlan) -> tuple[solver_plan.EditSolver, ...]:
    return tuple(step.solver for step in plan.steps)


def check_well_conditioned_plan(setting: EditSetting) -> dict[str, bool]:
    protected = random_sequences(WELL_CONDITIONED_PROTECTED_SEQUENCES)
    feasibility = output_feasibility(setting, protected)
    plan = factored_upstream_edit.plan_two_slot_edit(
        feasibility, candidates_of(setting, problems_of(setting, protected)),
        well_conditioned_value=0.0)
    return report('feasible lm_head: the plan is the closed form alone',
                  solvers_of(plan) == (CLOSED_FORM,), plan.describe())


def check_upstream_edit(setting: EditSetting, problem: factored_upstream_edit.UpstreamProblem,
                        protected: tuple[torch.Tensor, ...],
                        protected_keys: torch.Tensor) -> dict[str, bool]:
    outcome = factored_upstream_edit.gauss_newton_upstream_edit(setting.model, problem,
                                                                GAUSS_NEWTON)
    parameter_of = factored_upstream_edit.contraction_parameter_of(problem.layer)
    changes = ((parameter_of, outcome.weight_change),)
    with factored_upstream_edit.holding_changes(setting.model, changes):
        written_residual = max(float((edit.watched_targets - pretrained_edits.logits_of(
            setting.model, edit.prompt)[-1, edit.watched_tokens]).abs().max())
            for edit in setting.edits)
    drift = factored_upstream_edit.float64_protected_logit_drift(setting.model, changes,
                                                                 protected)
    slot_drift = float((protected_keys @ outcome.weight_change).abs().max())
    return report(
        f'upstream step at {problem.slot_name()} reaches the watched logits and protects',
        written_residual < WATCHED_RESIDUAL_TOLERANCE
        and drift < PROTECTED_DRIFT_TOLERANCE and slot_drift < PROTECTED_DRIFT_TOLERANCE,
        f'{outcome.iterations} iterations, watched residual of the written weight '
        f'{written_residual:.1e}, protected logit drift {drift:.1e}, slot drift '
        f'{slot_drift:.1e}')


def check_infeasible_plan(setting: EditSetting) -> dict[str, bool]:
    protected = random_sequences(INFEASIBLE_PROTECTED_SEQUENCES)
    feasibility = output_feasibility(setting, protected)
    problems = problems_of(setting, protected)
    plan = factored_upstream_edit.plan_two_slot_edit(
        feasibility, candidates_of(setting, problems))
    results = report('infeasible lm_head: the plan is Gauss-Newton then the closed form',
                     feasibility.feasibility is solver_plan.Feasibility.INFEASIBLE
                     and solvers_of(plan) == (PROJECTED_GAUSS_NEWTON, CLOSED_FORM),
                     f'{plan.describe()}; {feasibility.reason()}')
    for layer, problem in enumerate(problems.values()):
        results |= check_upstream_edit(
            setting, problem, protected,
            contraction_keys(setting.model, layer, protected))
    return results


def check_poorly_conditioned_plan(setting: EditSetting) -> dict[str, bool]:
    protected = random_sequences(WELL_CONDITIONED_PROTECTED_SEQUENCES)
    feasibility = output_feasibility(setting, protected)
    problems = problems_of(setting, protected)
    plan = factored_upstream_edit.plan_two_slot_edit(
        feasibility, candidates_of(setting, problems), well_conditioned_value=1.0)
    results = report('feasible lm_head below the condition threshold: two steps',
                     solvers_of(plan) == (PROJECTED_GAUSS_NEWTON, CLOSED_FORM),
                     plan.describe())
    chosen = problems[plan.steps[0].slot_names[0]]
    upstream = factored_upstream_edit.gauss_newton_upstream_edit(setting.model, chosen,
                                                                 GAUSS_NEWTON)
    upstream_change = ((factored_upstream_edit.contraction_parameter_of(chosen.layer),
                        upstream.weight_change),)
    with factored_upstream_edit.holding_changes(setting.model, upstream_change):
        unembedding_change = factored_upstream_edit.unembedding_correction(
            setting.model, setting.unembedding_model, setting.unembedding,
            setting.edit_prompts, setting.edit_targets,
            unembedding_keys(setting.model, protected))
    changes = (*upstream_change,
               (factored_upstream_edit.unembedding_parameter_of, unembedding_change.T))
    with factored_upstream_edit.holding_changes(setting.model, changes):
        miss = max(float((pretrained_edits.logits_of(setting.model, prompt)[-1]
                          - target[0]).abs().max())
                   for prompt, target in zip(setting.edit_prompts, setting.edit_targets))
    drift = factored_upstream_edit.float64_protected_logit_drift(setting.model, changes,
                                                                 protected)
    with factored_upstream_edit.holding_changes(setting.model, upstream_change):
        watched_change = factored_upstream_edit.unembedding_correction(
            setting.model, setting.unembedding_model, setting.unembedding,
            setting.edit_prompts,
            factored_upstream_edit.watched_correction_targets(setting.model, setting.edits),
            unembedding_keys(setting.model, protected))
    results |= report('upstream step and correction reach the whole target',
                      miss < TARGET_TOLERANCE and drift < PROTECTED_DRIFT_TOLERANCE,
                      f'target miss {miss:.1e}, protected logit drift {drift:.1e}')
    watched_norm = float(watched_change.norm())
    return results | report('correction fitting the watched logits after them is zero',
                            watched_norm < TARGET_TOLERANCE,
                            f'‖ΔW‖ {watched_norm:.1e}, against '
                            f'{float(unembedding_change.norm()):.2f} for the whole target')


def check_unreachable_targets(setting: EditSetting) -> dict[str, bool]:
    protected = random_sequences(INFEASIBLE_PROTECTED_SEQUENCES)
    problem = problems_of(setting, protected)[
        factored_upstream_edit.contraction_slot_name(1)]
    outcome = factored_upstream_edit.gauss_newton_upstream_edit(setting.model, problem,
                                                                GAUSS_NEWTON)
    changes = ((factored_upstream_edit.contraction_parameter_of(1), outcome.weight_change),)
    drift = factored_upstream_edit.float64_protected_logit_drift(setting.model, changes,
                                                                 protected)
    return report('raised targets past the layer norm bound: missed, protected',
                  outcome.residual_norms[-1] > UNREACHED_RESIDUAL
                  and outcome.residual_norms[-1] < outcome.residual_norms[0]
                  and drift < PROTECTED_DRIFT_TOLERANCE,
                  f'watched residual {outcome.residual_norms[0]:.2f} -> '
                  f'{outcome.residual_norms[-1]:.2f} in {outcome.iterations} iterations, '
                  f'protected logit drift {drift:.1e}')


def check_every_key_protected(setting: EditSetting) -> dict[str, bool]:
    protected = random_sequences(EVERY_KEY_PROTECTED_SEQUENCES)
    candidates = candidates_of(setting, problems_of(setting, protected))
    infeasible = output_feasibility(setting, protected)
    try:
        factored_upstream_edit.plan_two_slot_edit(infeasible, candidates)
        results = report('no usable upstream slot and infeasible lm_head: refused', False,
                         'a plan was returned')
    except solver_plan.NoUpstreamSlot as refusal:
        results = report('no usable upstream slot and infeasible lm_head: refused', True,
                         str(refusal)[:70])
    feasible = output_feasibility(setting,
                                  random_sequences(WELL_CONDITIONED_PROTECTED_SEQUENCES))
    plan = factored_upstream_edit.plan_two_slot_edit(feasible, candidates,
                                                     well_conditioned_value=1.0)
    return results | report('no usable upstream slot and feasible lm_head: closed form',
                            solvers_of(plan) == (CLOSED_FORM,),
                            ', '.join(f'{candidate.slot_name} null dimension '
                                      f'{candidate.null_dimension}'
                                      for candidate in candidates))


def cases() -> dict[str, bool]:
    torch.manual_seed(0)
    model = random_untied_gpt2()
    prompts = random_sequences(EDIT_COUNT)
    setting = edit_setting(model, prompts, reachable_targets(model, prompts))
    raised = edit_setting(model, prompts, raised_targets(model, prompts))
    return (check_well_conditioned_plan(setting) | check_infeasible_plan(setting)
            | check_poorly_conditioned_plan(setting) | check_unreachable_targets(raised)
            | check_every_key_protected(setting))


if __name__ == '__main__':
    results = cases()
    failed = [label for label, holds in results.items() if not holds]
    print('all ok' if not failed else f'FAILED: {failed}')
    sys.exit(1 if failed else 0)
