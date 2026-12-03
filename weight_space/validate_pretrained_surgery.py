# Claude Opus 5.5, effort 10.
'''Checking the GPT-2 expression, its derived symmetries and its closed-form edits on a small random GPT-2.

    python weight_space/validate_pretrained_surgery.py

The model is a `transformers.GPT2LMHeadModel` with two layers, two heads, a
width of 32 and a vocabulary of 100, with every parameter drawn at random so that
the biases and the gains of the layer normalisations are not zero and one. The
validator checks that the expression of
`weight_space.algebra.pretrained_gpt2_expression` reproduces every block and the
logits, that the slot classification and the derived symmetry group are the
expected ones, that a random element of every derived generator leaves the logits
unchanged, and that the closed-form null-space edit of `lm_head` and of the
feed-forward `c_proj` reaches its targets while the logits of the protected
sequences change by at most 1e-5. `weight_space/experiment_gpt2_surgery.py` runs
the same steps on the released GPT-2 small.

The folder of this file is taken off the import path, because its `algebra`
folder would otherwise hide the package's top-level `algebra`.
'''
import pathlib
import sys

FEATURE_FOLDER = pathlib.Path(__file__).resolve().parent
sys.path = [str(FEATURE_FOLDER.parent),
            *(entry for entry in sys.path
              if pathlib.Path(entry or '.').resolve() != FEATURE_FOLDER)]

import torch  # noqa: E402
import transformers  # noqa: E402

import para.processing.show_grabbed_parameters as show_grabbed_parameters  # noqa: E402
import weight_space.algebra.affine_slots as affine_slots  # noqa: E402
import weight_space.algebra.joint_slot_degree as joint_slot_degree  # noqa: E402
import weight_space.algebra.pretrained_edits as pretrained_edits  # noqa: E402
import weight_space.algebra.pretrained_gpt2_expression as pretrained_gpt2_expression  # noqa: E402
import weight_space.algebra.pretrained_gpt2_weights as pretrained_gpt2_weights  # noqa: E402
import weight_space.algebra.pretrained_symmetries as pretrained_symmetries  # noqa: E402
import weight_space.algebra.solver_execution as solver_execution  # noqa: E402
import weight_space.algebra.solver_plan as solver_plan  # noqa: E402

EXPRESSION_TOLERANCE = 1e-10
SYMMETRY_RELATIVE_TOLERANCE = 1e-9
EDIT_TOLERANCE = 1e-8
PROTECTED_DRIFT_TOLERANCE = 1e-5
SEQUENCE_LENGTH = 6
PARAMETER_SCALE = 0.3
LOGIT_MARGIN = 2.0
FEASIBLE_PROTECTED_SEQUENCES = 3
INFEASIBLE_PROTECTED_SEQUENCES = 8
CONTRACTION_PROTECTED_SEQUENCES = 15
EDITED_LAYER = 1

expression = pretrained_gpt2_expression
weights_of = pretrained_gpt2_weights


def report(label: str, holds: bool, detail: str) -> dict[str, bool]:
    print(f'  {label:58} {"ok" if holds else "FAIL"}  {detail}')
    return {label: holds}


def random_gpt2() -> transformers.GPT2LMHeadModel:
    config = transformers.GPT2Config(
        n_layer=2, n_head=2, n_embd=32, vocab_size=100, n_positions=64,
        activation_function='gelu_new', bos_token_id=0, eos_token_id=0)
    model = transformers.GPT2LMHeadModel(config).eval().double()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(torch.randn_like(parameter) * PARAMETER_SCALE)
    return model


def random_sequences(count: int) -> tuple[torch.Tensor, ...]:
    return tuple(torch.randint(0, 100, (SEQUENCE_LENGTH,)) for _ in range(count))


def check_expression(model: transformers.GPT2LMHeadModel) -> dict[str, bool]:
    sizes = weights_of.sizes_of(model.config, SEQUENCE_LENGTH)
    axes = expression.gpt2_axes()
    block = weights_of.compiled_expression(
        expression.gpt2_block(axes, sizes.head_width), sizes)
    with_unembedding = weights_of.compiled_expression(
        expression.gpt2_block_with_unembedding(axes, sizes.head_width), sizes)
    sequence = random_sequences(1)[0]
    streams = weights_of.residual_streams(model, sequence)
    mask = weights_of.causal_mask(SEQUENCE_LENGTH, torch.float64)
    results: dict[str, bool] = {}
    for layer in range(model.config.n_layer):
        difference = float((block((streams[layer], mask),
                                  weights_of.block_weights(model, layer))
                            - streams[layer + 1]).abs().max())
        results |= report(f'block {layer} matches transformers',
                          difference < EXPRESSION_TOLERANCE, f'{difference:.1e}')
    last = model.config.n_layer - 1
    logits = with_unembedding(
        (streams[last], mask),
        weights_of.block_weights(model, last) | weights_of.unembedding_weights(model))
    difference = float((logits - pretrained_edits.logits_of(model, sequence)).abs().max())
    return results | report('last block and unembedding match the logits',
                            difference < EXPRESSION_TOLERANCE, f'{difference:.1e}')


def check_classification() -> dict[str, bool]:
    axes = expression.gpt2_axes()
    contraction = weights_of.weight_slot_of(expression.CONTRACTION_WEIGHT)
    value = weights_of.weight_slot_of(expression.VALUE_WEIGHT)
    attention_output = weights_of.weight_slot_of(expression.ATTENTION_OUTPUT_WEIGHT)
    expected_affine = {
        'attention sublayer': {value, attention_output,
                               weights_of.bias_slot_of(expression.VALUE_WEIGHT),
                               weights_of.bias_slot_of(expression.ATTENTION_OUTPUT_WEIGHT)},
        'block output': {contraction,
                         weights_of.bias_slot_of(expression.CONTRACTION_WEIGHT)},
        'logits': {weights_of.weight_slot_of(expression.UNEMBEDDING_WEIGHT),
                   weights_of.learned_array_slot_of(
                       expression.gain_name(expression.FINAL_NORM)),
                   weights_of.learned_array_slot_of(
                       expression.shift_name(expression.FINAL_NORM))},
    }
    models = {'attention sublayer': expression.attention_sublayer(axes, 16),
              'block output': expression.gpt2_block(axes, 16),
              'logits': expression.gpt2_block_with_unembedding(axes, 16)}
    results: dict[str, bool] = {}
    for name, model in models.items():
        classification = affine_slots.classify_slots_at_output(
            show_grabbed_parameters.grab_parameters(model))
        affine = {slot for slot, kind in classification.items()
                  if kind is affine_slots.SlotClassification.AFFINE}
        results |= report(f'affine slots at the {name}', affine == expected_affine[name],
                          ', '.join(sorted(affine)))
    joint = {name: joint_slot_degree.classify_joint_dependence_at_output(
        show_grabbed_parameters.grab_parameters(models[name]),
        frozenset({value, attention_output})).dependence
        for name in ('attention sublayer', 'block output')}
    return results | report(
        'joint degree of the value and output projections',
        joint == {'attention sublayer': joint_slot_degree.JointDependence.MULTILINEAR,
                  'block output': joint_slot_degree.JointDependence.NONLINEAR},
        ', '.join(f'{name} {dependence.value}' for name, dependence in joint.items()))


def check_symmetries(model: transformers.GPT2LMHeadModel) -> dict[str, bool]:
    derived = pretrained_symmetries.derived_block_symmetries(16)
    signatures = pretrained_symmetries.signatures(derived)
    results = report('derived group of a block',
                     signatures == pretrained_symmetries.expected_block_signatures(),
                     '; '.join(generator.describe() for generator in derived))
    sequences = random_sequences(3)
    for generator in derived:
        change = pretrained_symmetries.largest_relative_logit_change(
            model, EDITED_LAYER, generator, sequences)
        results |= report(f'{generator.kind.value} on {generator.slot_transforms[0].slot} '
                          f'keeps the logits', change < SYMMETRY_RELATIVE_TOLERANCE,
                          f'relative change {change:.1e}')
    refusals = pretrained_symmetries.expected_refusals(16)
    return results | report('rotation of the residual and scaling of the hidden units '
                            'are refused',
                     all(reason is not None for reason in refusals.values()),
                            '; '.join(f'{name}: {reason}'
                                      for name, reason in refusals.items()))


def check_unembedding_edit(model: transformers.GPT2LMHeadModel) -> dict[str, bool]:
    untied = pretrained_edits.untied_copy(model)
    width, vocabulary = model.config.n_embd, model.config.vocab_size
    slot_model = pretrained_edits.single_linear_model(width, vocabulary, 'lm_head')
    slot = slot_model.slot_names()[0]
    weights = {slot: untied.lm_head.weight.detach().T.clone()}
    edit_prompts = random_sequences(2)
    targets = (7, 11)
    edit_inputs = tuple((pretrained_edits.unembedding_keys(untied, prompt)[-1:],)
                        for prompt in edit_prompts)
    edit_targets = tuple(pretrained_edits.raised_target_logits(
        pretrained_edits.logits_of(untied, prompt)[-1], target, LOGIT_MARGIN).unsqueeze(0)
        for prompt, target in zip(edit_prompts, targets))
    results: dict[str, bool] = {}
    for count, expected in ((FEASIBLE_PROTECTED_SEQUENCES, solver_plan.Feasibility.FEASIBLE),
                            (INFEASIBLE_PROTECTED_SEQUENCES,
                             solver_plan.Feasibility.INFEASIBLE)):
        protected = random_sequences(count)
        request = solver_plan.EditRequest(
            edit_inputs=edit_inputs, edit_targets=edit_targets,
            protected_inputs=(tuple(torch.cat([pretrained_edits.unembedding_keys(
                untied, sequence) for sequence in protected]).unsqueeze(0)),))
        report_of = solver_plan.affine_feasibility(slot_model, slot, request, weights)
        results |= report(f'lm_head edit with {count * SEQUENCE_LENGTH} protected keys: '
                          f'{expected.value}', report_of.feasibility is expected,
                          report_of.reason())
        if expected is not solver_plan.Feasibility.FEASIBLE:
            results |= check_planner_refuses(slot_model, request, weights)
            continue
        plan = solver_plan.plan_edit(slot_model, request, weights)
        outcome = solver_execution.execute_plan(slot_model, plan, request, weights)
        edited = pretrained_edits.with_unembedding(untied, outcome.weights[slot])
        miss = max(float((pretrained_edits.logits_of(edited, prompt)[-1] - target[0])
                         .abs().max()) for prompt, target in zip(edit_prompts, edit_targets))
        drift = max(float((pretrained_edits.logits_of(edited, sequence)
                           - pretrained_edits.logits_of(untied, sequence)).abs().max())
                    for sequence in protected)
        results |= report('closed-form lm_head edit reaches targets and protects',
                          miss < EDIT_TOLERANCE and drift < PROTECTED_DRIFT_TOLERANCE,
                          f'target miss {miss:.1e}, protected drift {drift:.1e}')
    return results


def check_planner_refuses(slot_model: solver_plan.ParametrisedModel,
                          request: solver_plan.EditRequest,
                          weights: solver_plan.SlotWeights) -> dict[str, bool]:
    try:
        solver_plan.plan_edit(slot_model, request, weights)
    except solver_plan.NoUpstreamSlot as refusal:
        return report('planner refuses an infeasible model of one slot', True,
                      str(refusal)[:60])
    return report('planner refuses an infeasible model of one slot', False,
                  'a plan was returned')


def check_contraction_edit(model: transformers.GPT2LMHeadModel) -> dict[str, bool]:
    feed_forward_width = 4 * model.config.n_embd
    slot_model = pretrained_edits.single_linear_model(
        feed_forward_width, model.config.n_embd, 'c_proj')
    slot = slot_model.slot_names()[0]
    contraction = model.transformer.h[0].mlp.c_proj
    weights = {slot: contraction.weight.detach().clone()}
    edit_prompt = random_sequences(1)[0]
    edit_position = 3
    key = pretrained_edits.contraction_keys(model, 0, edit_prompt)[edit_position:
                                                                    edit_position + 1]
    output_change = torch.randn(1, model.config.n_embd)
    protected = random_sequences(CONTRACTION_PROTECTED_SEQUENCES)
    request = solver_plan.EditRequest(
        edit_inputs=((key,),),
        edit_targets=(key @ weights[slot] + output_change,),
        protected_inputs=((torch.cat([pretrained_edits.contraction_keys(
            model, 0, sequence) for sequence in protected]),),))
    plan = solver_plan.plan_edit(slot_model, request, weights)
    outcome = solver_execution.execute_plan(slot_model, plan, request, weights)
    edited = pretrained_edits.with_contraction(model, 0, outcome.weights[slot])
    reached = pretrained_edits.captured_output_of(
        edited, edited.transformer.h[0].mlp, edit_prompt)[edit_position]
    wanted = pretrained_edits.captured_output_of(
        model, model.transformer.h[0].mlp, edit_prompt)[edit_position] + output_change[0]
    miss = float((reached - wanted).abs().max())
    drift = max(float((pretrained_edits.logits_of(edited, sequence)
                       - pretrained_edits.logits_of(model, sequence)).abs().max())
                for sequence in protected)
    return report(f'closed-form c_proj edit, {plan.feasibility.feasibility.value} with '
                  f'{plan.feasibility.protected_key_rank} protected key rank',
                  plan.feasibility.feasibility is solver_plan.Feasibility.FEASIBLE
                  and miss < EDIT_TOLERANCE and drift < PROTECTED_DRIFT_TOLERANCE,
                  f'output miss {miss:.1e}, protected logit drift {drift:.1e}')


def cases() -> dict[str, bool]:
    torch.manual_seed(0)
    model = random_gpt2()
    return (check_expression(model) | check_classification() | check_symmetries(model)
            | check_unembedding_edit(model) | check_contraction_edit(model))


if __name__ == '__main__':
    results = cases()
    failed = [label for label, holds in results.items() if not holds]
    print('all ok' if not failed else f'FAILED: {failed}')
    sys.exit(1 if failed else 0)
