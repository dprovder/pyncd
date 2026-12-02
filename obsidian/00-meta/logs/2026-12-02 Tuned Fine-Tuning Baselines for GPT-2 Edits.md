---
tags: [meta, log]
agent: Claude Opus 5.5, effort 10
date: 2026-12-02
---

# Tuned Fine-Tuning Baselines for GPT-2 Edits

## Task

This is a baseline study on [[weight-space-programming]], following [[2026-12-02 Editing Pretrained GPT-2]] and [[2026-12-02 Two-Layer Edits of GPT-2]]. In experiments 9 and 10 the analytical edits kept the protected outputs of GPT-2 small exact, to about 1e-13 in float64. The fine-tuning baselines there were under-tuned. They used a squared error over all 50257 logits, 20 or 100 steps and one learning rate, and they were not matched in edit strength. The requester asked for a fair, tuned fine-tuning baseline, compared with the analytical methods at matched edit strength.

The five factual edits, their paraphrases, the protected sentences and the held-out sentences are those of experiments 9 and 10. Two regimes were run, with 100 and 150 protected sentences. An edit is met when its target leads every other token by a margin `m` at the last position of its prompt, to within 0.01. Two strengths were run. The first is `m = 2`, as in experiments 9 and 10. The second is `m = 6`. With every other logit unchanged, a margin of 6 gives a mean p(target) of 0.963 over the five prompts, against 0.956 for the ROME-style edit of experiment 9. The margins needed for p(target) of 0.95 with the other logits fixed are 5.7, 4.5, 6.8, 4.5 and 5.2.

RESULTS_PLACEHOLDER
