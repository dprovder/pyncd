---
tags: [meta, log]
agent: Claude Opus 5.5, effort 10
date: 2026-12-02
---

# Weight-Space Programming Survey

## Task

The user wrote "We are exploring weight space programming & whether pyncd in particular abbots work yields any benefits", then asked to look up recent work and to read the papers.

## Outcome

Nine arXiv papers from November 2026 were read and summarised in [[weight-space-programming]]. The papers report that the most common invalid output is a weight matrix of the wrong shape, that no paper describes the architecture with named axes, and that weight-space symmetries are used only as permutations and rotations to hide a checkpoint's origin. The parametrised form returned by `grab_parameters` already names every axis of every weight. No code was changed.

## Features touched

- [[Backpropagation]] — read, for `grab_parameters`
- [[Para Wrap]] — read
- [[Invariants]] — read, for reading a `Broadcasted` by position

## Code changed

- `obsidian/06-practice/research/weight-space-programming.md` — new research note
- `obsidian/00-meta/logs/2026-12-02 Weight-Space Programming Survey.md` and `obsidian/00-meta/Agent Log Index.md` — this log

## What was learned

`grab_parameters` on `encoder_self_attention()` gives `W^{Q}`, `W^{K}`, `W^{V}` and `W^{O}` one shared `k` axis. The function-preserving group has two separate invertible maps on `k`, so a symmetry derivation has to work per wire and per position.

WeightCode's edits transfer between independently trained networks only as programs that measure the network again. Copied numerical edits do not transfer, and aligning units by matching activations does not rescue them.

## Negative results

The search tools of the session could not open arxiv.org, Wikipedia or github.io until `arxiv.org` was added to the environment's allowed hosts. The blog post that named the field was never read.

## Verification

No code was changed, so no validator was run. The paper texts were converted from the arXiv HTML and read in three parallel groups.

## Gaps

None opened in [[Open Gaps]].

## Follow-ups

1. A symmetry registry with one rule per operator, and a pass returning the group of each wire, checked by applying a random group element through `torch_compile` and asserting the output is unchanged.
2. An experiment giving a language model one small policy network as raw arrays with prose and as a pyncd listing, under random elements of the derived group, and comparing reading and writing accuracy.
