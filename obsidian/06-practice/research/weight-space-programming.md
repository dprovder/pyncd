---
tags: [layer/practice, research]
status: evolving
agent: Claude Opus 5.5, effort 10, 2026-12-02
---

# Weight-Space Programming and the Parametrised Form of a Model

Weight-space programming is the name given in November 2026 to a general-purpose language model reading, writing or editing the weights of another network directly, with no gradient descent and no trained helper model. The term comes from a blog post by Takehi, Teoh, Zhang and Khattab of MIT CSAIL. This note records what the first papers on it report and which of their difficulties the parametrised form of a model in this package bears on. The parametrised form is the expression returned by `show_grabbed_parameters.grab_parameters`, described in [[Backpropagation]] and [[Para Wrap]].

Every paper below was read on 2026-12-02 from its HTML version at `https://arxiv.org/html/<id>`, which serves the latest version. A paper is cited by arXiv id and version, with the section, table or appendix that holds the fact. The blog post itself could not be read, because the network policy of the session allowed `arxiv.org` alone. A fact about the blog post is therefore taken from the papers that cite it, and is marked **not verified** where it appears.

## 1. The papers read

| arXiv id | title | authors | what the language model is given | what it returns |
|---|---|---|---|---|
| 2611.18553v1 | WeightBench | Marasini, Khadka, Rahimi, Southern Mississippi | the weights through a metered NumPy interface in a sandbox, and the task (§3.1, App. B) | edited or written weights, or an answer |
| 2611.25476v2 | WeightCode | Bo Li, Ling Yang and eleven others | a Python kernel holding the weights, the forward pass and the task (§3.1) | a NumPy program that computes new weights |
| 2611.36676v1 | How Much Weight Can Your LLM Bench? (OpenWSP) | Moreira (MIT), Lumburovska (Zurich, ZHAW) | disguised weights of open models in a Python kernel, with a budget of forward passes (§2.3) | an answer or replaced tensors |
| 2611.16981v1 | Compiling Known Rules into Compact Neural Agents | Lehmann | the source of a game simulator, and the actor as prose, a NumPy reference and the tensor shapes (A.3) | a Python `build()` that constructs every tensor |
| 2611.11604v1 | Weight-Space Programming of Policies and Their Verification via Model Checking | Gross | a PRISM model, a PCTL property, and which input is which feature and which output is which action (§4.1) | every weight value as JSON |
| 2611.21958v1 | Weight-space programming for a tractor guidance controller | Oksanen, TU Munich and Aalto | the plant equations, the forward pass in prose, and labelled weight tables with named columns (A.2) | every weight value as JSON |
| 2611.21449v1 | Replicating and Extending Weight-Space Programming | Goworek, Hickey, Nanni, O'Reilly, Alan Turing Institute | the original prompt, with weights as text and input channels named by role (§3.2) | weights, or an answer |
| 2611.20953v1 | Same Fix, Different Weights | Kundu, TCG Crest | the original format, one line per input unit with the matrix printed as `[in, out]` (§4.2) | weights, edits, or an answer |
| 2611.08070v1 | Can an LLM Actually Reason and Program about Neural Network's Weights | Ahmed, BRAC University | the layer formulas and every weight as text rounded to three places (§4.3) | an answer |

## 2. The results

WeightBench scores Claude Opus 5.5 at 0.535 over 42 tasks, and GPT-6.1-sol at 0.568 against 0.546 for Opus on the 38 tasks both ran (Table 1). Writing a network separates the models most, at 0.863 for GPT-6.1-sol and 0.829 for Opus. Data-free compression lies between 0.177 and 0.238 for every model. Telling an impossible edit from a hard one scores about 0.5, which the authors describe as the baseline of random guessing.

OpenWSP finds that the agents succeed mainly by testing candidate edits with forward passes. When the agent has to design an edit from the weights by hand, GPT-6.1 Sol falls from 73.4 to 37.2 and Opus 5.5 from 48.9 to 14.6 (§3.4). A second model that already holds the skill helps none of the four agents, because weights cannot be copied between different architectures (§2.2).

WeightCode installs a computation with a program rather than with a list of numbers. A SCAN transformer goes from 0% to 99.8% exact match on the `jump` split with 257 weights changed. Ten programs, run again on five ViT-Lite networks trained from other seeds, keep 83% to 110% of their gain. The numerical edit copied to the same networks gains between −1.42 and +0.01, and aligning the units by matching activations does not rescue it (§4.3, A.8). A program transfers because it measures again on each network which units are idle and which direction carries the noise. It refers to parameters by name and to blocks by position.

Lehmann's written networks solve 33% to 56% of held-out levels with a fixed actor and 68% to 90% when the writer also designs the graph. Python players written by the same models solve 97% to 100% (Table 1). Of the parameters of a written network, 93% are exactly zero and 90% of the rest are small integers or powers of two (§4.3). The paper describes the result as "close to compiling programs into networks ... except that the writer, not a compiler, derives the computation".

The critiques find that reading succeeds through the first and last layers. Ahmed attributes it to "local arithmetic plus dataset priors" rather than to tracing the computation through the weights (2611.08070v1, Abstract). Goworek and co-authors find that reading a game network is mostly reading its input layer, and that a heatmap of the norm of each input cell shows a person the same layout (2611.21449v1, §3.2). Kundu finds that every successful control edit implements a known textbook controller (2611.20953v1, §10).

## 3. The failures that concern the form of the weights

The most common invalid output is a matrix of the wrong shape. Gross counts 32 of 67 DeepSeek answers and 8 of 28 Kimi answers with a wrong shape, and in 38 of the 40 a hidden matrix has 30, 31, 33 or 34 rows where 32 were declared, "which suggests that the LLM loses count while writing a long matrix" (2611.11604v1, §5.5). Oksanen reports three invalid proposals from GPT-6 Astra, all with a wrong row length (2611.21958v1, §4.6). Lehmann reports 168 invalid artifacts in 204 sessions that produced none, meaning wrong tensor names or shapes or values that are not finite (2611.16981v1, A.5, A.9).

No paper gives the language model a description of the architecture in which each axis of a weight is named and related to the activations it meets. The descriptions are prose, a NumPy reference, forward code with parameter names and shapes, or tables whose columns are named by hand. Gross lists writing the weights neuron by neuron, in sparse form or through generated code as the way to larger networks (§7).

## 4. The use of weight-space symmetries

Two benchmarks transform the weights by a function-preserving symmetry, and both use the transform to hide which public checkpoint a network came from. WeightBench applies rotations and permutations of the hidden axes, and permutations alone where a LayerNorm with a gain per coordinate makes a rotation change the function (2611.18553v1, §3.3, App. E). OpenWSP permutes MLP neurons and attention heads at random, and permutes each model separately when a task involves several, so the agent has to align them (2611.36676v1, §2.1).

Kundu permutes hidden units as a control on reading and finds the control "close to trivial". A permutation leaves the set of values in each input row and each output column unchanged, and the model reads a network row by row and column by column (2611.20953v1, §4.6). No paper applies a positive rescaling of ReLU units, an invertible map between the query and key weights, or a rotation through an RMSNorm without a gain. Each of those keeps the function and changes the statistics of rows and columns that the critiques say the readers rely on.

## 5. What the parametrised form of a model would contribute

`grab_parameters` writes every weight as an array whose axes are the model's own axes. In the listing of the encoder self-attention of `notebooks/classic/attention_is_all_you_need.py`, `W^{Q}` is `R[m, h, k]` and feeds `Linear<W^{Q}>(%2[{m}, {h}, {k}], %0[x, {m}])`, so the listing states which axis of the weight is contracted with which axis of the activation. Such a listing would replace the prose and hand-labelled tables of section 3. A weight program written against named slots and axes is checked for shape when it is built, and `torch_compile` executes it.

The symmetry group of a parametrised model can be derived from the expression, one rule per operator, as a registry in the manner of `para/registries/derivative.py`. The group has to be derived per wire and per position. In the attention listing the four projections carry one `k` axis, and the group holds two separate invertible maps on it, one between `W^{Q}` and `W^{K}` and one between `W^{V}` and `W^{O}`. A derivation that identified an axis with its uid would join the two maps into one, which is the error described under *Manipulating a `Broadcasted` by position* in [[Invariants]]. A derived group would supply the stronger controls absent from section 4, and the canonical form that WeightCode's copied edits lacked.

Lehmann's networks and the networks of 2611.21449v1 are sparse programs with near-integer weights in the class Tracr compiles. An expression in this package, together with a value for each `Grab` slot, is a representation of such a program that can be drawn, differentiated and compiled.

## 6. The four experiments of 2026-12-02

Four experiments in `weight_space/` tested section 5. Each has a validator and a log, and all four validators pass.

[[2026-12-02 Affine Slots and Null-Space Edits]] classifies each grabbed slot by whether the output is affine in it, reading operands by position. The classifier finds `W2` of the FFN and `W^{V}` and `W^{O}` of attention affine, and `W1`, `W^{Q}` and `W^{K}` nonaffine. The null-space edit, written as a morphism of Br, reaches its targets to about 1e-13 on the affine slots, and the same edit linearised misses by 6.5 to 28.6 on the nonaffine ones. Br has no operator for a matrix inverse or an orthogonalisation, so those two arrays are computed in torch and passed in.

[[2026-12-02 Predicting Edit Interference]] predicts the residual left on the keys of one edit by a second edit to within 3e-15 of the compiled network. Two edits stated as output deltas always commute, even while each destroys the other, so commutation does not detect interference. Two edits stated as targets commute exactly when neither interferes with the other. The package located the slot and its keys, and the prediction itself is linear algebra.

[[2026-12-02 Completing the Commutative Square]] derives the weights of `ψ ∘ f ∘ φ` for flips and shifts of the input and output to within 2e-14, and labels as impossible the cases that a least-squares fit confirms. `reindexing_absorption.absorb` does not reach a weight, because a weight is a `Grab` with no tiled position and the absorption composes plain rearrangements alone, so the weights are transformed directly by position.

[[2026-12-02 Structured Jacobians of Protected Behaviour]] computes the null space of protected behaviour for a slot from the activation and the downstream map, and agrees with the explicit Jacobian to 3.1e-10 or better on five slots. At sizes 48, 192 and 24 the factored form holds 36,864 numbers against 10.6 million and takes 3 ms against about 5 s. Most of the first-order null space of `W^{Q}` is an exact invariance, because a softmax is unchanged when a constant is added to every score of one query.

## 7. The four experiments that followed

[[2026-12-02 Joint Degree of Several Slots]] labels a wire by its degree in each slot of a set. The chain `W2 W1 x`, the residual block and attention in `{W^{V}, W^{O}}` are bilinear, the scores are bilinear in `{W^{Q}, W^{K}}`, and the outputs after a softmax or a ReLU are nonlinear. A fit along random directions confirms every degree to about 2e-16. A chain of Linears with nothing between them is affine in the product of its weights, which pyncd writes as one contraction.

[[2026-12-02 Deriving Parameter Symmetries]] derives the exact symmetries of a parametrised model from one invariance rule per operator, and every derived symmetry keeps the output to 7e-15 at large magnitude. Attention gives a permutation of heads and two separate GL(k) groups per head, one between `W^{Q}` and `W^{K}` and one between `W^{V}` and `W^{O}`, although all four weights carry one `k` axis object. The invariance of `W^{Q}` found at given inputs in the Jacobian experiment has no parametric counterpart, and its dimension falls to 0 over eight sequences. The group of a composite does not follow from the groups of its parts taken one at a time.

[[2026-12-02 Constrained Edits without the Jacobian]] compares the solver built from the derived factors with LSQR on Jacobian–vector products and with the explicit Jacobian. Where the downstream map is the identity, at `W2` and `W^{O}`, the structured solver is 10 to 240 times faster than LSQR. At `W^{V}` from |m| = 128 and in the Gauss–Newton loop on `W1` it is slower, because the downstream map is formed and factorised densely. LSQR does not converge on `W^{V}` with Gaussian weights, where the structured solver reaches 1e-12.

[[2026-12-02 Composing Edit Solvers]] adds a check that decides from the keys whether a closed-form edit exists, and a planner that edits an upstream slot along the directions orthogonal to its protected activations before a closed-form correction at the output slot. The planner meets the targets to 1.4e-11 or better with protected drift under 2e-15 on four of five tasks. It stalls when the target needs inactive ReLU units to switch on, and its weight change and its change at held-out inputs are larger than those of fine-tuning.

## 8. The analyses and edits on the released GPT-2 small

[[2026-12-02 Editing Pretrained GPT-2]] writes GPT-2 small as a pyncd expression and loads the released weights. The compiled expression gives logits within 7.6e-5 of the `transformers` model over all twelve blocks. Each LayerNorm reads the output of the sublayer before it, so the affine slots shrink to the last Linear before each output: the MLP output projection at the block output, and the unembedding at the logits. The derived symmetries are head permutation, the two per-head GL(k) groups and permutation of the MLP hidden units, each carried onto the biases, and each keeps the logits to 7.2e-7 relative in float32. The derivation refuses a rotation of the residual stream, because the LayerNorm gain is elementwise.

The feasibility check decides whether the closed-form edit exists. At the unembedding it holds up to 100 protected sentences (985 positions) and fails from 150 sentences, where the keys reach rank 768. Where it holds, the closed form makes all five edits with a drift of 3.3e-10 on the protected outputs, and no fine-tuning run matched that drift. A ROME-style edit at the MLP output projection of layer 6 generalises to 15 of 15 paraphrases, and protecting 200 sentences lowers the held-out KL divergence from 0.18 to 3.8e-3. The structured solver takes 1.1 s at the MLP output projection, where LSQR stops after 319 s at a relative residual of 3.4e-4. At the full unembedding of 50257 tokens the structured solver takes 2.6 s and LSQR runs out of memory. Fine-tuning every parameter made none of the five edits in 20 steps, and that baseline is under-tuned.

## 9. The two-layer edit of GPT-2 small

[[2026-12-02 Two-Layer Edits of GPT-2]] edits the feed-forward output projection of layer 11 or layer 6 where the closed-form edit at the unembedding is infeasible or poorly conditioned. The closed form at the unembedding stops existing between 108 and 110 protected sentences. With 150 protected sentences it can change nothing. A projected Gauss–Newton step at either upstream layer then makes all five edits and all fifteen paraphrases. Computed in float64, the largest change of a protected logit over all 1446 protected positions is 1.7e-13 at layer 11 and 2.7e-13 at layer 6, where the change passes through five attention layers. Near the feasibility threshold, at 108 sentences, the upstream step generalises to 15 of 15 paraphrases against 12 of 15 for the closed form, with half its weight change. Fine-tuning the same two slots never kept the protected logits, which moved by 0.23 to 0.95.

The planner of [[2026-12-02 Composing Edit Solvers]] does not scale to a GPT-2 projection, because its Jacobian would hold about 2.4 million rows. A factored step solves a 155 by 155 system in its place. The correction at the unembedding fails when it fits all 50257 logits, with a weight change of 113 to 965, because the upstream step moves the unwatched logits and the correction can only reach them through keys that lie about 1% outside the protected span. Fitting the target token and the 30 highest-ranked tokens instead makes the correction close to zero.

## 10. The audit and the inverse compiler

[[Compositional Inverse Compiler]] classifies every result of the ten experiments by its source, states the weight-space inverse problem as a preimage under the evaluation of a parametrised morphism, compares that statement with parametric lenses and with compositional optimisation over undirected wiring diagrams, and proposes a compiler of seven passes. `weight_space/inverse_compiler/` derives the projected Gauss–Newton step of section 9 for any `Linear` slot whose key the slot does not reach, with no knowledge of GPT-2.

## See also

- [[Compositional Inverse Compiler]] — the audit, the formulation and the compiler
- [[Backpropagation]] — `grab_parameters` and the tape slots of a parametrised model
- [[Para Wrap]] — how a grabbed parameter is drawn
- [[Invariants]] — reading a `Broadcasted` by position
- [[Quantization]] — the pass a rotation through an RMSNorm would precede
