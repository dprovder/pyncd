---
tags: [layer/practice, research]
status: evolving
agent: Claude Opus 5.5, effort 10, 2026-12-02
---

# Compositional Inverse Compiler

Claude Opus 5.5, effort 10.

The hypothesis under test is that the compositional structure of a neural circuit carries enough information to derive specialised solution programs for constrained weight-space problems automatically. The ten experiments of 2026-12-02, summarised in [[weight-space-programming]], supply the evidence. This note audits them, states the inverse problem in categorical terms, compares the statement with the existing categorical frameworks for optimisation, proposes a compiler of seven passes, and states the theoretical limits of such a compiler. `weight_space/inverse_compiler/` implements the central types and the passes for the cases the experiments already covered, and `weight_space/validate_inverse_compiler.py` checks them. The session is logged in [[2026-12-02 Inverse Compiler Audit and Formalism]]. Section 10 measures the compiler against tuned baselines and ablates each pass, and section 10.5 states the verdict of that measurement.

## 1. The audit of experiments 1 to 10

### 1.1 The source of each result

Each result is assigned one of five sources. A result derived by a rule over the expression comes from Abbott's algebra: a registry of per-operator rules applied by position to the `Broadcasted` morphisms of a grabbed model. A result of ordinary linear algebra holds for any matrix of the same shape and would be the same without the package. A numerical observation is a measurement. Architecture-specific knowledge is a fact about one model entered by hand. A supplied specification is a target, a protected set or a choice of watched outputs entered by the requester.

| experiment | result | source |
|---|---|---|
| 1. Affine slots | which slots the output is affine in | expression rule (`operand_linearity`) |
| 1 | the null-space edit `D (QᵀU)⁻¹ Qᵀ` | linear algebra, written as a **Br** morphism except for the inverse and the orthogonalisation |
| 1 | targets met to 1e-13 on affine slots, missed by 6 to 29 on the others | numerical observation |
| 2. Edit interference | which `Linear` reads the slot, and the prefix computing its keys | expression rule (cut of the graph) |
| 2 | the residual `D2 (Q2ᵀU2)⁻¹ Q2ᵀ U1` and the commutation conditions | linear algebra |
| 2 | the weight orientation `[inputs, outputs]` | the convention of `ops.Linear`, applied by hand |
| 3. Commutative square | covariant and contravariant reads of a reindexing into the first and last weight | expression rule for the position, architecture-specific for the chain `Linear`, `ReLU`, window `View` that the derivation walks |
| 3 | the impossible cases | numerical observation (a least-squares fit), with no proof |
| 3 | the window row | supplied beside the model |
| 4. Structured Jacobians | the factor `downstream ∘ (A ⊗ I)` at a `Linear` slot | expression rule for the site, linear algebra for the factor |
| 4 | the downstream map | torch forward mode on the compiled remainder, with no pyncd derivative rule |
| 4 | most of the first-order null space of `W^{Q}` is a softmax invariance | numerical observation, explained afterwards |
| 5. Joint degree | joint degree and cross terms of a set of slots | expression rule (`operand_degree`) |
| 5 | the product slot of a bare `Linear` chain and its rank bound | expression rule and linear algebra |
| 6. Symmetries | generators of the parameter symmetry group | expression rule (`symmetry_rules`) with a global fixpoint over the wiring |
| 6 | the `W^{Q}` invariance holds only at given inputs | numerical observation with an argument |
| 7. Constrained edits | the split of the least-norm problem into one problem per output entry | linear algebra on the factor of experiment 4 |
| 7 | 10 to 240 times faster than LSQR where the downstream map is the identity, slower where `M` is dense | numerical observation |
| 8. Composing solvers | the feasibility test | linear algebra on keys located by an expression rule |
| 8 | exact protection by the free input directions of an upstream slot | expression rule (the key does not depend on the slot) and linear algebra |
| 8 | choice of the upstream slot by one linearised step | numerical observation |
| 8 | the five tasks | supplied specification |
| 9. GPT-2 | the GPT-2 expression, GELU through a sigmoid, the 0/1 causal mask | architecture-specific knowledge |
| 9 | slot classification and derived group on the released weights | expression rule |
| 9 | where feasibility stops, between 108 and 110 sentences at `lm_head` | numerical observation |
| 9 | the ROME target, the subject's last token, layer 6 | supplied specification and architecture-specific knowledge |
| 9 | the bias handled by subtracting it from the target | architecture-specific workaround |
| 10. Two-layer GPT-2 | the dual form of projected Gauss–Newton at `c_proj` | linear algebra, with the facts it needs derivable by rules (section 4) |
| 10 | the Jacobian through hooks on `transformers` modules, the layers 6 and 11 as candidates | architecture-specific knowledge |
| 10 | the target token with 30 competitors as the watched set | supplied specification |
| 10 | the whole-vocabulary target is out of reach through `ln_f` | numerical observation (a first-order bound computed with the released `ln_f`) |
| 10 | the whole-vocabulary correction fails | numerical observation, caused by a supplied specification that did not match the upstream step |

Abbott's algebra supplied the location of every edit, the classification of every slot, the joint degree, the symmetry group and the Kronecker factor of every `Linear` derivative. Linear algebra supplied every solution formula and every feasibility test. Every claim of impossibility outside a rank test rests on a numerical fit.

### 1.2 Duplicated abstractions

- `weight_space/registries/operand_linearity.py` is the truncation of `operand_degree.py` to degree one. Both registries hold the same three combinations and cover the same operators. `affine_slots.classify_slots` is `joint_slot_degree.classify_joint_dependence` on a set of one slot.
- Five functions put the leaves of a grabbed graph in an order or cut it at a wire: `affine_slots.leaves_in_dependency_order` and `morphism_producing_wire`, `structured_jacobian.flatten_parametrised_model` and `operations_reaching`, `symmetry_derivation.ModelWiring`.
- Three functions find the `Linear` reading a slot, with three different preconditions: `affine_slots.linear_fed_by_slot`, `structured_jacobian.find_slot_site` and `edit_network_keys.find_slot_keys`.
- Six implementations solve for the least-norm change orthogonal to a set of keys: `null_space_edit` as **Br** morphisms, `edit_specification.weight_change`, `solver_execution.projected_least_norm_solution`, `constrained_edit.structured_change`, `factored_upstream_edit.gauss_newton_coefficients` in the dual form, and now `inverse_compiler.processing.compiler_passes.closed_form_solve`.
- Four types state an edit: `solver_plan.EditRequest`, `constrained_edit.ConstrainedEditProblem`, `edit_specification.DeltaEditSpecification` and `TargetEditSpecification`, and `factored_upstream_edit.WatchedEdit` with `UpstreamProblem`. `inverse_problem.Specification` covers all four.
- Two `EditSolver` enums, in `solver_plan` and `constrained_edit`, name different sets of solvers.
- Four Gauss–Newton loops with a halving line search exist, in `constrained_edit`, `solver_execution`, `factored_upstream_edit` and `inverse_compiler.algebra.factored_slot_step`.
- Feasibility is tested by `solver_plan.affine_feasibility`, by `compiler_passes.key_feasibility` on keys given directly, and by `factored_upstream_edit.fraction_outside_span`.

### 1.3 Architecture specialisations

- `pretrained_gpt2_expression`, `pretrained_gpt2_weights`, `pretrained_symmetries`, `pretrained_edits` and `factored_upstream_edit` read or write `transformers.GPT2LMHeadModel` by module path, such as `h.{layer}.mlp.c_proj`.
- `commutative_square` walks a sequential chain of `Linear`, `ReLU` and one window `View`, and takes the window row beside the model.
- `structured_jacobian.substitute_size_symbols` replaces a size symbol by its name, which is how `torch_compile` evaluates the attention scale.
- `solver_tasks` and `constrained_edit_problems` construct the two small models of the experiments.

### 1.4 Operators without a rule

The table lists every subclass of `cat.Operator` in the package and whether a rule covers it, counting a rule registered for a parent class through the method resolution order, as each registry does. The column `derivative` is `para/registries/derivative.py`, and the column `pullback` is the registry of section 4.

| operator | linearity | degree | symmetry | pullback | derivative |
|---|---|---|---|---|---|
| `AdditionOp`, `Arithmetic`, `Einops`, `ReLU`, `SoftMax`, `View`, `Elementwise`, `Cast`, `Dropout` | yes | yes | yes, with `View` refusing | no | yes |
| `Linear` | yes | yes | yes | yes | yes |
| `LayerNorm`, `Normalize` | yes | yes | yes | no | no |
| `L1Norm`, `Maximum` | yes | yes | no | no | yes |
| `L2Norm` | yes | yes | no | no | no |
| `Transpose`, `ReindexTranspose` | no | no | no | no | yes |
| `Embedding`, `ConstantOp`, `Arrange`, `Product`, `WeightedTriangularLower`, `BitwiseXor`, `Modulo`, `FixedArray`, `GenericOperator`, `BlockOperator` | no | no | no | no | no |
| `Rotary`, `YarnRotary`, `ComplexRotary`, `RotaryLinear`, `Decomplex`, `PairsAsComplex`, `Select`, `IndexSelect`, `TopK`, `MergedPositions` (deepseek) | no | no | no | no | no |
| `CovariantView`, `ConcatenateAxes`, `DeconcatenateAxes`, `Caching`, `TypeConvert`, `Inject`, `Zero` | no | no | no | no | no |

`LayerNorm` and `Normalize` have no rule in the derivative registry, so the backward pass of pyncd cannot differentiate GPT-2. Experiments 4, 7, 9 and 10 differentiated the compiled expression with torch instead. `Embedding` has no rule anywhere, which is why a token embedding cannot be a decision slot.

### 1.5 Assumptions that block generalisation

1. The slot is the weight at operand 0 of a `Linear` with two operands. A `Linear` with a bias is refused by `find_slot_site` and by the pullback rule. GPT-2 was edited through a separate single-`Linear` expression with the bias subtracted from the target.
2. The slot is read by one operation. Tied weights, such as the GPT-2 token embedding and `lm_head`, break the argument that keeping the result of that operation keeps everything computed from the slot.
3. The model has one output wire.
4. No block repeats. `affine_slots.operation_leaves` raises `LoopBlockInModel`, which excludes the recurrences of `linear_attention/` as they are written there.
5. The downstream map is formed densely, one column per forward-mode derivative, in experiments 4 and 7. Its own structure, such as the attention matrix tensored with a block of `W^{O}`, is not used.
6. The rows of a slot result are read with the broadcast positions first. `solver_plan.check_row_layout` tests it at run time.
7. **Br** has no operator for a linear solve, an inverse or an orthogonalisation, so no solution program beyond a rank-one edit is a morphism of **Br**.
8. Dependence is computed per wire. A slot that is affine on a subset of its entries, such as the rows of a weight read by a selection, is classified as nonaffine.
9. A symmetry is one map on one position of a wire. Sign flips through an odd activation and translations into a later bias are not derived.
10. A convolution is a `View` with a strided row, which has no symmetry rule and does not compile at a stride other than one.

## 2. The inverse problem in categorical terms

### 2.1 The problem and its solution are two objects

Let `f : P ⊗ X → Y` be a morphism of `Para(Br)`, the expression returned by `grab_parameters`, with `P = P_D ⊗ P_F` split into the decision slots `P_D` and the fixed slots `P_F`. Write `f_θ` for `f(θ, −)`. A weight-space inverse problem is the tuple `(f, D, R, K, c, θ₀)` in which `R` is a set of requirements, `K` a preservation condition and `c` an objective on the change `Δ = θ_D − θ₀_D`, which is `‖Δ‖²` in every experiment. The feasible set is the following.

$$F = \{\theta_D : f_{(\theta_D, \theta_{0,F})} \text{ satisfies every requirement in } R \text{ and } K\}$$

The answer is a parameter transformation `θ₀ ↦ θ*` with `θ* ∈ F`, or a refusal. The object `(f, D, R, K, c)` is the problem. A program that computes `θ*` is a separate object, and two programs may solve one problem. `inverse_problem.InverseProblem` holds the problem and `solution_program.SolutionProgram` the program, and neither refers to the other.

A requirement is a subset of the outputs at given inputs. At sampled inputs `x₁, …, x_n` the requirement is a subset `S ⊆ Yⁿ`, and the feasible set is the preimage of `S` under the evaluation map `E(θ_D) = (f_θ(x₁), …, f_θ(x_n))`. The eight kinds of `inverse_problem.RequirementKind` differ in the shape of `S`. Exact output equality and preservation over samples are points of `Yⁿ`. A partial constraint and an equivariance are affine subspaces. A margin is a polyhedron. A probability bound `logsumexp(z) − z_a ≤ −log b` and a divergence bound are convex sets, because `logsumexp` is convex. Preservation over a domain is the infinite intersection over every point of the domain, a condition on the whole function `f_θ` that no finite set of outputs states. `registries/requirement_forms.py` records the shape of each kind.

### 2.2 The inverse of a morphism and inverse design over its parameters

The inverse of a morphism `g : X → Y` is a morphism `h : Y → X` with `g ∘ h = id` or `h ∘ g = id`, or in the relational reading the converse relation of `g`. It acts on the input port. Cruttwell, Gavranović, Ghani, Wilson and Zanasi attach gradient descent to the input port of a parametric lens to find an input that a fixed network maps to a wanted output, and call it deep dreaming (arXiv 2103.01931v2, §4.2). Deep dreaming computes an approximate inverse of `f_θ` at one output.

Inverse design over the parameters acts on the parameter port. Its object is the preimage of a set of functions under the curried map `P → Hom(X, Y)`, `θ ↦ f_θ`, which is no morphism of `Br` at all. At sampled inputs the curried map is replaced by the evaluation map `E : P_D → Yⁿ`, which is a morphism of `Br` built from `n` copies of `f` sharing one parameter wire, so the sampled problem is the preimage of `S` under a morphism of the category. A preservation over a domain cannot be reduced that way unless the slot's key is linear in the input, as section 4.3 shows.

The two differ in kind. The inverse of `f_θ` exists exactly when `f_θ` is invertible, and is unique when it exists. A preimage under `E` is a set, usually infinite when it is not empty, so inverse design needs an objective to choose a point, and the choice depends on the metric on `P`. Section 5.6 shows that the choice changes the edited function under a symmetry that does not preserve the norm.

### 2.3 Objectives, constraints, feasible sets and programs as diagrams

Hanks, Klawonn, Patterson, Hale and Fairbanks compose optimisation problems over undirected wiring diagrams, with an objective on each box and the shared decision variables on the junctions (arXiv 2403.05711v1, §3.1). Constrained problems compose as saddle functions, the Lagrangian `L(x, λ) = f(x) + λᵀ(Ax − b)` of each part being summed over the shared variables (§2.2 and §4.1). Gradient descent and Uzawa's algorithm are algebra morphisms from the problems to open dynamical systems, so a composite problem yields a distributed algorithm (§3.2, §4.3). Hanks, Fairbanks and Klawonn state the same for an arbitrary Cartesian reverse derivative category, with an open objective defined as a span `X ← N → Y` in the linear maps of the category together with an objective on `N` (arXiv 2403.19845v2, Definition 3.1).

The weight-space inverse problem fits that framework with no new formalism. Each sample set is a box whose map is the evaluation `E` built from `f`, all boxes share the junction `θ_D`, each requirement is a constraint box on the output junctions of its samples, and `‖Δ‖²` is a box on `θ_D`. The linearised feasible sets are linear or affine relations, and Bonchi, Sobociński and Zanasi show that the string diagrams of interacting Hopf algebras present exactly the linear relations over a field (arXiv 1403.7048v4, abstract). The key-orthogonal change set `{ΔW : K_p ΔW = 0}` is the composite of the relation `ΔW ↦ K_p ΔW` with the point `0`, a diagram of that kind.

What pyncd adds to those frameworks is the inside of each box. A Cartesian reverse derivative category gives each box a reverse derivative and nothing more (2403.19845v2, §2). The factored solver of experiment 7 and the dual step of experiment 10 rest on two facts that a reverse derivative does not expose: the derivative of a `Linear` result in its weight is the key tensored with the identity, and the key does not depend on the weight. Both are read from the expression by rules. The programs themselves are dynamical systems in the sense of 2403.05711v1, and **Br** cannot express them, since it lacks a solve operator (section 1.5, item 7). A loop block of pyncd could carry the iteration, which is a conjecture.

### 2.4 The literature compared

| work | what is composed | what the parameters are | constraints | relation to this note |
|---|---|---|---|---|
| Fong, Spivak, Tuyéras, arXiv 1711.10455v3 | learners, with an update and a request map, under a monoidal category `Learn` | a set `P` per learner | none | gradient descent with a fixed step and an error function whose partial derivative is invertible is a monoidal functor from parametrised functions to `Learn` (Theorem III.2). The edit of a slot is one update of one learner |
| Cockett and co-authors, arXiv 1910.07065v1 | maps with a reverse derivative | none | none | a reverse derivative is a forward derivative with a dagger on the linear maps, which form an additively enriched category with dagger biproducts (abstract). `para/registries/derivative.py` is an instance |
| Cruttwell, Gavranović, Ghani, Wilson, Zanasi, arXiv 2103.01931v2 | parametric lenses in `Para(Lens(C))` | the parameter port of a lens | none | models, losses, learning rates and optimisers are parametric lenses (§3). The input port gives deep dreaming (§4.2). The parameter port gives training, and constrained inverse design needs sets on that port, which lenses do not carry |
| Hanks, Klawonn, Patterson, Hale, Fairbanks, arXiv 2403.05711v1 | objectives and saddle functions over undirected wiring diagrams | shared junctions | equalities through Lagrangians | gradient descent and Uzawa's algorithm are algebra morphisms. A sufficient condition, the compositional data condition, says when a problem built from data is decomposable (Definition 3.6). The representation of section 2.3 is theirs |
| Hanks, Fairbanks, Klawonn, arXiv 2403.19845v2 | open objectives as decorated spans over a Cartesian reverse derivative category | shared variables | none | generalised gradient descent is a hypergraph functor to open dynamical systems |
| Bonchi, Sobociński, Zanasi, arXiv 1403.7048v4 | string diagrams of interacting Hopf algebras | none | linear relations | the linearised feasible sets are morphisms of this category |
| Abrahamsen, Kleist, Miltzow, arXiv 2102.09798v2 | none | the weights of a network | an error threshold on training data | deciding whether weights exist with total error below a threshold is ∃ℝ-complete (abstract). Section 5.7 uses it |
| Goel, Klivans, Manurangsi, Reichman, arXiv 2011.13550v1 | none | a depth-2 ReLU network | squared loss | training is NP-hard already for one ReLU (abstract) |

Every abstract above was read on 2026-12-02 from `https://arxiv.org/abs/<id>`, and the sections cited for 1711.10455, 2103.01931, 2403.05711 and 2403.19845 from `https://arxiv.org/html/<id>`.

## 3. The compiler of seven passes

`processing/compiler_passes.py` holds the passes. Each pass is an object with a name, a `PassSemantics` and `run(state) -> state`. `CompilationState` is a frozen record that each pass extends with `dataclasses.replace`.

| pass | output | semantics | status in code |
|---|---|---|---|
| 1. dependence and joint degree | joint degree of the output in the decision slots | within the algebra: a functor from the expression to monomial sets, one rule per operator | `DependencePass`, from `operand_degree` |
| 2. symmetry | slot actions of the derived generators | within the algebra: a closure of local rules over the wiring | `SymmetryPass`, from `symmetry_derivation` |
| 3. structured differentiation | for each decision slot, its reader, the pullback of preservation onto the slot, whether the key is a model input, whether the reader writes the output | an extension: the pullback registry of section 4 | `StructuredDerivativePass` and `registries/preservation_pullback.py` |
| 4. feasibility and conditioning | the rank report of each isolated slot, the part of the required change out of reach, the rank of the keys over a domain | a separate representation: linear algebra on data | `FeasibilityPass` |
| 5. reformulation | the problem class from the joint degree and the form of every requirement | a separate representation: the requirement forms | `ReformulationPass` and `registries/requirement_forms.py` |
| 6. solver selection and composition | a `SolutionProgram` with assumptions, guarantees and limits, or a `Refusal` | a separate representation: programs as sequences of steps | `SolverSelectionPass` |
| 7. verification | edit residual, sampled drift, drift at fresh points of a domain, change norm | a separate representation: execution of the compiled expression | `VerificationPass` |

Passes 1, 2, 3 and 5 read no weights and no data, and `compiler_passes.classify_problem` runs those four. A classification holds no wire, so two classifications compare with `==`.

The problem classes of `problem_classification.ProblemClass` are these.

- `LINEAR_LEAST_NORM`: affine equalities on outputs jointly affine in the decision slots. The closed form is exact and of least norm.
- `STAGED_KEY_ORTHOGONAL`: affine equalities on outputs that are nonlinear in the decision slots, with at least one decision slot read at a key that it does not reach. Protection is exact and the target is reached locally.
- `CONVEX_IN_SLOTS`: margins or convex constraints on outputs jointly affine in the decision slots. The problem is convex, and no solver is registered.
- `NONCONVEX`: the same constraints on outputs nonlinear in the slots.
- `NO_ISOLATED_SLOT`: affine equalities on nonlinear outputs with no isolated slot. No protection guarantee is available.

A reformulation carries an `Implication`: equivalent, sufficient (a restriction of the feasible set), necessary (a relaxation) or first order. A program that reaches an equivalent or sufficient reformulation satisfies the original problem. A refusal proves infeasibility only when the reformulation found infeasible is equivalent or necessary, and `Refusal.proves_infeasibility` reports it. A refusal with no implication records that no solver was found and makes no claim about the problem.

## 4. The step of experiment 10 derived from the expression

The projected Gauss–Newton step of `weight_space/algebra/factored_upstream_edit.py` can be derived from the parametrised expression with no knowledge of GPT-2. Four rules and two results of linear algebra give it.

1. The degree rules give the degree of the key of the slot's `Linear` in the slot itself. In a GPT-2 block the key of the feed-forward `c_proj` is the GELU of `c_fc`, which the `c_proj` slot does not reach, so its degree is zero.
2. The wiring gives the number of operations reading the slot. The `c_proj` weight is read once.
3. The pullback rule for `Linear` turns "keep every protected output" into "keep the result of the `Linear` at every protected row", which is `ΔW ⊥` every protected key. The result of the `Linear` is `W k(x)` with `k` independent of `W`, and nothing else reads `W`, so the model output at a protected input is a function of the inputs, the fixed slots and that result. The restriction therefore keeps every protected output exactly, to every order, through any number of attention layers. Experiment 10 measured 1.7e-13 and 2.7e-13 in float64.
4. The derivative rule for `Linear` gives `∂(W k)/∂W = k ⊗ I`.
5. Linear algebra gives every allowed change that moves the edit outputs as `ΔW = Ũᵀ G`, with `Ũ` the edit keys with their protected component removed, and the least-norm solution of the linearised equations as `G = Jᵀ (J (Ũ Ũᵀ ⊗ I) Jᵀ + μ I)⁻¹ r`.
6. `J`, the Jacobian of the watched outputs in the `Linear` result at the edit rows, is the reverse derivative of the rest of the model, compiled from the cut of the expression after the slot.

`inverse_compiler/algebra/factored_slot_step.py` implements the step from those facts alone, for any slot that pass 3 isolates. `validate_inverse_compiler.py` checks that its first step equals the primal step of `solver_execution.gauss_newton_direction` from experiment 8 to 3.4e-7, the difference left by the two dampings, and that the staged program on the feed-forward network keeps every protected output to 4.4e-16.

Five things in experiment 10 are not derived. The layers 6 and 11 were named by hand, where pass 3 would list every isolated `Linear` slot and pass 6 would rank them by one linearised step each. The watched set of the target and 30 competitors is a supplied specification. The `c_proj` has a bias, which the pullback rule refuses, although the extension is direct: with the bias held fixed the key is unchanged, and with the bias as a decision slot the key gains a constant 1. The reachability bound through `ln_f`, which showed that no change of 768 numbers reaches a whole-vocabulary target, needs the image of the downstream map, and no rule computes an image. The conditioning threshold of 1e-2 that chose between the closed form and the upstream step is a heuristic. Running the derived step on GPT-2 itself also needs a derivative of `LayerNorm`, which the derivative registry lacks, so the step would use torch on the compiled expression as experiments 9 and 10 did.

## 5. Theoretical limits

### 5.1 The dependency information is exact where it says constant or affine

The degree rules compute a set of monomials that contains every monomial of the true polynomial, by induction over the operations in dependency order: each rule returns a superset of the result's monomials when given supersets for its operands. A verdict of constant or affine is therefore exact, and a verdict of degree `d` or of nonlinear is an upper bound. The bound is loose in four known cases. Monomials can cancel. A ReLU network is piecewise affine in its first weight. A softmax is unchanged by adding a constant to every score of one query, so a nonlinear dependence can be locally flat in some directions. Dependence is computed per wire, so one dependent entry makes the whole wire dependent. The pullback rule reads only verdicts of constant, so its soundness inherits from the exact half.

### 5.2 Local rules are sound for symmetry and cannot be complete

Every derived generator is a symmetry, because every operation of its orbit admits the transformation by its rule. Experiment 6 showed that the group of a composite is not determined by the groups of its parts taken one at a time. The head permutation of attention is a joint transformation of three branches and the output projection, and no branch alone has a symmetry on the head position. The derivation is a fixpoint over the wiring and is compositional in that weaker sense.

No set of per-operator rules can find the whole stabiliser of a given weight setting. If a hidden unit has zero incoming weights, its outgoing weights can change freely without changing the function. That symmetry depends on the value of the weights, and a rule reads only the expression, which is the same for every value. The derived group is the generic one. Sign flips through odd activations and translations into a later bias are generic symmetries that the present rules also miss.

### 5.3 The status of each feasibility statement

- At an isolated slot whose `Linear` writes the output, with exact equalities and sampled preservation, the reformulation is equivalent. Full row rank of the projected edit keys is necessary and sufficient for every target to be reachable. The required change lying in the range of the projected keys is necessary and sufficient for the given target. Both are decided at a numerical tolerance, and close to the threshold the decision is fragile: experiment 10 found the closed form at `lm_head` feasible at 108 sentences and infeasible at 110.
- At an upstream isolated slot, the key-orthogonal restriction is sufficient. A solution of the restriction solves the problem, and a failure of the restriction proves nothing, because the full feasible set includes changes whose effect a later operation removes, such as the softmax shift of experiment 4.
- The linearised residual used to choose an upstream slot is neither necessary nor sufficient for the nonlinear problem. It missed the target that needs a ReLU unit to switch on in experiment 8 and in the validator.
- Under preservation over a linear domain, keys computed at witness points of the domain span a subspace of the true span. Witness keys spanning the whole key space therefore prove infeasibility at an output slot, and fewer witnesses prove nothing. When the key is the model input itself, the domain basis is the exact span.

### 5.4 The reach of each guarantee

The preservation guarantee of the key-orthogonal programs is exact to every order in the size of the change. It holds at the protected sample inputs, or at every point of a linear domain when the key is the model input, and says nothing at other inputs. The target guarantee of the closed form is exact and of least norm among all changes of that slot. The target guarantee of a staged program is local: Gauss–Newton reaches the target when it converges, and the validator shows a case where it does not while protection still holds to 9.4e-16. No program here makes a claim about held-out inputs, and experiments 8 to 10 found the held-out change of the protected edits comparable to fine-tuning or larger.

### 5.5 Composition of solution programs

Preservation composes sequentially. Suppose step one changes slot `A` orthogonally to its protected keys, so every protected activation after `A` is unchanged, and step two changes slot `B` orthogonally to its protected keys read after step one. Then the protected keys of `B` are those of the original model and every protected output is kept by both steps. The class `STAGED_KEY_ORTHOGONAL` rests on this argument.

Reaching the target does not compose sequentially. A later step that fits a different residual undoes the earlier progress, which is negative result 1 of experiment 10, where a correction fitting all 50257 logits after a step fitting 31 had a change of norm 113 to 965. Least norm does not compose sequentially either, since two least-norm steps are not jointly least-norm, which experiment 8 measured as larger changes than fine-tuning.

For slots on which the output is jointly affine, least-norm solvers compose in parallel. The joint minimum-norm change solves `(Σ_i J_i J_iᵀ) y = r` and sets `Δ_i = J_iᵀ y`, so the dual normal matrices of the slots add. The sum is the composition of saddle problems in 2403.05711v1, §4.1, specialised to quadratic objectives and linear constraints. It is not implemented.

### 5.6 Equivalent expressions and equivalent problems

Two expressions that denote the same parametrised morphism with the same slots give classifications that are each sound, by section 5.1, and can differ in precision, because the rules are per operator: a ReLU written as a `Maximum` and one written as `ReLU` meet different rules. The classification is an invariant of the expression and an over-approximation of the function. `h2m.recycle` leaves it unchanged on the feed-forward network and on attention, which the validator checks.

A symmetry `g` of the parameters maps the feasible set onto itself as a set of functions. The least-norm objective is invariant only when `g` preserves the norm. The validator edits `W2` of the feed-forward network at weights `θ`, at `θ` with the hidden units permuted, and at `θ` with them rescaled by positive factors. The permuted edit gives the same function to 3.6e-15 at 64 held-out inputs. The rescaled edit meets the same constraints exactly and differs from the first by 2.26 at the held-out inputs. A weight-space objective therefore names a problem only together with a choice of representative in each orbit, which the derived generators could fix, as follow-up 3 of [[2026-12-02 Deriving Parameter Symmetries]] proposes.

### 5.7 A general inverse compiler is necessarily incomplete

Take a two-layer network with every slot a decision slot, no preservation, and sampled equalities relaxed to a total squared error below a threshold. Deciding whether that problem has a solution is deciding whether the network can be trained to that error, which Abrahamsen, Kleist and Miltzow show is ∃ℝ-complete (2102.09798v2, abstract). A compiler that returned a program or a proof of infeasibility for every problem would therefore decide an ∃ℝ-complete problem, and the problems with exact equalities and preservation contain it as the case of empty preservation. A complete compiler is at least as hard as the existential theory of the reals. For softmax networks the constraints involve the exponential function, whose real theory is known to be decidable only under Schanuel's conjecture, a result of Macintyre and Wilkie that was not re-read in this session.

A useful compiler is therefore sound and incomplete. Each program states guarantees whose implications are correct, each refusal states whether it is a proof, and some problems receive neither a program nor a proof. The present compiler refuses the convex classes for want of a solver and refuses with no claim where no slot is isolated.

## 6. Novelty

The following are not new. The null-space edit is AlphaEdit (arXiv 2410.02355). The least-norm solution, the rank tests and the dual form are textbook linear algebra. Composing problems over shared variables and deriving distributed solvers is the work of Hanks and co-authors. The parametric lens and the reverse derivative category are the work cited in section 2.4. Parameter symmetries of networks are known, and WeightBench and OpenWSP used them. Projecting each gradient step off a set of keys is the step of AlphaEdit applied to fine-tuning, and the covariance-weighted rank-one and multi-layer updates are ROME and MEMIT.

The following may be new, subject to a search that this session did not make beyond the papers above. Per-operator rules over a broadcasted expression derive which rows of keys a preservation constraint pulls back to at a weight slot, including the reads at every token, the reads inside a loop whose keys depend on the slot, the windows at the edge of an axis, a second read of one weight, and the column of ones of a bias. The pullback is exact to every order through any later operation. The implication tag on each reformulation makes a refusal a proof or not by construction. The symmetry group of the parameters is derived by local rules closed over the wiring, and it is read off position by position so that one axis object carrying two groups is handled.

Phase 4 measured which of these matter, in section 10. The derived key rows matter. With keys plausibly written by hand, every projecting method lets the protected outputs drift, by 9e-3 in KL on GPT-2 and by 5e-4 to 9e-2 on ten of thirteen small slots. The certificate of infeasibility matters, because a blind solve returns a change of norm 1e12 to 1e14 with no warning. Once the keys are known, any projecting solver gives the same protection. Projected gradient with the derived keys matches the dual step, and a dense solve of every protected output is as good or better on small models. The factored step matters for scale and for the objective. On GPT-2 it makes a least-norm margin program tractable, and at `c_proj 6` that program gives a change of norm 2.16 at margin 2 and 2.68 at margin 6, where the other methods with exact protection give 4.43 to 6.56 and 8.26 to 25.58. The compiler does not yet select that program, which is written in the experiment script. The novelty supported by the evidence is therefore the derivation of the constraint and of the certificate from the expression, and the factored form of the step that makes the least-norm program tractable. On GPT-2 the derived keys of `c_proj` are the GELU outputs at every protected position, which are also the keys used by AlphaEdit, so GPT-2 tests the claim at its weakest point. The architectures on which the derivation gives keys that differ from the inputs of one layer are measured on small random models alone.

## 7. Questions for phases 2 to 4

Phase 2, generalising the factored solver across architectures:

1. A pullback rule for `Linear` with a bias, for `Einops` with the slot at any operand, and for a convolution written as a window `View`.
2. A pullback through a repeated block, for the recurrences of `linear_attention/`, where the slot is read once per iteration and the key at a later iteration depends on the slot through the running state.
3. The downstream factor of experiment 7 written from its structure, such as the attention matrix tensored with a block of `W^{O}`, in place of the dense matrix `M`.
4. A derivative rule for `LayerNorm` and `Normalize` in `para/registries/derivative.py`, so that `J` comes from the pyncd backward pass.
5. Whether the step of section 4 runs on the GPT-2 expression of experiment 9 through `compiler_passes` with every `c_proj` as a candidate.
6. A degree pass in the model inputs, so that a key affine in the input on a linear domain gives a domain guarantee without being the input itself.

Phase 3, multi-slot synthesis and the specification algebra:

1. A solver for `CONVEX_IN_SLOTS`, where a margin or a probability bound on outputs affine in the slots is a convex program.
2. The parallel composition of section 5.5 for jointly affine slots, and a solver for the multilinear class, such as `{W^{V}, W^{O}}`.
3. Conjunction and disjunction of specifications as composition of relations, and whether a margin specification fixes the competitor problem of experiment 10.
4. A canonical representative of each symmetry orbit, so that the least-norm objective names one problem.
5. An image or range rule per operator, which would decide reachability such as the bound through `ln_f`.

Phase 4, tuned baselines:

1. Fine-tuning with a cross-entropy edit loss and a tuned schedule, on the tasks of experiments 8 to 10.
2. LSQR with the structured factor as a preconditioner, from follow-up 2 of [[2026-12-02 Constrained Edits without the Jacobian]].
3. MEMIT and AlphaEdit run by their own code on the GPT-2 tasks, with the same protected sets.

## Specifications and multi-slot synthesis in phase 3

Claude Opus 5.5, effort 10. The session is logged in [[2026-12-02 Inverse Compiler Specifications and Synthesis]]. `weight_space/validate_inverse_compiler_synthesis.py` checks every claim of this section on small models in float64.

### The specification algebra as rows on the outputs

Write `z` for the outputs of the model at every evaluation point of a specification, stacked into one vector, and `Δz` for their change. Every requirement kind is turned into rows of the form `Σ c·Δz[k] = b` or `Σ c·Δz[k] ≥ b`. The rule of each kind is registered in `weight_space/inverse_compiler/registries/requirement_forms.py`, and `output_constraint_rows.ConstraintRows` holds the rows. Each block of rows carries the implication that relates it to the requirement. An affine requirement gives rows equivalent to it. A convex requirement gives tangent cuts. The feasible set of a convex requirement lies inside each of its tangent cuts, so the cuts are necessary for it.

| kind | feasible set in `z` | linearisation | form | solver class when the outputs are jointly affine |
|---|---|---|---|---|
| exact output | `z_p = t_p` at each point | the same equality on `Δz` | affine equality | least-norm linear system |
| partial output | `z_p[S] = t_p` on the selected entries `S` | the equality on the selected entries | affine equality | least-norm linear system |
| margin | `z_p[a] - z_p[b] ≥ m` for each competitor `b` | `Δz_p[a] - Δz_p[b] ≥ m - (z_p[a] - z_p[b])` | affine inequality | strictly convex quadratic program |
| probability | `log Σ exp z_p - z_p[a] ≤ -log q` | the tangent cut of that convex function | convex inequality | convex program by cutting planes |
| KL divergence | `Σ p log p - p·z_p + log Σ exp z_p ≤ ε` | the tangent cut | convex inequality | convex program by cutting planes |
| equivariance | `z(g·x) = ρ(g) z(x)` | the same equality on `Δz`, with terms at two points in one row | affine equality | least-norm linear system |
| preservation on samples | `Δz_p = 0` at each protected point | itself | affine equality | least-norm linear system |
| preservation on a domain | `Δz = 0` at every point of a linear domain | key orthogonality, or rows at seeded witness points of the domain | domain affine equality | key-orthogonal projection |

The matrix `ρ(g)` of an equivariance is read by applying the output action to the basis vectors. The witness rows of a domain are necessary for the domain requirement, because they sample it.

The conjunction of requirements is the union of their rows. Its form is the most general form among them, and its solver class follows from that form and from whether the outputs are jointly affine in the decision slots. Every class becomes local sequential quadratic programming when the outputs are nonlinear in the slots, and no solver is implemented for that class, so the compiler refuses it with no claim. The implication of a conjunction is computed by `output_constraint_rows.conjunction_implication`. Two equivalent blocks give an equivalent conjunction. An equivalent block beside a sufficient one gives a sufficient conjunction, and an equivalent block beside a necessary one gives a necessary conjunction. A sufficient block beside a necessary one gives no inclusion. A first-order block makes the conjunction first-order.

### Solving the rows of every slot at once

`least_norm_programs` represents each decision slot by a map from its change to `Δz` and the adjoint of that map. The map is the dense Jacobian read by torch, or the key tensored with the identity where the slot's `Linear` writes the output. The least-norm change of all the slots under rows `C Δz (=, ≥) b` has the dual problem of maximising `bᵀy - ½ yᵀ C M Cᵀ y` with `y ≥ 0` on the inequality rows, where `M = Σ_s J_s Π_s J_sᵀ` sums the dual normal matrices of the slots and `Π_s` projects slot `s` off its protected keys. The sum is the parallel composition proposed in section 5.5. The program solves the dual by the active-set method of Lawson and Hanson, adds the 200 most violated rows to its working set in each round, and stops when no row is violated. A working set that has no solution is a subset of the rows, so its infeasibility proves the infeasibility of all of them. The convex kinds are solved by Kelley's cutting planes with the quadratic objective. The cuts are aggregated by their multipliers in each round, as a bundle method aggregates them, because cuts that are close to parallel made the active set stall.

Preservation on samples is written in one of two ways. `ProtectionStrategy.OUTPUT_ROWS` writes it as rows on the outputs, jointly over the slots, and the rows are equivalent to it when the outputs are jointly affine. `ProtectionStrategy.KEY_ORTHOGONAL` projects each slot off its own protected keys. Key orthogonality is equivalent to preservation for one slot that writes the output, and sufficient for several slots, because the protected outputs can also be kept by changes of two slots that cancel. The compiler chooses key orthogonality for a single slot that writes the output, where it needs one row per key in place of one per protected output, and joint rows otherwise.

### The vocabulary model, a small counterpart of experiment 10

The vocabulary network is `x ↦ ReLU(x W1) W2` with 200 outputs, and its protected inputs leave four of the 32 hidden directions free, so an edit at `W2` acts through a small part of the key space as the edit at `lm_head` of experiment 10 did. The edit raises one token at five prompts. The three specifications are the whole target logits, a margin of 2 between the target and every other token, and a lower bound on the target probability equal to the smallest probability the whole target gives it.

| specification | solver class | ‖ΔW2‖ | protected drift | held-out KL | rows |
|---|---|---|---|---|---|
| whole target logits | least-norm linear system | 12.239 | 4.7e-13 | 1.3e-1 | every output |
| margin 2 over every token | strictly convex quadratic program | 10.173 | 3.4e-13 | 6.8e-2 | 19 active, 200 in the working set of 597 |
| probability at the whole target's value | cutting planes | 8.745 | 3.3e-13 | 5.1e-2 | 3 active cuts |

The margin rows are derived from the specification over the whole vocabulary, and no watched set is chosen by hand. The working set of the active-set method plays the part of the watched set of experiment 10. The result on GPT-2 small is in the next subsection.

### GPT-2 small

`weight_space/experiment_inverse_compiler_specifications.py` runs the five factual edits of experiment 10 on GPT-2 small with 100 protected sentences, which give 985 protected positions. Each edit at `lm_head` is compiled by `compiler_passes` from the expression of one `Linear` whose input is the key of `lm_head`. The compiler writes the preservation as key orthogonality, because the slot writes the output. The metric columns are those of experiment 10.

| method | edit top-1 | p(target) | paraphrase top-1 | held-out mean KL | ‖ΔW‖ | rows |
|---|---|---|---|---|---|---|
| `lm_head` alone, the whole target logits | 5/5 | 0.424 | 14/15 | 3.1e-4 | 7.622 | every logit |
| `lm_head` alone, a margin of 2 over every token | 5/5 | 0.205 | 14/15 | 2.2e-4 | 5.379 | 210 of 251280 in the working set, 26 active |
| `lm_head` alone, the target probability at least 0.135 | 2/5 | 0.135 | 6/15 | 3.5e-4 | 3.970 | 6 cuts, 5 active |
| `c_proj` 11 with experiment 10's 31 watched tokens | 5/5 | 0.370 | 15/15 | 3.5e-4 | 8.762 | 31 per prompt, chosen by hand |
| that step, then `lm_head` under the whole target logits | 5/5 | 0.424 | 14/15 | 1.7e-3 | 8.762 and 112.781 | every logit |
| that step, then `lm_head` under the margin | 5/5 | 0.370 | 15/15 | 3.5e-4 | 8.762 and 0.000 | 4 of 251280, 4 active |
| that step, then `lm_head` under the probability bound | 5/5 | 0.371 | 14/15 | 3.5e-4 | 8.762 and 0.015 | 2 cuts, 1 active |
| `c_proj` 11 alone, margin rows derived over the whole vocabulary | 5/5 | 0.239 | 14/15 | 5.6e-4 | 7.446 | 32 or 33 competitors per prompt in the working set, 11 active |

The protected drift at the edited slots was at most 4.5e-10 in every row, and the float64 protected logit drift at most 4.7e-6. The whole-target correction reproduces the failure of experiment 10, with a change of norm 112.8 at `lm_head`. The correction derived from the margin over all 50257 tokens finds 4 violated rows and needs a change of norm below 5e-4. The step of experiment 10 had therefore already met the margin almost everywhere, and the change of norm 112.8 came from fitting logits that the specification does not constrain. The probability bound at the whole target's smallest probability is weaker than the top-1 requirement, so it reaches the target on 2 of 5 edits. The margin is the specification that states the top-1 requirement.

The last row derives the upstream step from the margin. It is a sequential quadratic program written in the experiment script, because the compiler has no solver for outputs nonlinear in the slot. At each iteration the competitors that violate the margin join a working set, and the step solves the active-set program on the linearised margins of that set. Two iterations brought the largest violation over the whole vocabulary from 7.69 to 7.6e-6, with a change of norm 7.446 against 8.762 for the watched set chosen by hand. No watched set was supplied. The run took 320 s and its peak resident memory was 3.0 GB. The correction run peaked at 4.1 GB, a little above the limit of 4 GB set for this session.

### Multi-slot synthesis

The problems below are checked by the validator. Single-slot, sequential and hand-written solutions are compared with the compiled one in each.

| problem | recognised as | strategy | residual | drift | ‖Δθ‖ | comparison |
|---|---|---|---|---|---|---|
| joint edit of `x WS + ReLU(x W1) W2` | jointly affine in `{WS, W2}` | joint output rows, summed dual normals | 2.8e-13 | 4.5e-13 | 6.374 | `WS` alone and `W2` alone refused with proofs; per-slot key orthogonality refused as sufficient, not a proof; differs from the stacked closed form written by hand by 3.7e-13 |
| two edits of `W2` in sequence | two closed forms at one affine output slot | the interference of experiment 2 predicted, then the conjunction compiled | 2.7e-15 | 5.6e-15 | 3.029 | the second edit run alone leaves a residual of 1.34 on the first, predicted to 5.1e-15; the second edit written by hand to protect the first has the same ‖Δθ‖ |
| the least-norm edit of `W2` across a ReLU scaling orbit | positive scaling generators of `W1`, `W2` | the balanced gauge | not printed | not printed | not printed | plain least norm differs by 2.88 at held-out inputs across the orbit; the gauge differs by 6.7e-15 over a scaling and a permutation, and equals the balancing by hand |
| the chain `x W1 W2` | multilinear, a product slot `M = W1 W2` | least norm in `M`, factored back | 4.9e-15 | 1.7e-14 | 4.450 | ‖ΔM‖ by hand 6.356, the product agrees to 2.4e-15; `W1` alone solved with the same ‖Δθ‖; `W2` alone refused with a proof; a random teacher has ‖Δθ‖ 5.369 |

The balanced gauge rescales each positive-scaling generator to the point of its orbit where the squared norms on the two sides are equal, `s⁴ = Σ‖input side‖² / Σ‖output side‖²`, solves there, and carries the change back by the inverse scale. The edited function is then the same at every point of the orbit, and the least-norm objective in the gauge is a symmetry-invariant weighted norm. The scaling directions change no output, to 2.2e-16, and the step has no component along them, to 1.4e-17. Permutations need no gauge, because the norm is invariant under them.

The product slot is a change of variables. The problem in `M` drops the rank constraint `rank M ≤ r` for the hidden size `r`, so it is necessary for the problem in `(W1, W2)`, and equivalent when the least-norm `M` has rank at most `r`. `multi_slot_synthesis.factored_product` factors the change by keeping the second factor, keeping the first, or by aligned singular vectors.

### Refusals and their implications

| case | ground | implication | proof |
|---|---|---|---|
| the two-branch network with both slots over-protected | output rows infeasible | equivalent | yes |
| vocabulary margin with protected keys spanning the key space | output rows infeasible | equivalent | yes |
| vocabulary probability with protected keys spanning | output rows infeasible | necessary, through the cuts | yes |
| the chain with protected inputs spanning | output rows infeasible | necessary, through the rank relaxation | yes |
| the chain whose least-norm product exceeds the hidden rank | product rank exceeded | none | no, and a teacher meets every requirement with ‖Δθ‖ 10.744 |
| a margin on outputs nonlinear in `W1` | no solver for the problem class | none | no |

### Which guarantees compose

Preservation composes sequentially and in parallel. Section 5.5 gives the sequential argument, and the parallel one follows because the joint rows hold every protected output.

Reaching the target and least norm compose in parallel for slots on which the outputs are jointly affine, through the sum of the dual normal matrices. Neither composes sequentially. For two closed-form edits of one affine output slot the interference is predicted exactly from the specifications alone, and `program_composition.compose_in_sequence` compiles the conjunction in place of the second edit when the prediction is nonzero.

Per-slot key orthogonality composed in parallel is sufficient for preservation, and joint rows are equivalent to it. A refusal under per-slot key orthogonality is therefore not a proof, and the validator has a case where it is refused and the joint rows succeed.

Cuts and witness rows are necessary, so an infeasible solve with them is a proof and a feasible solve is checked by running the model. Disjunction is not implemented. It would need a union of feasible sets, which is nonconvex, and a branch for each disjunct.

## See also

- [[weight-space-programming]]: the survey and the ten experiments
- [[2026-12-02 Inverse Compiler Audit and Formalism]]: the session log
- [[Backpropagation]]: `grab_parameters` and the derivative registry
- [[Invariants]]: reading a `Broadcasted` by position
- [[2026-12-03 Inverse Compiler Baselines and Ablations]]: the baselines and ablations of phase 4

## 8. Phase 2: operator rules and architectures

Phase 2 answered items 1 to 5 of the phase 2 list in section 7. The session log is [[2026-12-02 Inverse Compiler Rules and Architectures]].

### 8.1 The rules and their implications

Each rule of `registries/preservation_pullback.py` receives the operation that reads a slot, the operand position of the slot and the degree of every operand in that slot. It returns a `KeyOrthogonality`, which names the operands the key is formed from, the positions of the slot contracted against the key and the positions of the slot that pass to the result. The derivative of the result in the slot is then `K ⊗ I`, with the slot arranged as a matrix whose rows are the contracted positions. `registries/slot_derivative_structure.py` computes `K` from the operands read at one input.

| operator and position | key | implication of key orthogonality | refused when |
|---|---|---|---|
| `Linear` weight | the data operand | sufficient | the data operand is the slot itself, is an index, or there are several; the weight is broadcast |
| `Linear` bias | one at every row | sufficient | as for the weight |
| `Linear` with no data operand | none: a parameter array | the pullback passes to the readers of its result | |
| `Einops`, slot at any operand | every other operand, read through its reindexing | sufficient | another operand is the slot itself; the slot is read through a reindexing that is no selection of degree positions; one degree position is read at two positions of the slot |
| `AdditionOp` summand | one at every row | sufficient | another summand is the slot itself; the slot has a target position |
| any other operator | | | always, with no implication |

An `Einops` position of the slot is free, and passes to the result, when it is tiled and no other operand reads its degree position. Every other position is contracted against the key. A diagonal of a gain, `x[i_m] γ[i_m]`, is therefore a contraction against `x` at the matched position, and a convolution weight read against a window `View` is a contraction against the window, since `degree_positions_read` counts every degree position read by a row of the reindexing with a stride other than zero. A slot read by several operations, tied weights, has one layout shared by all readers, and its key rows are stacked. A slot read inside a loop block has one reader whose key rows are stacked over the iterations. A refusal from a missing rule carries no implication.

Every rule is sufficient and none is equivalent. The restriction is equivalent only when the reader writes the output and the slot is affine there, which `compiler_passes.FeasibilityPass` reads off the structure.

A slot whose key it reaches, the recurrent weight of an Elman loop or a weight applied twice in sequence, is accepted with the implication sufficient, and `KeyOrthogonality.key_reaches_slot` records it. The rule needs the keys computed with the unedited weights at every protected input and at every occurrence of the read, and it needs each key computed before the read that uses it. The argument is an induction over the order of the reads. The first read of the slot at a protected input sees a key computed before any read, so a change orthogonal to that key leaves its result unchanged. Every later key is then computed from unchanged values, so it equals its unedited value, and the change is orthogonal to it as well. A read whose other operand is the slot itself, `W W`, has no key computed before it, and `slot_reading.reader_refused_at_own_operand` refuses it with no implication.

The induction gives sufficiency alone. It gives no first-order equivalence, because a change that is not orthogonal to the keys can still keep the outputs, for example where a later operation discards the changed values. It says nothing about which edits are reachable inside the restricted subspace. A refusal of such a slot because its edit keys lie in the protected span is therefore not a proof, and the validator has a case where the recurrent read-out `Wout`, whose key does not reach it, is refused with a proof and the recurrent weight `Wrec` with the same protected keys of rank 6 of 6 is refused with no proof. The validator measured that a change orthogonal to the unedited keys keeps the protected outputs to 2.2e-16 for `Wrec` and 3.3e-16 for the weight applied twice.

The protected keys do not change under an admissible change, so the subspace orthogonal to them is fixed for the whole solve. The edit keys do change. `factored_slot_step.general_gauss_newton_edit` reads the edit keys again at every iterate, through `problem_read_again`, and the derivative `J` is taken in offsets on the reader results at that iterate. `J` therefore holds every path through a later key, and `Σ_i J_i (K_i ⊗ I)` over the reads `i` is the total derivative in the slot along the chain of reads.

### 8.2 The evaluator and the step

`torch_compile` maps a `View` to an identity or a broadcast, fails on a strided window and binds no loop counter. `algebra/expression_evaluation.py` extends the evaluator of `notebooks/caching/mamba/evaluate_numerically.py` with a grabbed `Linear` and with offsets added to the result of chosen operations. `J` is the derivative of the watched outputs in those offsets, so no cut of the expression is compiled, and it is formed by batched reverse passes. No derivative rule for `LayerNorm` or `Normalize` was needed, because the step differentiates the evaluated expression with torch, as experiments 9 and 10 did. The derivative registry in `para/` was not changed.

The general step on the feed-forward `W1` equals the phase-1 step to 8.4e-10.

### 8.3 The bottleneck of experiment 7

The structured solver of experiment 7 formed a dense downstream matrix `M` of side `18 m` for `W^{V}`. The dual step forms `J (Ũ Ũᵀ ⊗ I) Jᵀ`, whose side is the number of watched outputs, 6 m here, and never forms `M`. The times below come from one run of `weight_space/experiment_inverse_compiler_architectures.py bottleneck` on a machine whose four cores were shared with other jobs, so only the ratios within a row group are meaningful. Experiment 7's absolute times were 5 to 30 times smaller.

| `W^{V}` | structured | LSQR | dual | dual iterations | change norm, structured and dual |
|---|---|---|---|---|---|
| orthogonal, m=48 | 18.3 s | 25.7 s | 1.9 s | 2 | 6.730 and 6.730 |
| orthogonal, m=128 | 45.1 s | 125.7 s | 4.9 s | 2 | 7.376 and 7.376 |
| orthogonal, m=256 | 92.1 s | 201.2 s | 5.7 s | 2 | 3.947 and 3.947 |
| orthogonal, m=512 | 266.2 s | 334.7 s | 56.1 s | 3 | 66.536 and 66.536 |
| Gaussian, m=48 | 11.6 s | not run | 2.2 s | 4 | 90.630 and 90.630 |
| Gaussian, m=128 | 32.4 s | not run | 6.1 s | 4 | 73.414 and 73.414 |
| Gaussian, m=256 | 104.1 s | not run | 38.6 s | 6 | 131.553 and 131.553 |
| Gaussian, m=512 | 359.3 s | not run | 369.2 s, residual 5.6e-3 | 15, the limit | 1521.3 and 1214.6 |

Every solved row met the edit to 1e-9 or better and kept the protected outputs to 2e-13 or better. The dual change equals the structured change in norm wherever the dual converged, so the key-orthogonal restriction loses nothing on `W^{V}`. The Gaussian case at m=512 has a least-norm change of norm 1521. The damped dual iteration stopped at its limit of fifteen iterations with a residual of 5.6e-3, so the bottleneck is removed for the well-conditioned problems and not for that one.

| `W1`, target shift 0.1 | structured | LSQR | dual | change norm: least norm, dual |
|---|---|---|---|---|
| m=48 f=192 | 204.3 s | 31.8 s | 1.6 s | 0.562, 0.784 |
| m=64 f=256 | 477.7 s | 62.2 s | 2.4 s | 0.762, 1.110 |

The dual is 20 to 26 times faster than LSQR on `W1`, because its normal matrix has one row per watched output. Its change is 40 to 46 percent larger, because the structured and LSQR solvers keep the protected outputs as first-order equality rows over every direction of `W1`, and the dual removes every direction of the protected keys. The dual keeps the protected outputs to every order, 1.6e-15 and 1.8e-15, where the other two keep them to 3e-15 and 3e-14 at a ReLU pattern that the edit does not change. With a target shift of 1.0 at m=48, LSQR stopped in its first step at a relative residual of 0.064 after 3000 iterations, and the dual stopped at its limit of fifteen iterations with an edit residual of 0.28 and a drift of 8.3e-15. Experiment 7 found that this target needs a hidden unit that is inactive at an edit input to switch on, which no Gauss–Newton step reaches.

### 8.4 Solver selection

`algebra/solver_selection.py` registers a cost and memory estimate for three solvers: the closed form when the reader writes the output, the dual with a factorised normal matrix, and the dual by conjugate gradients on matrix-free products with `J`. `select_slot_solver(SolverSizing)` returns the cheapest estimate within a memory budget, 2 GiB by default, with the condition number of the Gram matrix of the projected edit keys over the span the solve uses. A program built on a condition above 1e10 carries a limit saying so.

The condition over the used span, `key_gram_condition_on_used_span`, is the squared ratio of the largest to the smallest singular value of the projected edit keys among those above `USED_SINGULAR_VALUE_RELATIVE_TOLERANCE` times the largest singular value of the unprojected edit keys. The tolerance equals `solver_plan.FEASIBILITY_RELATIVE_TOLERANCE`, 1e-6, the cut that `projected_least_norm_solution` applies to the same keys, so the condition describes the directions the solve inverts. Rows that projection sends to zero or into the protected span are left out. The validator has keys with exact zero rows and rows in the protected span whose condition over every value is 3.1e62 and over the used span 4.5. The recurrent `Wrec` has one edit key row of exact zeros, the state before the first token, and a condition of 8.2. Keys whose two used singular values differ by a factor of 10^5.5 give 1.0e11 and are flagged.

### 8.5 The architectures

`processing/compiler_passes.py` runs the seven passes of section 3 with the new rules, on the evaluator, for phases 1 to 3 alike. Section 9 describes the single pipeline. The intervention heuristic, `candidate_order`, is the only function that ranks slots, and it holds no operator rule. `weight_space/validate_inverse_compiler_architectures.py` checks the following on small random models, each with a teacher change orthogonal to the protected keys so that an exact solution is known to exist.

| architecture | decision slots | class | result | edit residual | drift |
|---|---|---|---|---|---|
| feed-forward | `W1`, `W2` | staged | closed form at `W2` | 4.4e-16 | 6.7e-16 |
| feed-forward, keys spanning | `W2` | | refused, equivalent, a proof | | |
| residual network | `W1`, `W3` | staged | dual at `W1` | 4.4e-16 | 4.4e-16 |
| residual network | output bias | | refused, equivalent, a proof | | |
| residual network | weight of a biased read-out `W5` | linear | closed form | 4.4e-16 | 4.4e-16 |
| residual network | `W5` and its bias `b5` | linear | least norm by output rows | 4.4e-16 | 8.9e-16 |
| `ReLU(x P) W_out` | `P`, read by an `Einops` | staged | dual | 4.4e-12 | 8.9e-16 |
| softmax attention | `W^{V}` | linear | least norm by output rows | 9.4e-15 | 5.3e-15 |
| softmax attention | `W^{Q}` | staged | dual | 1.0e-14 | 1.3e-15 |
| linear attention, loop block | `WK` | linear | least norm by output rows, through the loop | 4.8e-14 | 6.4e-14 |
| linear attention, loop block | `WO` | linear | closed form | 1.8e-15 | 2.7e-15 |
| convolution through a window `View` | `W1`, `W2` | staged | closed form at `W2` | 8.9e-16 | 1.1e-15 |
| Elman loop | input weight | staged | dual, read in every iteration | 6.7e-16 | 4.4e-16 |
| Elman loop | recurrent weight | staged | dual, key reached through the state | 6.7e-16 | 0.0 |
| tied weight read twice at one key | `T` | staged | dual | 1.8e-15 | 8.9e-16 |
| weight applied twice in sequence | `T` | staged | dual | 4.4e-16 | 3.5e-17 |
| GPT-2 block at small sizes | feed-forward `c_proj`, biased | staged | dual through `ln_f` | 5.6e-10 | 1.9e-16 |
| GPT-2 block at small sizes | `ln_f` gain | linear | refused by output rows, equivalent, a proof | | |
| gated convolution into linear attention with a residual | convolution weight | staged | dual | 6.4e-11 | 2.8e-16 |
| the same | gate and value weights | staged | dual at the gate | 8.9e-12 | 1.3e-14 |

The gated convolution feeding linear attention was composed after the rules of `Linear` and `Einops` were written, and it was solved with no rule written or changed for it. It still solves through the single pipeline of section 9.

The final gain `γ^{lnf}` writes the output affinely, so the pipeline of section 9 sends it to the program of output rows, whose infeasible rows are a proof under the implication equivalent. The least-squares solution of those rows misses the targets by a relative 0.90. The phase 2 pipeline had refused it by key orthogonality with no proof. The probability bound on the linear attention read-out `WO`, whose protected keys span its key space, is refused by the cutting planes with the implication necessary, which is a proof, and the bound is 1.0e-9 at the zero change.

On GPT-2 small at the last block with `ln_f` and the unembedding, five factual edits each asked the target logit at the last position to exceed the present largest logit by 2 and the 30 highest competitors to keep their values. Twenty protected sentences were kept. The candidates were both `c_proj` weights, `c_fc`, `lm_head` and the feed-forward `c_proj` bias, and the passes chose a dual step at the attention `c_proj` followed by a closed-form correction at `lm_head`. It met the edit to 7.1e-14 and kept the protected logits to 3.6e-13 in float64, with a change of norm 17.1, in 1848 s on the shared machine. With the feed-forward `c_proj` alone the dual met the edit to 1.6e-13 and kept the protected logits to 1.1e-13, with a change of norm 7.5, in 651 s. The runs with `c_proj^{attn}`, `c_fc`, `lm_head` and the bias alone were stopped by the 3000 s limit of the script before they printed. A run of the passes on GPT-2 at these sizes costs about ten minutes per decision set on that machine. Most of the time goes to the full-vocabulary output at every protected sentence, computed once for the keys and again for the verification.

The key Gram condition reported for GPT-2 was 1e33, because the projected edit keys at positions before the last lie almost entirely in the protected span, and the condition was taken over every singular value. Section 8.4 now takes the condition over the used span. GPT-2 was not run again after that change, so the value it reports there is not measured.

## 9. One pipeline for phases 1 to 3

Phase 1 and phase 3 ran in `processing/compiler_passes.py` on the slot finder of phase 1, which accepted a weight at operand 0 of a `Linear` with no bias. Phase 2 ran the same passes in `processing/architecture_independent_passes.py` on the evaluator and the pullback registry. On 2026-12-03 the two were made one. `compiler_passes.compile_inverse_problem` is the one entry point, and `classify_problem` runs its structural passes alone. The session log is [[2026-12-03 Unifying the Inverse Compiler Passes]].

Every pass reads the expression through `expression_evaluation.EvaluatedModel` and every slot through `slot_reading.slot_reading`. A slot with a pullback rule at every read goes through `factored_slot_step.general_slot_problem`, `general_gauss_newton_edit` and `solver_selection.select_slot_solver`. The programs of phase 3 run on the same model. The output-constraint rows, the summed dual normals of a joint edit, the quadratic program, the cutting planes, the product slot, the balanced gauge and `program_composition.compose_in_sequence` read their keys and their dense Jacobians through the evaluator. `specification_programs.decision_slot_maps` builds a slot map of the form `K ⊗ I` from the stacked key rows where the reader writes the output through a `Linear`, and a dense map in matrix coordinates otherwise, so a slot read by an `Einops` or inside a loop block enters the programs of rows too.

`select_solution` tries the programs in order: the product slot of a multilinear chain of two slots, the program of output rows when the outputs are affine or a requirement is a margin or a probability, a refusal for a class with no solver, the closed form at a slot that writes the output, and the staged key-orthogonal step. The phase 1 step on the one-`Linear` slot, `factored_slot_problem` and `gauss_newton_slot_edit`, was removed. The general step equals the primal step of `solver_plan` on the feed-forward `W1` with the values of phase 1 in `weight_space/validate_inverse_compiler.py`.

## 10. Phase 4: baselines and ablations

`weight_space/experiment_inverse_compiler_baselines.py` runs the baselines and the ablations on GPT-2 small, one part at a time, and appends every result to a JSONL file. `weight_space/inverse_compiler/algebra/compiler_ablations.py` holds the ablations on the small-model suite of section 8.5, and `weight_space/validate_inverse_compiler_ablations.py` checks the claims of the ablations that hold by the structure of the models. The session log is [[2026-12-03 Inverse Compiler Baselines and Ablations]].

The GPT-2 task is the task of [[2026-12-02 Tuned Fine-Tuning Baselines for GPT-2 Edits]]. Five edits of GPT-2 small are made at once, 150 protected sentences hold 1446 positions, and an edit is met when its target leads every other token at the edit prompt by the margin to within 0.01. Each method was run over a grid of configurations. The configuration reported is the one that meets every edit and has the smallest sum of the protected and the held-out divergence on the validation split. The tables give its divergence on the test split. "prot KL" is the mean KL divergence of the next-token distribution over the protected test positions, "max Δz" is the largest change of a protected logit, and "s" is the wall time of the method on four cores.

### 10.1 The baselines on GPT-2 small at margins 2 and 6

"para" counts the paraphrases of the edit prompts, three per edit, at which the target is the most likely token.

| method at margin 2 | configuration | met | para | max Δz | prot KL | held KL | ‖Δθ‖ | s |
|---|---|---|---|---|---|---|---|---|
| least-norm margin programs at `c_proj 6` | none | 5/5 | 6/15 | 1.2e-4 | 2.3e-11 | 5.9e-5 | 2.16 | 110 |
| least-norm margin programs at `c_proj 11` | none | 5/5 | 14/15 | 7.6e-5 | 1.5e-11 | 5.1e-4 | 7.98 | 10 |
| margin programs at `c_proj 6`, minimising each step | none | 5/5 | 14/15 | 2.3e-4 | 2.3e-11 | 1.8e-4 | 4.43 | 27 |
| margin programs at `c_proj 11`, minimising each step | none | 5/5 | 14/15 | 7.6e-5 | 1.5e-11 | 5.3e-4 | 8.13 | 11 |
| projected Gauss–Newton at `c_proj 6`, raised targets, 21 calibration rounds (phase 3) | none | 5/5 | 13/15 | 1.1e-4 | 2.3e-11 | 1.3e-4 | 5.90 | 102 |
| projected Gauss–Newton at `c_proj 11`, raised targets, 3 calibration rounds (phase 3) | none | 5/5 | 15/15 | 6.1e-5 | 1.5e-11 | 3.3e-4 | 9.57 | 8 |
| projected gradient at `c_proj 6` with the derived keys | lr 3e-4 | 5/5 | 14/15 | 1.2e-4 | 2.3e-11 | 1.6e-4 | 6.56 | 11 |
| KL penalty at `c_proj 6` | lr 3e-4, λ 1e4 | 5/5 | 14/15 | 12 | 2.1e-5 | 3.0e-4 | 3.12 | 178 |
| KL penalty at `c_proj 11` and `lm_head` | lr 3e-4, λ 1e5 | 5/5 | 14/15 | 1.4 | 1.7e-6 | 3.2e-4 | 2.95 | 290 |
| increasing penalty at `c_proj 6` (2026-12-02) | lr 1e-3, initial λ 1 | 5/5 | 15/15 | 8.4 | 2.8e-5 | 2.2e-3 | 10.13 | 538 |
| augmented Lagrangian at `c_proj 6` | lr 3e-4, weighted log-probability constraint | 5/5 | 13/15 | 3.1 | 9.8e-5 | 8.4e-4 | 5.46 | 922 |
| ROME at `c_proj 6` | paper defaults | 4/5 | 12/15 | 8.3 | 4.8e-4 | 8.0e-4 | 14.00 | 501 |
| ROME at `c_proj 4` | paper defaults | 4/5 | 12/15 | 8.1 | 4.5e-4 | 1.3e-4 | 44.61 | 541 |
| MEMIT at `c_proj 3` to `c_proj 6` | λ 1500 | 5/5 | 15/15 | 5.2 | 3.3e-4 | 3.4e-4 | 14.31 | 114 |
| the compiler at `lm_head`, margin | none | refused, with a proof | | | | | | 39 |
| closed form at `lm_head` with no feasibility test | none | 1/5 | 3/15 | 4.8e15 | 3.2e15 | 3.5e15 | 1.4e14 | 7 |

At margin 6 the selected configuration of each method ran again. The compiler at `lm_head` was not run, because the feasible set at margin 6 lies inside the feasible set at margin 2, which the compiler proved empty.

| method at margin 6 | configuration | met | para | max Δz | prot KL | held KL | ‖Δθ‖ | s |
|---|---|---|---|---|---|---|---|---|
| least-norm margin programs at `c_proj 6` | none | 5/5 | 8/15 | 1.5e-4 | 2.3e-11 | 7.4e-5 | 2.68 | 473 |
| least-norm margin programs at `c_proj 11` | none | 5/5 | 15/15 | 7.6e-5 | 1.5e-11 | 1.7e-3 | 15.23 | 12 |
| margin programs at `c_proj 6`, minimising each step | none | 5/5 | 14/15 | 1.1e-4 | 2.4e-11 | 5.8e-3 | 25.58 | 37 |
| margin programs at `c_proj 11`, minimising each step | none | 5/5 | 15/15 | 9.2e-5 | 1.5e-11 | 2.1e-3 | 16.04 | 12 |
| projected Gauss–Newton at `c_proj 6`, raised targets, 63 calibration rounds (phase 3) | none | 5/5 | 13/15 | 1.6e-4 | 2.3e-11 | 4.0e-4 | 8.26 | 566 |
| projected Gauss–Newton at `c_proj 11`, raised targets, 7 calibration rounds (phase 3) | none | 5/5 | 15/15 | 6.1e-5 | 1.5e-11 | 1.7e-3 | 25.48 | 19 |
| projected gradient at `c_proj 6` with the derived keys | lr 3e-4 | 5/5 | 14/15 | 1.1e-4 | 2.3e-11 | 3.1e-4 | 8.78 | 15 |
| KL penalty at `c_proj 6` | lr 3e-4, λ 1e4 | 5/5 | 15/15 | 14 | 5.8e-5 | 6.4e-4 | 4.55 | 191 |
| KL penalty at `c_proj 11` and `lm_head` | lr 3e-4, λ 1e5 | 5/5 | 15/15 | 1.4 | 5.7e-6 | 1.2e-3 | 4.29 | 536 |
| augmented Lagrangian at `c_proj 6` | lr 3e-4, weighted log-probability constraint | 5/5 | 14/15 | 3.2 | 1.2e-4 | 1.3e-3 | 6.71 | 783 |
| ROME at `c_proj 6` | paper defaults | 3/5 | 11/15 | 4.5 | 6.2e-4 | 7.3e-4 | 15.41 | 1218 |
| MEMIT at `c_proj 3` to `c_proj 6` | λ 1500 | 4/5 | 15/15 | 10 | 5.8e-4 | 4.8e-4 | 20.44 | 732 |
| closed form at `lm_head` with no feasibility test | none | 1/5 | 3/15 | 7.3e15 | 4.9e15 | 5.3e15 | 2.3e14 | 7 |

The KL penalty was extended to λ of 1e3, 1e4 and 1e5 at a learning rate of 3e-4, at most 300 steps, stopping at the first step that meets the specification. A larger λ lowers the protected divergence and the change norm and needs more steps. At `c_proj 6` the divergence fell from 4.9e-4 at λ 1e3 to 2.1e-5 at λ 1e4. At λ 1e5 it fell to 6.2e-6, and one edit was left at a margin of 1.75 after 300 steps. At `c_proj 11` and `lm_head` λ 1e5 met every edit with a divergence of 1.7e-6, the smallest of any baseline, and the largest protected logit change was 1.4. No configuration of a penalty met every edit with a divergence below the tolerance of 1e-6. At margin 6 the selected penalties gave 5.8e-5 and 5.7e-6.

The augmented Lagrangian adds `Σ μ h + ρ/2 ‖h‖²` to the edit loss. The constraint `h` is either the change of every protected log-probability weighted by the square root of its probability, so that `‖h‖²` is close to twice the KL divergence, or the KL divergence at each protected position. The multipliers are updated by `μ ← μ + ρ h` every 25 steps, and ρ is multiplied by 10 when `‖h‖` has not fallen to a quarter of its previous value. Over three configurations of 300 steps, ρ grew to between 1e11 and 1e12 and the constraint norm stopped falling between 1e-2 and 1e-5. The best divergence was 9.4e-5, which is a hundred times the tolerance.

ROME and MEMIT follow the papers. `weight_space/algebra/rank_one_memory_edits.py` cites the equations and the hyperparameters, and the key covariance is the second moment of the `c_proj` input over 99,840 tokens of WikiText-103, read from the parquet files of `Salesforce/wikitext` on huggingface.co on 2026-12-03. Both methods find a value by gradient descent and stop at the first step at which the edit margin is met at the bare prompt, and calibration rounds raise the requested margin of an edit that is missed after the update. ROME edits the five facts in sequence. At margin 2 it met four of five at both layers, and the fifth was missed by 5 logits after the requested margin had been raised to 70, because the value search reached its limit of 100 steps and its clamp. At margin 6 it met three of five. MEMIT at the paper's λ of 15000 met three of five at margin 2, and at 1500 it met all five with a divergence of 3.3e-4. At margin 6 MEMIT at λ 1500 met four of five. Both methods change the protected logits by 5 to 8, because their covariance term weighs the protected sentences only as part of the text distribution.

The margin specification removes the calibration rounds of phase 3. Each margin program linearises the margins of a working set of competitors at the present change, solves a quadratic program on them with the derived key rows as the protection, and adds competitors that the step leaves violated. The programs of phase 3 minimise the norm of each step. At `c_proj 6` at margin 2 they met every edit in 27 seconds with a change of norm 4.43, where the raised targets took 102 seconds and 21 rounds and gave 5.90. At margin 6 the sum of their steps had norm 25.6, three times the 8.26 of the raised targets. The least-norm programs written in this session minimise the norm of the change so far plus the step, by raising the bounds by the margins of the change so far. At `c_proj 6` they gave the smallest change and the smallest held-out divergence of every method at both margins: norm 2.16 and divergence 5.9e-5 at margin 2, and 2.68 and 7.4e-5 at margin 6. The least-norm change met the paraphrases of the edits less often, 6 and 8 of 15 against 13 to 15 for the other projecting methods, because a margin at the bare prompt places no requirement on the paraphrases, and the least-norm change moves the outputs at other prompts as little as the constraints allow. The margin programs at `c_proj` are not run by `compile_inverse_problem`. The compiler classifies a margin on outputs nonlinear in the slot as `NONCONVEX` and refuses it with `NO_SOLVER_FOR_PROBLEM_CLASS`, so the experiment script runs the sequential quadratic programs on the compiler's keys and its factored Jacobian. At `lm_head`, where the outputs are affine in the slot, the compiler runs the margin program itself. With 150 protected sentences the protected keys of `lm_head` have rank 768 of 768, and the compiler refuses both the margin and the whole raised target with a proof. The closed form run with no feasibility test gives a change of norm 1.4e14.

### 10.2 The ablations on GPT-2 small

The protected keys of `c_proj 6` are the GELU output of block 6 at every position of every protected sentence, computed with the unedited model, 1446 rows of rank 1011. A person supplying them by hand must know that `c_proj` is read at every position, that its key is the output of the GELU of the same block, and that a position whose output is protected is a row whether or not it is the last. Two hand choices were run with projected gradient at a learning rate of 3e-4.

| keys of the projection | rows | rank | prot KL | max Δz | held KL | ‖Δθ‖ |
|---|---|---|---|---|---|---|
| derived | 1446 | 1011 | 2.3e-11 | 1.2e-4 | 1.6e-4 | 6.56 |
| the last position of each protected sentence | 150 | 150 | 9.1e-3 | 12 | 7.8e-3 | 5.82 |
| the `c_proj` input of block 5, one block early | 1446 | 1011 | 1.2e-2 | 25 | 9.3e-3 | 5.86 |

At margin 6 the derived keys gave a divergence of 2.3e-11 with a change of norm 8.78, the last positions 1.4e-2 with 7.30, and the keys of block 5 1.8e-2 with 7.30.

The structured differentiation was ablated at `c_proj 11` on the suffix of the model after block 11. The Jacobian of every protected logit in the weight has 72,671,777 rows and 2,359,296 columns, and would take 686 TB in float32, so it was not formed. One Gauss–Newton step of the dual form with the derived factor `K ⊗ I` took 8.9 seconds and reduced the watched residual from 12.95 to 3.48, with a largest protected logit change of 4.6e-5. LSQR on Jacobian-vector and vector-Jacobian products over every protected logit took 318 seconds for 100 iterations and reduced it to 12.72. LSQR preconditioned on the right by `(K Kᵀ / n + μ I)^(-1/2) ⊗ I` took 326 seconds and reduced it to 8.26.

A symmetry pass was not ablated on GPT-2. The derived symmetries of `c_proj` are permutations of the MLP hidden units and the general linear groups of the heads, which have no balanced gauge.

### 10.3 The ablations on the small-model suite

Every problem is a teacher problem in float64. A random change of the slot orthogonal to the derived protected keys, of norm 0.05, defines the target at one edit input, and the protected inputs are random. A teacher problem is therefore feasible with exact protection, and the least-norm change that keeps the protected outputs has norm at most 0.05. The structural seconds are the time of passes 1, 2, 3 and 5, and the solve seconds the time of passes 4 and 6. "Drift" is the largest change of a protected output.

| architecture, slot | class | structural s | solve s | derived keys: drift, ‖Δθ‖ | hand choice | hand keys: drift | projected gradient, hand keys: drift | explicit Jacobian: ‖Δθ‖ | LSQR iterations, plain and preconditioned |
|---|---|---|---|---|---|---|---|---|---|
| feed-forward, `W1` | staged | 0.003 | 0.011 | 2.3e-16, 0.0107 | model input | 2.3e-16 | 4.4e-16 | 0.0099 | 106, 88 |
| residual, `W3` | staged | 0.017 | 0.022 | 8.9e-16, 0.0152 | model input | 1.4e-3 | 1.7e-3 | 0.0115 | 35, 26 |
| softmax attention, `W^{Q}` | staged | 0.022 | 0.022 | 1.3e-15, 0.0328 | last token | 3.5e-2 | 1.3e-1 | 0.0320 | 1009, 909 |
| linear attention, `WK` | linear | 0.003 | 0.240 | 3.7e-15, 0.0500 | last token | 8.5e-2 | 9.6e-2 | 0.0500 | 162, 146 |
| convolution, `W1` | staged | 0.001 | 0.008 | 1.8e-15, 0.0243 | interior windows | 1.1e-2 | 3.4e-2 | 0.0197 | 9, 8 |
| Elman, `Wrec` | staged | 0.002 | 0.025 | 0, 0.0334 | last read | 7.1e-3 | 1.3e-2 | 0.0251 | 95, 71 |
| Elman, `Win` | staged | 0.002 | 0.024 | 4.4e-16, 0.0500 | last read | 1.5e-2 | 2.0e-2 | 0.0380 | 43, 37 |
| tied, `T` | staged | 0.005 | 0.012 | 8.9e-16, 0.0225 | first read | 4.4e-16 | 4.4e-16 | 0.0225 | 45, 33 |
| applied twice, `T` | staged | 0.003 | 0.006 | 1.4e-17, 0.0216 | first read | 1.8e-3 | 4.9e-3 | 0.0205 | 53, 40 |
| contracted by `Einops`, `P` | staged | 0.003 | 0.010 | 1.3e-15, 0.0053 | model input | 1.3e-15 | 4.4e-16 | 0.0044 | 31, 22 |
| transformer block, `Wcproj^{mlp}` | staged | 2.17 | 0.047 | 1.7e-16, 0.0310 | last token | 4.8e-4 | 3.2e-4 | 0.0328 | 2757, 2007 |
| gated convolution into linear attention, `Wconv` | staged | 0.150 | 0.086 | 1.7e-16, 0.0205 | last token | 2.3e-3 | 4.5e-3 | 0.0205 | 317, 277 |
| gated convolution into linear attention, `WV` | linear | 0.180 | 0.089 | 1.7e-16, 0.0500 | model input | 1.3e-2, target missed by 1.4e-3 | 1.3e-2 | 0.0500 | 42, 31 |
| residual, `{W5, b5}` | linear | | | 8.9e-16, 0.0175 | bias left out of the keys | 2.6e-3 | | | |

Each hand choice is written by a person who knows that the slot is read and misses one fact about the read. The fact missed, per architecture, is this.

- Feed-forward `W1` and the `Einops`-contracted `P` read the model input, so a person who knows that much supplies the derived keys, and nothing is lost.
- Residual `W3` reads the stream after the first block. The model input in its place lets the protected outputs drift by 1.4e-3.
- Softmax attention, linear attention, the transformer block and the gated composition read their slots at every token. Keeping the last token alone lets them drift by 5e-4 to 9e-2.
- The convolution reads a window at every position, and the edge windows read zero outside the axis. Leaving out the edge windows lets it drift by 1.1e-2.
- The Elman network reads `Win` and `Wrec` once per token, and the keys of `Wrec` are the states, which depend on `Wrec`. Keeping the last read lets it drift by 7e-3 to 1.5e-2.
- The tied weight is read twice at one key, so its first read is enough. The weight applied twice is read at the input and at `ReLU(x T)`, so its first read is not, and it drifts by 1.8e-3.
- The `WV` of the gated composition reads the gated convolution output. The model input in its place both lets the protected outputs drift and blocks part of the target.
- A biased read-out is read at the key and at one, so its keys carry a column of ones. Leaving the column out lets it drift by 2.6e-3.

Projected gradient with the derived keys kept every protected output to 4e-15. Its edit residual reached 1e-6 in 139 to 530 steps on ten slots, and stopped between 2.0e-6 and 4.6e-5 after 1500 steps on softmax attention, the transformer block and the gated convolution `Wconv`.

The explicit Jacobian of every protected output and of the edit output, solved as equations by the pseudoinverse with Gauss–Newton steps, met every problem with drift below 2e-15. Its change was smaller than the key-orthogonal change on 8 of 13 slots, equal on 4, and larger on the transformer block, where the two Gauss–Newton iterations reach different solutions. Key orthogonality is sufficient for preservation and not necessary, so the solve of every output as an equation searches a larger set. The explicit Jacobian of these models takes between 2.9 KB and 262 KB. LSQR on the same rows reached the same change in 9 to 2757 iterations and 0.06 to 127 seconds, against 0.006 to 1.0 seconds for the dual step. The preconditioner `(K Kᵀ / n + μ I)^(-1/2) ⊗ I` reduced the iterations by 10 to 30 per cent. It changes the norm minimised by LSQR, and its solution equals the key-orthogonal one on 8 of 13 slots.

The positive-scaling generators of the symmetry pass keep the function to 9e-16. Without the balanced gauge, the least-norm edit depends on the point of the orbit at which the solve starts.

| architecture, slot | scaling generators | spread of the edited output over the orbit, plain | with the balanced gauge |
|---|---|---|---|
| feed-forward, `W2` | 1 | 0.239 | 8.9e-16 |
| feed-forward, `W1` | 1 | 3.7e-3 | 7.8e-16 |
| residual, `W2` | 2 | 4.7e-2 | 2.7e-15 |
| contracted by `Einops`, `Wout` | 1 | 3.0e-2 | 8.9e-16 |
| applied twice, `T` | 0 | | |
| softmax attention, `W^{V}` | 0, general linear only | | |
| transformer block, `Wcproj^{mlp}` | 0, permutation only | | |
| Elman, `Wout` | derivation fails, `LoopBlockInModel` | | |
| convolution, `W2` | derivation fails at the strided reindexing of the window `View` | | |

Until this session the derivation gave the weight applied twice a positive-scaling generator, `T → D⁻¹ T D`. The transformation changes the output of the model, by 24 at the draw of the validator. The derivation transformed one grabbed wire of the slot and left the other grabbed wire of the same slot alone. A transformation of a grabbed wire is now passed to every grab of the same slot, through `symmetry_derivation.reach_every_read_of_slot`, and the weight applied twice has no positive-scaling generator. The other derived groups are unchanged.

Without the specification derivation, a margin requirement is written as the whole raised target, meaning every logit at its present value with the target raised by the margin above the largest other logit.

| architecture, slot | margin: ‖Δθ‖, held-out change | whole target |
|---|---|---|
| feed-forward, `W2` | 0.301, 0.54 | 0.426, 1.09 |
| residual, `W5` | 0.951, 2.91 | 1.345, 5.81 |
| linear attention, `WO` | 0.438, 2.94 | refused, with a proof |
| transformer block, `Wlmhead` | 19.15, 2.99 | refused, with a proof |
| feed-forward, `W1` | refused for want of a solver, no proof | staged step, target missed by 0.19 |

Without the feasibility pass, an infeasible problem is solved blind.

| architecture, slot, protected inputs | compiler, 0.03 to 0.06 s | closed form: ‖Δθ‖, drift | stacked least squares: edit residual, drift | dual with derived keys |
|---|---|---|---|---|
| feed-forward, `W2`, 40 | refused, with a proof | 6.6e12, 8.6e12 | 2.9e-3, 3.3e-3 | singular normal matrix |
| Elman, `Wout`, 3 | refused, with a proof | 1.0e14, 3.6e14 | 4.9e-2, 3.3e-2 | singular normal matrix |
| Elman, `Wrec`, 3 | refused, no proof | | 4.2e-4, 2.1e-3 | singular normal matrix |

### 10.4 The contribution of each pass

| pass removed | GPT-2 small | small-model suite |
|---|---|---|
| structured differentiation of the protected keys (hand keys in their place) | protected KL 9e-3 to 1.2e-2 against 2.3e-11 | drift 5e-4 to 9e-2 on 10 of 13 weight slots and on the bias column, and none on the 3 slots where the hand choice spans the derived keys |
| structured differentiation of the step (explicit Jacobian or LSQR in its place) | the Jacobian takes 686 TB, and LSQR reaches a residual of 8.26 to 12.72 in 320 s against 3.48 in 9 s | the explicit Jacobian meets every problem with a change no larger on 12 of 13 slots, and LSQR is 10 to 1000 times slower than the dual step |
| symmetry | not measured | the edited output moves by 4e-3 to 0.24 over the orbit, on the 4 slots with a scaling generator |
| specification derivation | 21 calibration rounds and a change of 5.90 against none and 2.16 with the least-norm margin programs at margin 2, and 8.26 against 2.68 at margin 6 | changes about 40 per cent larger, and two feasible margins refused as whole targets |
| feasibility | a change of norm 1.4e14 at `lm_head` | changes of norm 1e12 to 1e14, or a compromise with drift 2e-3 to 3e-2 |

### 10.5 The verdict of phase 4

The evidence supports these claims.

1. The derived protected keys are what makes exact protection possible for every method that projects. Projected gradient with the derived keys keeps the protected outputs of GPT-2 to a divergence of 2.3e-11, and with keys plausibly written by hand it keeps them to a divergence of 9e-3 at margin 2 and 1.4e-2 at margin 6. On the small-model suite the derivation matters on every slot whose key is not the model input read once: a stream after a block, a read at every token, a window with edges, a recurrent read, a second read of a weight, and a bias.
2. The feasibility pass returns a proof where a blind solve returns a change of norm 1e12 to 1e14 or a compromise that drifts. One refusal, of the Elman `Wrec`, carries no proof.
3. The margin specification, solved by the least-norm margin programs on the derived keys and the factored Jacobian, gives the smallest change and the smallest held-out divergence of every method at `c_proj 6` with exact protection: 2.16 against 5.90 for the raised targets and 6.56 for projected gradient at margin 2, and 2.68 against 8.26 and 8.78 at margin 6. It removes the calibration rounds, and it turns two whole targets refused with a proof into feasible problems on the small models.
4. The factored step makes these programs tractable on GPT-2. The explicit Jacobian of the protected logits takes 686 TB, and LSQR over them reduces the residual by 2 to 36 per cent in 100 iterations and 320 seconds, where one dual step reduces it by 73 per cent in 9 seconds.
5. No baseline met every edit with a protected divergence below 1e-6. The KL penalty at λ 1e5 reached 1.7e-6 at margin 2 and 5.7e-6 at margin 6 with a largest protected logit change of 1.4, and ROME, MEMIT and the augmented Lagrangian stayed between 9e-5 and 6e-4. ROME and MEMIT also missed edits.

The evidence does not support these claims.

1. That the compiler's programs are needed for exact protection once the keys are known. Projected gradient with the derived keys gives the same protection in 11 to 15 seconds, and on the small models a dense solve of every protected output as an equation meets the same problems with a change no larger.
2. That the compiler solves margins on outputs nonlinear in the slot. The margin programs at `c_proj` are written in the experiment script, on the compiler's keys and Jacobian.
3. That the smallest change is the best edit. The least-norm margin programs met 6 and 8 of 15 paraphrases, where projected gradient met 14.
4. That the symmetry pass contributes on GPT-2. Its gauge applies to positive scaling alone, the derivation fails on loops and windows, and it was unsound on a weight applied twice until this session.

The strong claim is that the compositional structure derives specialised solution programs automatically. The derivation of the constraint and of the certificate of infeasibility is automatic and is the part every projecting method needs. The program that gives the smallest change exists and runs on GPT-2, and the compiler does not yet derive it. The smallest missing abstraction is a sequential convex program class in `compiler_passes`, selected for a margin or a convex requirement on outputs nonlinear in the slot. It would linearise the outputs at each iterate, keep the derived key rows as equality constraints, and minimise the norm of the total change, which is the program written by hand in `margin_upstream_edit` with `MarginStepObjective.TOTAL_CHANGE`.
