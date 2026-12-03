# Claude Opus 5.5, effort 10.
'''The inverse compiler with one of its parts replaced, on the small models of
`architecture_expressions`, so that the contribution of each part can be measured.

Each problem is a teacher problem: the target is the output of a teacher whose
decision slot differs from the weights by a change orthogonal to every protected
key derived by the pullback registry, so an exact solution that keeps every
protected output is known to exist. The replacements are these.

- `HandKeyChoice` names a set of protected keys that a person could plausibly
  supply in place of the derived keys, such as the keys of one read of a recurrent
  weight. `solved_with_protected_keys` runs the compiler's dual Gauss–Newton step
  with those keys, and `projected_gradient_with_protected_keys` runs Adam with the
  gradient projected off them.
- `RowSolver` names a solver of the linearised rows that knows nothing of the
  Kronecker factor `K ⊗ I`: the explicit Jacobian of the edit outputs and of every
  protected output in the whole slot, LSQR on Jacobian–vector products, and LSQR
  with a right preconditioner `(K Kᵀ / n + μ I)^{-1/2} ⊗ I` built from the derived
  keys. `gauss_newton_by_rows` runs Gauss–Newton with one of them.
- `orbit_spread` measures how far the edited function moves across the
  positive-scaling orbit of the weights, with and without the balanced gauge.
- `blind_closed_form` and `blind_stacked_least_squares` solve a problem whose
  protected keys span the key space without the feasibility pass.

The log is `obsidian/00-meta/logs/2026-12-03 Inverse Compiler Baselines and Ablations.md`.
'''
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import Enum

import numpy
import scipy.sparse.linalg
import torch

import weight_space.algebra.symmetry_derivation as symmetry_derivation
import weight_space.registries.symmetry_rules as symmetry_rules
import weight_space.inverse_compiler.algebra.architecture_expressions as architecture_expressions
import weight_space.inverse_compiler.algebra.expression_evaluation as expression_evaluation
import weight_space.inverse_compiler.algebra.factored_slot_step as factored_slot_step
import weight_space.inverse_compiler.algebra.slot_reading as slot_reading
import weight_space.inverse_compiler.data_structure.inverse_problem as inverse_problem
import weight_space.inverse_compiler.processing.compiler_passes as compiler_passes

TEACHER_CHANGE_NORM = 0.05
GAUSS_NEWTON = factored_slot_step.DualStepSettings(iteration_limit=15,
                                                   residual_tolerance=1e-12)
ROW_SOLVER_ITERATION_LIMIT = 15
ROW_SOLVER_RESIDUAL_TOLERANCE = 1e-12
LSQR_TOLERANCE = 1e-14
LSQR_ITERATION_LIMIT = 5000
PRECONDITIONER_DAMPING = 1e-6
DENSE_PSEUDOINVERSE_CUTOFF = 1e-12
HALVING_LIMIT = 30
PROJECTED_GRADIENT_LEARNING_RATE = 1e-2
PROJECTED_GRADIENT_STEP_LIMIT = 1500
PROJECTED_GRADIENT_TOLERANCE = 1e-6
BYTES_PER_ENTRY = 8


@dataclass(frozen=True, eq=False)
class RandomSetting:
    architecture: architecture_expressions.ArchitectureExpression
    model: expression_evaluation.EvaluatedModel
    weights: inverse_problem.SlotWeights
    input_shapes: tuple[tuple[int, ...], ...]

    def drawn_input(self, generator: torch.Generator) -> inverse_problem.ModelInputs:
        '''A random input, with the lower-triangular mask of the transformer block
        as its second operand.'''
        return tuple(
            torch.ones(shape, dtype=torch.float64).tril()
            if index == 1 and len(shape) == 2 and shape[0] == shape[1]
            and len(self.input_shapes) == 2
            else torch.randn(*shape, dtype=torch.float64, generator=generator)
            for index, shape in enumerate(self.input_shapes))


def size_of(axis: object, sizes: dict[str, int]) -> int:
    return sizes[axis.uid._name.to_bodies()]


def random_setting(architecture: architecture_expressions.ArchitectureExpression,
                   seed: int = 0) -> RandomSetting:
    model = expression_evaluation.evaluated_model(architecture.model, architecture.sizes)
    shapes = {slot_reading.affine_slots.slot_name(placed.leaf.wraps.tape):
              [size_of(axis, architecture.sizes) for axis in placed.leaf.cod[0].obj.shape()]
              for placed in slot_reading.placed_leaves(model.graph)
              if slot_reading.is_outer_grab(placed.leaf)}
    generator = torch.Generator().manual_seed(seed)
    weights = {name: torch.randn(*shape, dtype=torch.float64, generator=generator)
               / max(shape[0], 1) ** 0.5 for name, shape in sorted(shapes.items())}
    return RandomSetting(
        architecture=architecture, model=model, weights=weights,
        input_shapes=tuple(tuple(size_of(axis, architecture.sizes)
                                 for axis in wire.obj.shape()) for wire in model.graph.dom))


@dataclass(frozen=True, eq=False)
class TeacherProblem:
    problem: inverse_problem.InverseProblem
    slot_name: str
    protected: tuple[inverse_problem.ModelInputs, ...]
    held_out: tuple[inverse_problem.ModelInputs, ...]


def derived_protected_keys(setting: RandomSetting, slot_name: str,
                           protected: Sequence[inverse_problem.ModelInputs]) -> torch.Tensor:
    reading = slot_reading.slot_reading(setting.model.graph, slot_name)
    layout = factored_slot_step.slot_layout(reading, tuple(setting.weights[slot_name].shape))
    return factored_slot_step.stacked_key_rows(setting.model, reading, protected,
                                               setting.weights, layout.key_size())


def orthogonal_teacher_change(setting: RandomSetting, slot_name: str,
                              protected: Sequence[inverse_problem.ModelInputs],
                              generator: torch.Generator) -> torch.Tensor:
    reading = slot_reading.slot_reading(setting.model.graph, slot_name)
    layout = factored_slot_step.slot_layout(reading, tuple(setting.weights[slot_name].shape))
    basis = factored_slot_step.orthonormal_protected_basis(
        derived_protected_keys(setting, slot_name, protected), layout.key_size())
    random = torch.randn(layout.key_size(),
                         setting.weights[slot_name].numel() // layout.key_size(),
                         dtype=torch.float64, generator=generator)
    change = layout.as_slot(random - basis @ (basis.T @ random))
    return change * TEACHER_CHANGE_NORM / change.norm()


def random_teacher_change(setting: RandomSetting, slot_name: str,
                          protected: Sequence[inverse_problem.ModelInputs],
                          generator: torch.Generator) -> torch.Tensor:
    change = torch.randn(setting.weights[slot_name].shape, dtype=torch.float64,
                         generator=generator)
    return change * TEACHER_CHANGE_NORM / change.norm()


type TeacherChange = Callable[[RandomSetting, str, Sequence[inverse_problem.ModelInputs],
                               torch.Generator], torch.Tensor]


def teacher_problem(setting: RandomSetting, slot_name: str, protected_count: int,
                    seed: int = 1, held_out_count: int = 16,
                    change_of_teacher: TeacherChange = orthogonal_teacher_change,
                    objective: inverse_problem.Objective = (
                        inverse_problem.Objective.LEAST_CHANGE_NORM)) -> TeacherProblem:
    generator = torch.Generator().manual_seed(seed)
    protected = tuple(setting.drawn_input(generator) for _ in range(protected_count))
    edit_input = setting.drawn_input(generator)
    held_out = tuple(setting.drawn_input(generator) for _ in range(held_out_count))
    teacher = setting.weights | {slot_name: setting.weights[slot_name] + change_of_teacher(
        setting, slot_name, protected, generator)}
    with torch.no_grad():
        target = setting.model.run(edit_input, teacher)
    return TeacherProblem(
        problem=inverse_problem.InverseProblem(
            model=setting.architecture.model, decision_slots=frozenset({slot_name}),
            specification=inverse_problem.Specification(
                requirements=(inverse_problem.ExactOutputEquality(inputs=(edit_input,),
                                                                  targets=(target,)),),
                preservations=(inverse_problem.PreservationOnSamples(inputs=protected),),
                objective=objective),
            sizes=setting.architecture.sizes, weights=setting.weights),
        slot_name=slot_name, protected=protected, held_out=held_out)


@dataclass(frozen=True)
class TimedCompilation:
    state: compiler_passes.CompilationState
    structural_seconds: float
    feasibility_and_solve_seconds: float
    verification_seconds: float


STRUCTURAL_PASS_NAMES = frozenset(compiler_pass.name
                                  for compiler_pass in compiler_passes.STRUCTURAL_PASSES)


def timed_compilation(problem: inverse_problem.InverseProblem) -> TimedCompilation:
    '''`compile_inverse_problem` with the time of each pass recorded. The four
    structural passes read no weights and are the compilation overhead.'''
    state = compiler_passes.CompilationState(problem=problem)
    seconds = {'structural': 0.0, 'solve': 0.0, 'verification': 0.0}
    for compiler_pass in compiler_passes.ALL_PASSES:
        if state.is_refused():
            break
        start = time.perf_counter()
        state = compiler_pass.run(state)
        elapsed = time.perf_counter() - start
        if compiler_pass.name in STRUCTURAL_PASS_NAMES:
            seconds['structural'] += elapsed
        elif isinstance(compiler_pass, compiler_passes.VerificationPass):
            seconds['verification'] += elapsed
        else:
            seconds['solve'] += elapsed
    return TimedCompilation(state=state, structural_seconds=seconds['structural'],
                            feasibility_and_solve_seconds=seconds['solve'],
                            verification_seconds=seconds['verification'])


class HandKeyChoice(Enum):
    DERIVED = 'every key row of every read, as the pullback registry derives them'
    LAST_ROW_OF_EACH_READ = 'the key row at the last position of each read'
    FIRST_READ_ONLY = 'the key rows of the first read alone'
    LAST_READ_ONLY = 'the key rows of the last read alone'
    INTERIOR_ROWS = 'every key row except the first and the last of each read'
    MODEL_INPUT = 'the rows of the model input in place of the key'


def hand_key_rows_at(model: expression_evaluation.EvaluatedModel,
                     reading: slot_reading.SlotReading,
                     model_inputs: inverse_problem.ModelInputs,
                     weights: inverse_problem.SlotWeights, key_size: int,
                     choice: HandKeyChoice) -> torch.Tensor:
    factors = factored_slot_step.factors_at(model, reading, model_inputs, weights).factors
    match choice:
        case HandKeyChoice.DERIVED:
            return torch.cat([factor.key_rows for factor in factors])
        case HandKeyChoice.LAST_ROW_OF_EACH_READ:
            return torch.cat([factor.key_rows[-1:] for factor in factors])
        case HandKeyChoice.FIRST_READ_ONLY:
            return factors[0].key_rows
        case HandKeyChoice.LAST_READ_ONLY:
            return factors[-1].key_rows
        case HandKeyChoice.INTERIOR_ROWS:
            return torch.cat([factor.key_rows[1:-1] for factor in factors])
        case HandKeyChoice.MODEL_INPUT:
            return model_inputs[0].reshape(-1, key_size)


def hand_protected_keys(setting: RandomSetting, slot_name: str,
                        protected: Sequence[inverse_problem.ModelInputs],
                        choice: HandKeyChoice) -> torch.Tensor:
    reading = slot_reading.slot_reading(setting.model.graph, slot_name)
    key_size = factored_slot_step.slot_layout(
        reading, tuple(setting.weights[slot_name].shape)).key_size()
    return torch.cat([hand_key_rows_at(setting.model, reading, model_inputs, setting.weights,
                                       key_size, choice) for model_inputs in protected])


@dataclass(frozen=True)
class SlotSolve:
    edit_residual: float
    protected_drift: float
    held_out_change: float
    change_norm: float
    seconds: float
    iterations: int
    largest_matrix_bytes: int
    inner_iterations: int = 0


def measured_solve(setting: RandomSetting, teacher: TeacherProblem, change: torch.Tensor,
                   seconds: float, iterations: int, largest_matrix_bytes: int,
                   inner_iterations: int = 0) -> SlotSolve:
    edited = setting.weights | {teacher.slot_name: setting.weights[teacher.slot_name] + change}
    requirement = teacher.problem.specification.requirements[0]
    with torch.no_grad():
        residual = max(float((setting.model.run(model_inputs, edited) - target).abs().max())
                       for model_inputs, target in zip(requirement.inputs, requirement.targets))
    return SlotSolve(
        edit_residual=residual,
        protected_drift=compiler_passes.largest_change(setting.model, teacher.protected,
                                                       setting.weights, edited),
        held_out_change=compiler_passes.largest_change(setting.model, teacher.held_out,
                                                       setting.weights, edited),
        change_norm=float(change.norm()), seconds=seconds, iterations=iterations,
        largest_matrix_bytes=largest_matrix_bytes, inner_iterations=inner_iterations)


def solved_with_protected_keys(setting: RandomSetting, teacher: TeacherProblem,
                               protected_keys: torch.Tensor) -> SlotSolve:
    '''The compiler's dual Gauss–Newton step at the slot, with `protected_keys` in
    place of the keys the compiler derives.'''
    start = time.perf_counter()
    reading = slot_reading.slot_reading(setting.model.graph, teacher.slot_name)
    problem = factored_slot_step.general_slot_problem(
        setting.model, reading, compiler_passes.watched_requirement(teacher.problem),
        protected_keys, setting.weights)
    outcome = factored_slot_step.general_gauss_newton_edit(setting.model, problem,
                                                           setting.weights, GAUSS_NEWTON)
    watched = sum(len(entries) for entries in problem.requirement.watched_entries)
    return measured_solve(
        setting, teacher, outcome.weight_change, time.perf_counter() - start,
        outcome.iterations,
        BYTES_PER_ENTRY * watched * problem.projected_edit_keys.shape[0] * problem.free_size())


def projected_gradient_with_protected_keys(setting: RandomSetting, teacher: TeacherProblem,
                                           protected_keys: torch.Tensor) -> SlotSolve:
    '''Adam on the change of the slot against half the squared edit residual, with
    the change in matrix layout projected off the span of `protected_keys` after
    every step, until the residual falls below `PROJECTED_GRADIENT_TOLERANCE`.'''
    start = time.perf_counter()
    reading = slot_reading.slot_reading(setting.model.graph, teacher.slot_name)
    weight = setting.weights[teacher.slot_name]
    layout = factored_slot_step.slot_layout(reading, tuple(weight.shape))
    basis = factored_slot_step.orthonormal_protected_basis(protected_keys, layout.key_size())
    matrix = torch.zeros(layout.key_size(), weight.numel() // layout.key_size(),
                         dtype=torch.float64, requires_grad=True)
    optimiser = torch.optim.Adam([matrix], lr=PROJECTED_GRADIENT_LEARNING_RATE)
    requirement = teacher.problem.specification.requirements[0]
    steps = 0
    for steps in range(PROJECTED_GRADIENT_STEP_LIMIT):
        optimiser.zero_grad()
        edited = setting.weights | {teacher.slot_name: weight + layout.as_slot(matrix)}
        residual = torch.cat([(setting.model.run(model_inputs, edited) - target).reshape(-1)
                              for model_inputs, target in zip(requirement.inputs,
                                                              requirement.targets)])
        if float(residual.abs().max()) < PROJECTED_GRADIENT_TOLERANCE:
            break
        (0.5 * residual.pow(2).sum()).backward()
        matrix.grad = matrix.grad - basis @ (basis.T @ matrix.grad)
        optimiser.step()
        with torch.no_grad():
            matrix.copy_(matrix - basis @ (basis.T @ matrix))
    return measured_solve(setting, teacher, layout.as_slot(matrix.detach()),
                          time.perf_counter() - start, steps, 0)


class RowSolver(Enum):
    EXPLICIT_JACOBIAN = 'pseudoinverse of the explicit Jacobian of every row in the slot'
    LSQR = 'LSQR on Jacobian-vector products'
    PRECONDITIONED_LSQR = 'LSQR right-preconditioned by (K Kᵀ / n + μ I)^(-1/2) ⊗ I'


@dataclass(frozen=True, eq=False)
class StackedRows:
    '''The edit outputs and every protected output as one function of the
    flattened slot, the rows a solver without the pullback rule has to keep.'''
    outputs: Callable[[torch.Tensor], torch.Tensor]
    wanted: torch.Tensor


def stacked_rows(setting: RandomSetting, teacher: TeacherProblem) -> StackedRows:
    weight = setting.weights[teacher.slot_name]
    requirement = teacher.problem.specification.requirements[0]
    points = (*requirement.inputs, *teacher.protected)

    def outputs(flat: torch.Tensor) -> torch.Tensor:
        return setting.model.outputs_at(
            points, setting.weights | {teacher.slot_name: flat.reshape(weight.shape)})
    with torch.no_grad():
        protected_now = setting.model.outputs_at(teacher.protected, setting.weights)
    return StackedRows(outputs=outputs, wanted=torch.cat(
        [*(target.reshape(-1) for target in requirement.targets), protected_now]))


def key_preconditioner(setting: RandomSetting, teacher: TeacherProblem
                       ) -> Callable[[torch.Tensor], torch.Tensor]:
    '''`v ↦ ((K Kᵀ / n + μ I)^{-1/2} ⊗ I) v` in the layout of the slot, with `K` the
    derived keys at the edit and protected inputs and `μ` relative to the largest
    eigenvalue.'''
    reading = slot_reading.slot_reading(setting.model.graph, teacher.slot_name)
    weight = setting.weights[teacher.slot_name]
    layout = factored_slot_step.slot_layout(reading, tuple(weight.shape))
    requirement = teacher.problem.specification.requirements[0]
    keys = factored_slot_step.stacked_key_rows(
        setting.model, reading, (*requirement.inputs, *teacher.protected), setting.weights,
        layout.key_size())
    covariance = keys.T @ keys / max(keys.shape[0], 1)
    values, vectors = torch.linalg.eigh(covariance)
    damped = values.clamp(min=0) + PRECONDITIONER_DAMPING * float(values.max())
    inverse_root = vectors @ torch.diag(damped.rsqrt()) @ vectors.T
    return lambda flat: layout.as_slot(
        inverse_root @ layout.as_matrix(flat.reshape(weight.shape))).reshape(-1)


@dataclass(frozen=True)
class RowStep:
    step: torch.Tensor
    largest_matrix_bytes: int
    inner_iterations: int


def explicit_jacobian_step(rows: StackedRows, flat: torch.Tensor,
                           residual: torch.Tensor) -> RowStep:
    jacobian = torch.autograd.functional.jacobian(rows.outputs, flat)
    step = torch.linalg.pinv(jacobian, rtol=DENSE_PSEUDOINVERSE_CUTOFF) @ residual
    return RowStep(step=step, largest_matrix_bytes=BYTES_PER_ENTRY * jacobian.numel(),
                   inner_iterations=0)


def lsqr_step(rows: StackedRows, flat: torch.Tensor, residual: torch.Tensor,
              preconditioner: Callable[[torch.Tensor], torch.Tensor] | None) -> RowStep:
    '''LSQR from zero on `J M⁻¹ y = r`, with `M⁻¹` the preconditioner or the
    identity, and the step `M⁻¹ y`.'''
    right = preconditioner if preconditioner is not None else (lambda vector: vector)

    def product(vector: numpy.ndarray) -> numpy.ndarray:
        tangent = right(torch.from_numpy(numpy.ascontiguousarray(vector)))
        return torch.func.jvp(rows.outputs, (flat,), (tangent,))[1].detach().numpy()

    def adjoint(vector: numpy.ndarray) -> numpy.ndarray:
        _, pullback = torch.func.vjp(rows.outputs, flat)
        return right(pullback(torch.from_numpy(numpy.ascontiguousarray(vector)))[0]
                     ).detach().numpy()

    operator = scipy.sparse.linalg.LinearOperator(
        (residual.numel(), flat.numel()), matvec=product, rmatvec=adjoint, dtype=numpy.float64)
    solution = scipy.sparse.linalg.lsqr(operator, residual.numpy(), atol=LSQR_TOLERANCE,
                                        btol=LSQR_TOLERANCE, iter_lim=LSQR_ITERATION_LIMIT)
    return RowStep(step=right(torch.from_numpy(solution[0])), largest_matrix_bytes=0,
                   inner_iterations=int(solution[2]))


def gauss_newton_by_rows(setting: RandomSetting, teacher: TeacherProblem,
                         solver: RowSolver) -> SlotSolve:
    '''Gauss–Newton on the stacked rows of the edit outputs and every protected
    output, each step from `solver`, halved until the norm of the stacked residual
    falls. The protected outputs are kept to first order in every step.'''
    start = time.perf_counter()
    weight = setting.weights[teacher.slot_name]
    rows = stacked_rows(setting, teacher)
    preconditioner = (key_preconditioner(setting, teacher)
                      if solver is RowSolver.PRECONDITIONED_LSQR else None)
    flat = weight.reshape(-1).clone()
    with torch.no_grad():
        residual = rows.wanted - rows.outputs(flat)
    largest_bytes, inner, iterations = 0, 0, 0
    while (iterations < ROW_SOLVER_ITERATION_LIMIT
           and float(residual.norm()) > ROW_SOLVER_RESIDUAL_TOLERANCE):
        row_step = (explicit_jacobian_step(rows, flat, residual)
                    if solver is RowSolver.EXPLICIT_JACOBIAN
                    else lsqr_step(rows, flat, residual, preconditioner))
        largest_bytes = max(largest_bytes, row_step.largest_matrix_bytes)
        inner += row_step.inner_iterations
        improved = None
        for halving in range(HALVING_LIMIT):
            trial = flat + row_step.step / 2 ** halving
            with torch.no_grad():
                trial_residual = rows.wanted - rows.outputs(trial)
            if float(trial_residual.norm()) < float(residual.norm()):
                improved = trial, trial_residual
                break
        if improved is None:
            break
        flat, residual = improved
        iterations += 1
    return measured_solve(setting, teacher, flat.reshape(weight.shape) - weight,
                          time.perf_counter() - start, iterations, largest_bytes, inner)


def positive_scaling_generators(setting: RandomSetting
                                ) -> tuple[symmetry_derivation.SymmetryGenerator, ...]:
    return tuple(generator for generator in symmetry_derivation.derive_symmetries(
        setting.model.graph) if generator.kind is symmetry_rules.GroupKind.POSITIVE_SCALING
        and not any(transform.index_positions for transform in generator.slot_transforms))


def orbit_point(weights: inverse_problem.SlotWeights,
                generators: Sequence[symmetry_derivation.SymmetryGenerator],
                generator: torch.Generator) -> inverse_problem.SlotWeights:
    '''The weights moved along every generator by random positive scales.'''
    moved = dict(weights)
    for symmetry in generators:
        transforms = symmetry.slot_transforms
        size = weights[transforms[0].slot].shape[transforms[0].position]
        scale = torch.exp(torch.randn(size, dtype=torch.float64, generator=generator))
        for transform in transforms:
            shape = [1] * moved[transform.slot].dim()
            shape[transform.position] = size
            factor = scale.reshape(shape)
            moved[transform.slot] = (moved[transform.slot] * factor
                                     if transform.action is symmetry_rules.SlotAction.TRANSFORM
                                     else moved[transform.slot] / factor)
    return moved


@dataclass(frozen=True)
class OrbitSpread:
    generator_count: int
    function_kept_by_orbit: float
    plain_spread: float
    balanced_spread: float


def orbit_spread(setting: RandomSetting, teacher: TeacherProblem,
                 orbit_points: int = 3) -> OrbitSpread:
    '''The largest held-out difference between the functions edited from points of
    the positive-scaling orbit of the weights, for the plain least-norm objective
    and for the balanced gauge. `function_kept_by_orbit` is the largest held-out
    change of the unedited function along the orbit, which is zero for a symmetry.'''
    generators = positive_scaling_generators(setting)
    random = torch.Generator().manual_seed(3)
    points = [setting.weights, *(orbit_point(setting.weights, generators, random)
                                 for _ in range(orbit_points))]
    kept = max(compiler_passes.largest_change(setting.model, teacher.held_out,
                                              setting.weights, point) for point in points)
    spreads = {}
    for objective in inverse_problem.Objective:
        functions = []
        for point in points:
            problem = inverse_problem.InverseProblem(
                model=teacher.problem.model, decision_slots=teacher.problem.decision_slots,
                specification=inverse_problem.Specification(
                    requirements=teacher.problem.specification.requirements,
                    preservations=teacher.problem.specification.preservations,
                    objective=objective),
                sizes=teacher.problem.sizes, weights=point)
            state = compiler_passes.compile_inverse_problem(problem)
            edited = state.result.execute(point)
            with torch.no_grad():
                functions.append(setting.model.outputs_at(teacher.held_out, edited))
        spreads[objective] = max(float((function - functions[0]).abs().max())
                                 for function in functions)
    return OrbitSpread(
        generator_count=len(generators), function_kept_by_orbit=kept,
        plain_spread=spreads[inverse_problem.Objective.LEAST_CHANGE_NORM],
        balanced_spread=spreads[inverse_problem.Objective.LEAST_CHANGE_NORM_IN_BALANCED_GAUGE])


def required_result_change(setting: RandomSetting, teacher: TeacherProblem,
                           problem: factored_slot_step.GeneralSlotProblem) -> torch.Tensor:
    return factored_slot_step.transposed_jacobian_product(
        setting.model, problem, setting.weights,
        factored_slot_step.general_watched_residual(setting.model, problem, setting.weights,
                                                    problem.zero_coefficients()))


def blind_closed_form(setting: RandomSetting, teacher: TeacherProblem) -> SlotSolve:
    '''The least-norm change of a slot that writes the output, orthogonal to its
    protected keys, from the pseudoinverse of the projected edit keys with no cut of
    their singular values, as a solver would compute it with no feasibility test.
    The projection is a subtraction, which leaves rounding error where the protected
    keys span the key space.'''
    start = time.perf_counter()
    reading = slot_reading.slot_reading(setting.model.graph, teacher.slot_name)
    requirement = compiler_passes.watched_requirement(teacher.problem)
    protected = derived_protected_keys(setting, teacher.slot_name, teacher.protected)
    problem = factored_slot_step.general_slot_problem(setting.model, reading, requirement,
                                                      protected, setting.weights)
    basis = problem.protected_basis
    edit_keys = problem.edit_keys()
    projected = edit_keys - edit_keys @ basis @ basis.T
    required = required_result_change(setting, teacher, problem)
    change = projected.T @ torch.linalg.solve(projected @ projected.T, required)
    return measured_solve(setting, teacher, problem.layout.as_slot(change),
                          time.perf_counter() - start, 0, 0)


def blind_stacked_least_squares(setting: RandomSetting, teacher: TeacherProblem) -> SlotSolve:
    '''One least-squares step on the stacked edit and protected rows, which returns
    a compromise between them and reports nothing.'''
    start = time.perf_counter()
    rows = stacked_rows(setting, teacher)
    weight = setting.weights[teacher.slot_name]
    flat = weight.reshape(-1).clone()
    with torch.no_grad():
        residual = rows.wanted - rows.outputs(flat)
    step = explicit_jacobian_step(rows, flat, residual)
    return measured_solve(setting, teacher, step.step.reshape(weight.shape),
                          time.perf_counter() - start, 1, step.largest_matrix_bytes)


class BiasKeyColumn(Enum):
    UNIT = 'the bias read at one in every protected row, as the pullback rule of a bias derives'
    LEFT_OUT = 'the bias left out of the protected keys, as if only the weight were read'


def read_out_with_bias_solve(setting: RandomSetting, teacher: TeacherProblem,
                             weight_slot: str, bias_slot: str,
                             bias_column: BiasKeyColumn) -> SlotSolve:
    '''The least-norm change of the weight and the bias of a biased `Linear` that
    writes the output, in the augmented key `[k, 1]`, orthogonal to the protected
    augmented keys whose last column is one or zero by `bias_column`.'''
    start = time.perf_counter()
    requirement = teacher.problem.specification.requirements[0]
    edit_key = derived_protected_keys(setting, weight_slot, requirement.inputs)
    protected = derived_protected_keys(setting, weight_slot, teacher.protected)
    unit = torch.ones(protected.shape[0], 1, dtype=torch.float64)
    augmented_protected = torch.cat(
        [protected, unit if bias_column is BiasKeyColumn.UNIT else 0 * unit], dim=1)
    basis = factored_slot_step.orthonormal_protected_basis(augmented_protected,
                                                           augmented_protected.shape[1])
    augmented_edit = torch.cat([edit_key, torch.ones(edit_key.shape[0], 1,
                                                     dtype=torch.float64)], dim=1)
    projected = factored_slot_step.projected_off_basis(augmented_edit, basis)
    with torch.no_grad():
        required = (requirement.targets[0] - setting.model.run(requirement.inputs[0],
                                                               setting.weights)
                    ).reshape(edit_key.shape[0], -1)
    change = projected.T @ torch.linalg.solve(projected @ projected.T, required)
    edited = setting.weights | {
        weight_slot: setting.weights[weight_slot] + change[:-1],
        bias_slot: setting.weights[bias_slot] + change[-1].reshape(
            setting.weights[bias_slot].shape)}
    with torch.no_grad():
        residual = float((setting.model.run(requirement.inputs[0], edited)
                          - requirement.targets[0]).abs().max())
    return SlotSolve(
        edit_residual=residual,
        protected_drift=compiler_passes.largest_change(setting.model, teacher.protected,
                                                       setting.weights, edited),
        held_out_change=compiler_passes.largest_change(setting.model, teacher.held_out,
                                                       setting.weights, edited),
        change_norm=float(change.norm()), seconds=time.perf_counter() - start, iterations=0,
        largest_matrix_bytes=0)
