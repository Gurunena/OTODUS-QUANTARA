"""Optimiser wrappers for VQE.

OTODUS QUANTARA - quantum-engine-0

Two optimisers with different failure modes, run on identical problems so the
comparison is about the optimiser rather than the setup.

Adam
----
First-order, fixed step size, gradient from PennyLane's autodiff.

Purpose: the standard choice for variational circuits, robust to noisy
gradients and the realistic option once sampling is introduced in QEXP-0004.
Limitations: converges linearly, so reaching 1e-8 takes many iterations; the
step size is a hyperparameter that was fixed in advance here rather than
tuned, and a poor choice looks identical to a hard landscape.

L-BFGS-B
--------
Quasi-Newton with an approximate inverse Hessian, via `scipy.optimize`.

Purpose: converges superlinearly near a minimum, so it reaches machine
precision in a handful of iterations on a smooth exact landscape, which makes
it the right tool for establishing what the ansatz can achieve in principle.
Limitations: it assumes a smooth, deterministic objective. With shot noise it
degrades badly, so its excellent behaviour here should not be read as a
recommendation for a sampling setting.

Both report **circuit evaluation count**, which is the portable cost metric.
Wall time on one laptop is not comparable to anything.
"""

import time

import numpy as np
import pennylane as qml

from pennylane import numpy as pnp
from scipy.optimize import minimize


ADAM = "adam"
LBFGSB = "l-bfgs-b"

OPTIMIZER_NAMES = (ADAM, LBFGSB)

DEFAULT_ADAM_STEPSIZE = 0.1


def run_adam(
    energy_function,
    initial_parameters,
    tracker,
    stepsize: float = DEFAULT_ADAM_STEPSIZE,
):
    """Minimise with PennyLane's Adam, recording every iteration."""

    optimizer = qml.AdamOptimizer(stepsize=stepsize)

    parameters = pnp.array(initial_parameters, requires_grad=True)

    start = time.perf_counter()

    tracker.record(float(energy_function(parameters)))

    while True:

        parameters, _ = optimizer.step_and_cost(energy_function, parameters)

        if tracker.record(float(energy_function(parameters))):
            break

    return {
        "parameters": np.array(parameters, dtype=float),
        "wall_seconds": time.perf_counter() - start,
        "optimizer": ADAM,
        "stepsize": stepsize,
        "scipy_status": None,
        "scipy_message": "",
    }


def run_lbfgsb(
    energy_function,
    initial_parameters,
    tracker,
    tolerance: float = 1e-8,
    max_iterations: int = 1000,
):
    """Minimise with scipy L-BFGS-B, using the analytic circuit gradient."""

    gradient_function = qml.grad(energy_function)

    def objective(values):
        parameters = pnp.array(values, requires_grad=True)
        return float(energy_function(parameters))

    def jacobian(values):
        parameters = pnp.array(values, requires_grad=True)
        return np.array(gradient_function(parameters), dtype=float).reshape(-1)

    def callback(values):
        parameters = pnp.array(values, requires_grad=True)
        tracker.record(float(energy_function(parameters)))

    start = time.perf_counter()

    initial = np.array(initial_parameters, dtype=float)

    tracker.record(objective(initial))

    result = minimize(
        objective,
        initial,
        jac=jacobian,
        method="L-BFGS-B",
        tol=tolerance,
        callback=callback,
        options={"maxiter": max_iterations, "ftol": tolerance,
                 "gtol": tolerance},
    )

    # Ensure the final point is the last recorded energy.
    tracker.record(float(result.fun))

    # scipy decides convergence itself; mirror that into the tracker.
    tracker.converged = bool(result.success)
    tracker.stop_reason = (
        f"scipy L-BFGS-B status {result.status}: "
        f"{result.message if isinstance(result.message, str) else result.message.decode()}"
    )

    return {
        "parameters": np.array(result.x, dtype=float),
        "wall_seconds": time.perf_counter() - start,
        "optimizer": LBFGSB,
        "stepsize": None,
        "scipy_status": int(result.status),
        "scipy_message": (
            result.message if isinstance(result.message, str)
            else result.message.decode()
        ),
    }


def run_optimizer(name: str, energy_function, initial_parameters, tracker,
                  **kwargs):
    """Dispatch to the named optimiser."""

    if name == ADAM:
        return run_adam(energy_function, initial_parameters, tracker,
                        **kwargs)

    if name == LBFGSB:
        return run_lbfgsb(energy_function, initial_parameters, tracker,
                          **kwargs)

    raise ValueError(
        f"Unknown optimizer {name!r}; expected one of {OPTIMIZER_NAMES}."
    )


# ----------------------------------------------------------------------
# Shot-based optimisers (QEXP-0004)
# ----------------------------------------------------------------------
#
# With a sampled objective the two optimisers above behave very differently,
# and a third becomes interesting as a failure case.
#
# Adam + parameter-shift
# ----------------------
# The gradient is assembled from shifted energy evaluations, each itself a
# sample mean, so every gradient component carries statistical error. Adam's
# momentum averages over that error across iterations, which is why it stays
# usable. The cost is the point: one gradient needs
# (terms in the shift rule) x (number of gates) energy evaluations, so for the
# UCCSD-style ansatz, whose excitation gates need the FOUR-term rule, a single
# gradient costs 12 energy evaluations against 1 for a cost value.
#
# SPSA
# ----
# Simultaneous perturbation stochastic approximation estimates the gradient
# from two energy evaluations, whatever the number of parameters, by
# perturbing every parameter at once along a random sign vector.
#
# Purpose: it is the standard choice for sampled objectives precisely because
# its per-iteration cost does not grow with the parameter count.
# Limitations: it needs a decay schedule that is itself hyperparameters, it
# converges slowly near the optimum, and its iterate wanders by design, so the
# final point is not the best point visited.
#
# L-BFGS-B
# --------
# Kept as a DOCUMENTED FAILURE CASE. It builds a curvature model from gradient
# differences and performs line searches that assume a deterministic
# objective; sampled gradients violate both. It is run on the noisy estimator
# in QEXP-0004 to record how it fails rather than to assert that it would.

SPSA = "spsa"

SHOT_OPTIMIZER_NAMES = (ADAM, SPSA, LBFGSB)

# Adam moment decay rates: PennyLane's AdamOptimizer defaults, so the
# shot-based Adam here matches the exact Adam used in QEXP-0003.
ADAM_BETA1 = 0.9
ADAM_BETA2 = 0.99
ADAM_EPSILON = 1e-8

# SPSA schedule, Spall's recommended form:
#   step_k    = a / (k + 1 + A)^alpha
#   perturb_k = c / (k + 1)^gamma
SPSA_A = 0.2
SPSA_C = 0.1
SPSA_ALPHA = 0.602
SPSA_GAMMA = 0.101
SPSA_STABILITY = 0.0


def parameter_shift_gradient(estimator, free_parameters, free_to_gate, rules):
    """Gradient of a sampled energy, by the parameter-shift rule.

    One gate is shifted at a time, so an ansatz whose free parameter feeds
    several gates is handled by the chain rule through `free_to_gate`:

        dE/d(free_j) = sum_i free_to_gate[i, j] * dE/d(gate_i)

    Every shifted point for every gate is collected first and evaluated in a
    single batch, which is what makes this affordable.

    Returns `(gradient, points_evaluated)`.
    """

    free_parameters = np.asarray(free_parameters, dtype=float)
    free_to_gate = np.asarray(free_to_gate, dtype=float)

    gate_parameters = free_to_gate @ free_parameters

    points = []
    weights = []

    for index, rule in enumerate(rules):

        for coefficient, shift in rule:

            shifted = gate_parameters.copy()
            shifted[index] += shift

            points.append(shifted)
            weights.append((index, float(coefficient)))

    energies = estimator.energies(points)

    gate_gradient = np.zeros(len(rules), dtype=float)

    for (index, coefficient), energy in zip(weights, energies):
        gate_gradient[index] += coefficient * energy

    return free_to_gate.T @ gate_gradient, len(points)


def run_adam_parameter_shift(
    estimator,
    initial_parameters,
    free_to_gate,
    rules,
    iterations: int,
    stepsize: float = DEFAULT_ADAM_STEPSIZE,
    callback=None,
):
    """Adam on a sampled objective, with parameter-shift gradients.

    Adam is implemented here rather than taken from PennyLane because the
    objective is a shot-based estimator, not an autodifferentiable QNode, so
    `qml.AdamOptimizer` cannot produce its gradient. The update rule is the
    standard one and uses PennyLane's default moment decay rates.
    """

    parameters = np.asarray(initial_parameters, dtype=float).copy()

    first_moment = np.zeros_like(parameters)
    second_moment = np.zeros_like(parameters)

    start = time.perf_counter()

    for step in range(iterations):

        gradient, _ = parameter_shift_gradient(
            estimator, parameters, free_to_gate, rules
        )

        first_moment = (
            ADAM_BETA1 * first_moment + (1 - ADAM_BETA1) * gradient
        )
        second_moment = (
            ADAM_BETA2 * second_moment + (1 - ADAM_BETA2) * gradient ** 2
        )

        corrected_first = first_moment / (1 - ADAM_BETA1 ** (step + 1))
        corrected_second = second_moment / (1 - ADAM_BETA2 ** (step + 1))

        parameters = parameters - stepsize * corrected_first / (
            np.sqrt(corrected_second) + ADAM_EPSILON
        )

        if callback is not None:
            callback(step, parameters, float(np.linalg.norm(gradient)))

    return {
        "parameters": parameters,
        "wall_seconds": time.perf_counter() - start,
        "optimizer": ADAM,
        "iterations": iterations,
        "stepsize": stepsize,
        "gradient_method": "parameter-shift",
        "scipy_status": None,
        "scipy_message": "",
    }


def run_spsa(
    estimator,
    initial_parameters,
    free_to_gate,
    iterations: int,
    seed: int,
    callback=None,
):
    """SPSA on a sampled objective: two energy evaluations per iteration.

    The perturbation directions come from a seeded generator so the whole run
    is reproducible; an unseeded SPSA run cannot be compared with itself.
    """

    parameters = np.asarray(initial_parameters, dtype=float).copy()
    free_to_gate = np.asarray(free_to_gate, dtype=float)

    generator = np.random.default_rng(seed)

    start = time.perf_counter()

    for step in range(iterations):

        step_size = SPSA_A / (step + 1 + SPSA_STABILITY) ** SPSA_ALPHA
        perturbation = SPSA_C / (step + 1) ** SPSA_GAMMA

        direction = generator.choice([-1.0, 1.0], size=parameters.size)

        plus = parameters + perturbation * direction
        minus = parameters - perturbation * direction

        energy_plus, energy_minus = estimator.energies([
            free_to_gate @ plus, free_to_gate @ minus
        ])

        gradient = (
            (energy_plus - energy_minus) / (2 * perturbation) * direction
        )

        parameters = parameters - step_size * gradient

        if callback is not None:
            callback(step, parameters, float(np.linalg.norm(gradient)))

    return {
        "parameters": parameters,
        "wall_seconds": time.perf_counter() - start,
        "optimizer": SPSA,
        "iterations": iterations,
        "stepsize": None,
        "gradient_method": "spsa",
        "scipy_status": None,
        "scipy_message": "",
    }


def run_lbfgsb_on_noisy_estimator(
    estimator,
    initial_parameters,
    free_to_gate,
    rules,
    tolerance: float = 1e-8,
    max_iterations: int = 100,
    callback=None,
):
    """L-BFGS-B on a sampled objective. Expected to fail; recorded anyway.

    This exists to document the failure, not to assert it. scipy's line search
    assumes that re-evaluating the objective at the same point returns the
    same number, which a shot-based estimator does not.
    """

    free_to_gate = np.asarray(free_to_gate, dtype=float)

    def objective(values):
        return estimator.energy(
            free_to_gate @ np.asarray(values, dtype=float)
        )

    def jacobian(values):
        gradient, _ = parameter_shift_gradient(
            estimator, values, free_to_gate, rules
        )
        return gradient

    def _callback(values):
        if callback is not None:
            callback(-1, np.asarray(values, dtype=float), float("nan"))

    start = time.perf_counter()

    result = minimize(
        objective,
        np.asarray(initial_parameters, dtype=float),
        jac=jacobian,
        method="L-BFGS-B",
        tol=tolerance,
        callback=_callback,
        options={"maxiter": max_iterations, "ftol": tolerance,
                 "gtol": tolerance},
    )

    message = (
        result.message if isinstance(result.message, str)
        else result.message.decode()
    )

    return {
        "parameters": np.asarray(result.x, dtype=float),
        "wall_seconds": time.perf_counter() - start,
        "optimizer": LBFGSB,
        "iterations": int(result.nit),
        "stepsize": None,
        "gradient_method": "parameter-shift",
        "scipy_status": int(result.status),
        "scipy_message": message,
    }
