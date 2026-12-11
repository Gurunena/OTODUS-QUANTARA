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
