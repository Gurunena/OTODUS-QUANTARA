"""Driver for one finite-shot VQE run.

OTODUS QUANTARA - quantum-engine-0

Purpose: run one (ansatz, optimiser, shot budget, seed) configuration and
return a record that accounts for both halves of the result - the energy
reached and the shots spent reaching it. A finite-shot VQE result without its
shot count is not a result.

Two energies are tracked for every run and must not be confused:

  * the NOISY energy, the sampled estimate the optimiser actually sees. It is
    what a real experiment would report, and it can fall below the true
    ground state through statistical fluctuation alone.
  * the EXACT energy at the same parameters, available here only because the
    simulator holds the full state. It is a free diagnostic, never fed back to
    the optimiser, and it is what "did this run find the ground state" means.

Reporting the noisy energy as the result would overstate precision; reporting
only the exact energy would hide the sampling error the experiment exists to
measure. Both are recorded.

Limitation: the exact per-iteration energy is an oracle no hardware has. The
shot-to-accuracy figures derived from it in QEXP-0004 are therefore a
diagnostic of the optimiser, not a protocol anyone could follow on a device,
where deciding when to stop costs shots of its own.
"""

from pathlib import Path
import sys

import numpy as np
import pennylane as qml

from pennylane import numpy as pnp


ENGINE_ROOT = Path(__file__).resolve().parents[1]

for _folder in ("circuits", "simulators", "vqe"):
    _path = str(ENGINE_ROOT / _folder)
    if _path not in sys.path:
        sys.path.insert(0, _path)

from ansatz import (  # noqa: E402
    gate_level_ansatz,
    gate_shift_rule,
    initial_parameters,
)

from circuit_builder import build_energy_node, build_state_node  # noqa: E402

from statevector_simulator import statevector_device  # noqa: E402
from shot_simulator import shot_device  # noqa: E402

from energy_estimation import (  # noqa: E402
    ShotEnergyEstimator,
    analyse_state,
    check_variational_bound,
    group_variances,
    predicted_standard_error,
)

from optimizer import (  # noqa: E402
    ADAM,
    LBFGSB,
    SPSA,
    run_adam_parameter_shift,
    run_lbfgsb_on_noisy_estimator,
    run_spsa,
)


CHEMICAL_ACCURACY = 1.6e-3


def run_shot_vqe(
    hamiltonian,
    qubits: int,
    hf_state,
    ansatz_name: str,
    optimizer_name: str,
    init_scheme: str,
    seed: int,
    shots_per_evaluation,
    reference_energy: float,
    observables: dict,
    iterations: int,
    electrons: int = 2,
    stepsize: float = 0.1,
    estimator_factory=None,
    monitor_every: int = 0,
) -> dict:
    """Execute one finite-shot VQE configuration and return a full record.

    `shots_per_evaluation=None` runs the identical code path with an exact
    estimator, which is how the noise-free baseline stays comparable with the
    sampled runs instead of being a different program.

    `estimator_factory`, if given, is called as
    `factory(hamiltonian, apply_ansatz, qubits, shots_per_group, seed)` and
    must return an object with the same `energy` / `energies` / `evaluations`
    / `total_shots` interface as `ShotEnergyEstimator`. QEXP-0005 uses it to
    swap in a noisy density-matrix estimator without forking this driver, so
    both experiments share one optimisation path, one record schema and one
    set of sector and variational checks.

    `monitor_every`, if positive, additionally records the *noisy* energy at
    the current parameters every N iterations. QEXP-0005's cost curve is
    defined on the energy a run itself reports, which the optimiser's own
    evaluations never land on, so it has to be measured - and it is charged
    to the shot budget, because a device would pay for it too.
    """

    apply_gate_level, gate_kinds, free_to_gate, label = gate_level_ansatz(
        ansatz_name, qubits, hf_state
    )

    rules = [gate_shift_rule(kind) for kind in gate_kinds]

    free_count = free_to_gate.shape[1]

    # Exact nodes: diagnostics only, never used by the optimiser.
    exact_energy_node = build_energy_node(
        hamiltonian, apply_gate_level, statevector_device(qubits)
    )
    exact_state_node = build_state_node(
        apply_gate_level, statevector_device(qubits)
    )

    def exact_energy(free_parameters) -> float:
        return float(exact_energy_node(pnp.array(
            free_to_gate @ np.asarray(free_parameters, dtype=float),
            requires_grad=False,
        )))

    def exact_state(free_parameters):
        return np.asarray(exact_state_node(pnp.array(
            free_to_gate @ np.asarray(free_parameters, dtype=float),
            requires_grad=False,
        ))).reshape(-1)

    # Build the estimator. The shot budget per energy evaluation is split
    # uniformly across the measurement groups, so the realised budget is
    # (shots // groups) * groups, which is recorded rather than the request.
    probe = ShotEnergyEstimator(
        hamiltonian, apply_gate_level, qubits, statevector_device(qubits), None
    )

    groups = probe.groups

    if shots_per_evaluation is None:
        shots_per_group = None
        device = statevector_device(qubits)
    else:
        shots_per_group = int(shots_per_evaluation) // groups
        device = shot_device(qubits, seed=seed)

    if estimator_factory is None:
        estimator = ShotEnergyEstimator(
            hamiltonian, apply_gate_level, qubits, device, shots_per_group
        )
    else:
        estimator = estimator_factory(
            hamiltonian, apply_gate_level, qubits, shots_per_group, seed
        )

    start_parameters = np.asarray(
        initial_parameters(init_scheme, free_count, seed), dtype=float
    )

    trace = []

    def record(step, parameters, gradient_norm):

        energy = exact_energy(parameters)

        iteration = len(trace)

        noisy_here = None

        if monitor_every and iteration % monitor_every == 0:
            noisy_here = float(estimator.energy(
                free_to_gate @ np.asarray(parameters, dtype=float)
            ))

        trace.append({
            "iteration": iteration,
            "cumulative_shots": estimator.total_shots,
            "exact_energy": energy,
            "exact_absolute_error": abs(energy - reference_energy),
            "gradient_norm": gradient_norm,
            "noisy_energy": noisy_here,
            "noisy_absolute_error": (
                None if noisy_here is None
                else abs(noisy_here - reference_energy)
            ),
        })

    record(-1, start_parameters, float("nan"))

    failure_reason = ""

    try:
        if optimizer_name == ADAM:
            outcome = run_adam_parameter_shift(
                estimator, start_parameters, free_to_gate, rules,
                iterations=iterations, stepsize=stepsize, callback=record,
            )

        elif optimizer_name == SPSA:
            outcome = run_spsa(
                estimator, start_parameters, free_to_gate,
                iterations=iterations, seed=seed, callback=record,
            )

        elif optimizer_name == LBFGSB:
            outcome = run_lbfgsb_on_noisy_estimator(
                estimator, start_parameters, free_to_gate, rules,
                max_iterations=iterations, callback=record,
            )

        else:
            raise ValueError(f"Unknown optimiser {optimizer_name!r}.")

        failed = False

    except Exception as error:  # noqa: BLE001 - failures are data
        outcome = {
            "parameters": start_parameters,
            "wall_seconds": float("nan"),
            "optimizer": optimizer_name,
            "iterations": len(trace) - 1,
            "stepsize": None,
            "gradient_method": "n/a",
            "scipy_status": None,
            "scipy_message": "",
        }
        failed = True
        failure_reason = f"{type(error).__name__}: {error}"

    final_parameters = np.asarray(outcome["parameters"], dtype=float)

    # One final readout at the converged point, charged to the shot budget.
    noisy_energy = estimator.energy(free_to_gate @ final_parameters)

    final_exact = exact_energy(final_parameters)

    state = exact_state(final_parameters)

    sector = analyse_state(state, observables, electrons=electrons)

    variational = check_variational_bound(final_exact, reference_energy)

    variances = group_variances(
        estimator.grouped_observables, estimator.grouped_coefficients,
        state, qubits,
    )

    predicted_error = predicted_standard_error(variances, shots_per_group)

    # Shots consumed before the exact energy first came within chemical
    # accuracy. Uses the exact oracle, so it is a diagnostic, not a protocol.
    crossing_shots = None
    crossing_iteration = None

    for entry in trace:
        if entry["exact_absolute_error"] < CHEMICAL_ACCURACY:
            crossing_shots = entry["cumulative_shots"]
            crossing_iteration = entry["iteration"]
            break

    # The same crossing judged by the energy the run itself reported, which
    # is the only one a device could use. Needs monitor_every > 0.
    noisy_crossing_shots = None
    noisy_crossing_iteration = None

    for entry in trace:
        error = entry.get("noisy_absolute_error")
        if error is not None and error < CHEMICAL_ACCURACY:
            noisy_crossing_shots = entry["cumulative_shots"]
            noisy_crossing_iteration = entry["iteration"]
            break

    return {
        "ansatz": ansatz_name,
        "ansatz_label": label,
        "optimizer": optimizer_name,
        "init_scheme": init_scheme,
        "seed": seed,
        "free_parameters": free_count,
        "gate_parameters": len(gate_kinds),
        "qubits": qubits,
        "shots_requested": shots_per_evaluation,
        "shots_per_group": shots_per_group,
        "shots_per_evaluation": estimator.shots_per_evaluation,
        "measurement_groups": groups,
        "iterations_budget": iterations,
        "iterations_run": outcome["iterations"],
        "gradient_method": outcome["gradient_method"],
        "stepsize": outcome["stepsize"],
        "scipy_status": outcome["scipy_status"],
        "scipy_message": outcome["scipy_message"],
        "energy_evaluations": estimator.evaluations,
        "total_shots": estimator.total_shots,
        "wall_seconds": outcome["wall_seconds"],
        "noisy_final_energy": noisy_energy,
        "exact_final_energy": final_exact,
        "reference_energy": float(reference_energy),
        "exact_absolute_error": abs(final_exact - reference_energy),
        "noisy_absolute_error": abs(noisy_energy - reference_energy),
        "reached_chemical_accuracy": bool(
            abs(final_exact - reference_energy) < CHEMICAL_ACCURACY
        ),
        "noisy_energy_below_reference": bool(
            noisy_energy < reference_energy
        ),
        "exact_violates_variational_bound": variational[
            "violates_variational_bound"
        ],
        "margin_above_reference": variational["margin_above_reference"],
        "crossing_shots": crossing_shots,
        "crossing_iteration": crossing_iteration,
        "noisy_crossing_shots": noisy_crossing_shots,
        "noisy_crossing_iteration": noisy_crossing_iteration,
        "monitor_every": monitor_every,
        "predicted_standard_error": predicted_error,
        "particle_number": sector["particle_number"],
        "particle_number_error": sector["particle_number_error"],
        "total_spin_z": sector["total_spin_z"],
        "total_spin_squared": sector["total_spin_squared"],
        "in_physical_sector": sector["in_physical_sector"],
        "final_parameters": final_parameters.tolist(),
        "failed": failed,
        "failure_reason": failure_reason,
        "trace": trace,
    }
