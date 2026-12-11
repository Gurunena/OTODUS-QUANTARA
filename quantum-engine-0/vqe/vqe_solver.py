"""VQE driver: one configuration, one run, one fully recorded result.

OTODUS QUANTARA - quantum-engine-0

Purpose: tie the pieces together so that every run produces the same record
whether it succeeded or failed. Failed runs are recorded with the same fields
as successful ones; nothing is filtered on the way out. A suite that only
reports its successes measures nothing.

Each result carries the final energy, its distance from the frozen reference,
the sector occupancy of the final state, the variational check, the full
convergence trace, circuit resources and cost counters.

Limitation: this driver runs on an exact statevector simulator. It says
nothing about hardware, and a 4-qubit problem is exactly solvable classically,
so no runtime claim of any kind follows from these results.
"""

from pathlib import Path
import sys

import numpy as np
import pennylane as qml


ENGINE_ROOT = Path(__file__).resolve().parents[1]

for _folder in ("circuits", "simulators", "vqe"):
    _path = str(ENGINE_ROOT / _folder)
    if _path not in sys.path:
        sys.path.insert(0, _path)

from ansatz import initial_parameters, make_ansatz  # noqa: E402
from circuit_builder import build_counting_energy_node, build_state_node  # noqa: E402
from circuit_metrics import circuit_metrics  # noqa: E402
from statevector_simulator import statevector_device  # noqa: E402

from convergence import ConvergenceTracker, classify_run  # noqa: E402
from energy_estimation import (  # noqa: E402
    analyse_state,
    check_variational_bound,
)
from optimizer import run_optimizer  # noqa: E402


CHEMICAL_ACCURACY = 1.6e-3


def run_vqe(
    hamiltonian,
    qubits: int,
    hf_state,
    ansatz_name: str,
    optimizer_name: str,
    init_scheme: str,
    seed: int,
    reference_energy: float,
    observables: dict,
    depth: int = 1,
    energy_tolerance: float = 1e-8,
    max_iterations: int = 2000,
    electrons: int = 2,
) -> dict:
    """Execute one VQE configuration and return a complete record."""

    apply_ansatz, parameter_count, label = make_ansatz(
        ansatz_name, qubits, hf_state, depth=depth
    )

    device = statevector_device(qubits)

    energy_function, evaluation_counter = build_counting_energy_node(
        hamiltonian, apply_ansatz, device
    )

    state_function = build_state_node(apply_ansatz, device)

    start_parameters = initial_parameters(init_scheme, parameter_count, seed)

    tracker = ConvergenceTracker(energy_tolerance, max_iterations)

    record = {
        "ansatz": ansatz_name,
        "ansatz_label": label,
        "depth": depth if ansatz_name != "uccsd_style" else None,
        "optimizer": optimizer_name,
        "init_scheme": init_scheme,
        "seed": seed,
        "parameter_count": parameter_count,
        "qubits": qubits,
    }

    try:
        outcome = run_optimizer(
            optimizer_name, energy_function, start_parameters, tracker
        )
        record["failed"] = False
        record["failure_reason"] = ""

    except Exception as error:  # noqa: BLE001 - failures are data
        record.update({
            "failed": True,
            "failure_reason": f"{type(error).__name__}: {error}",
            "final_energy": float("nan"),
            "absolute_error": float("nan"),
            "iterations": tracker.iterations,
            "circuit_evaluations": evaluation_counter[0],
            "wall_seconds": float("nan"),
            "converged": False,
            "stop_reason": "exception raised",
            "reached_chemical_accuracy": False,
            "reached_1e-8": False,
            "quality": "failed",
            "violates_variational_bound": False,
            "trace": [],
        })
        return record

    final_parameters = outcome["parameters"]

    final_energy = float(
        energy_function(qml.numpy.array(final_parameters, requires_grad=False))
    )

    final_state = np.asarray(
        state_function(qml.numpy.array(final_parameters, requires_grad=False))
    ).reshape(-1)

    sector = analyse_state(final_state, observables, electrons=electrons)

    variational = check_variational_bound(final_energy, reference_energy)

    classification = classify_run(
        final_energy, reference_energy, CHEMICAL_ACCURACY
    )

    metrics = circuit_metrics(
        build_state_node(apply_ansatz, device),
        qml.numpy.array(final_parameters, requires_grad=True),
        parameter_count,
    )

    record.update({
        "final_energy": final_energy,
        "reference_energy": float(reference_energy),
        **classification,
        **{
            key: value for key, value in tracker.summary().items()
            if key != "final_energy"
        },
        "circuit_evaluations": evaluation_counter[0],
        "wall_seconds": outcome["wall_seconds"],
        "stepsize": outcome["stepsize"],
        "scipy_status": outcome["scipy_status"],
        "scipy_message": outcome["scipy_message"],
        "margin_above_reference": variational["margin_above_reference"],
        "violates_variational_bound": variational[
            "violates_variational_bound"
        ],
        "particle_number": sector["particle_number"],
        "particle_number_error": sector["particle_number_error"],
        "total_spin_z": sector["total_spin_z"],
        "total_spin_squared": sector["total_spin_squared"],
        "in_physical_sector": sector["in_physical_sector"],
        "state_norm": sector["state_norm"],
        "circuit_depth": metrics["depth"],
        "total_gates": metrics["total_gates"],
        "two_qubit_gates": metrics["two_qubit_gates"],
        "excitation_gates": metrics["excitation_gates"],
        "gate_types": metrics["gate_types"],
        "final_parameters": final_parameters.tolist(),
        "trace": tracker.trace_rows(
            ansatz=ansatz_name,
            depth=depth,
            optimizer=optimizer_name,
            init_scheme=init_scheme,
            seed=seed,
        ),
    })

    return record
