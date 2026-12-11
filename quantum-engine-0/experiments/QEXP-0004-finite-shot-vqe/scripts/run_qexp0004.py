"""QEXP-0004 - Finite-shot VQE for H2: noise vs cost.

OTODUS QUANTARA - quantum-engine-0

Replaces the exact expectation values of QEXP-0003 with sampled ones and
measures what that costs. The question is not whether VQE works - QEXP-0003
settled that - but how many shots buy chemical accuracy, and whether the
error of the converged energy falls like 1/sqrt(shots) as the sampling theory
says it should.

Reference energies are LOADED from QEXP-0001's artifact and never recomputed.
Circuits and optimisers are reused from QEXP-0003's modules.

**This is a noiseless-hardware shot-noise simulation.** State preparation is
exact; the only error is finite sampling. There is no decoherence, no gate
infidelity, no readout error and no connectivity constraint, and nothing here
demonstrates or claims quantum advantage.

Run with the project virtual environment:

    .venv\\Scripts\\python.exe quantum-engine-0/experiments/
        QEXP-0004-finite-shot-vqe/scripts/run_qexp0004.py

    ... --report-only     regenerate the report from saved artifacts
"""

from datetime import datetime, timezone
from pathlib import Path
import csv
import json
import platform
import sys
import time

import numpy as np
import scipy

import pennylane as qml

from pennylane import numpy as pnp


# scripts -> QEXP-0004-finite-shot-vqe -> experiments -> quantum-engine-0
ENGINE_ROOT = Path(__file__).resolve().parents[3]

EXPERIMENT_DIR = ENGINE_ROOT / "experiments" / "QEXP-0004-finite-shot-vqe"
RESULTS_DIR = EXPERIMENT_DIR / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

FROZEN_REFERENCE_PATH = (
    ENGINE_ROOT / "experiments" / "QEXP-0001-h2-reference"
    / "results" / "reference_energies.json"
)

QEXP0003_RESULTS_PATH = (
    ENGINE_ROOT / "experiments" / "QEXP-0003-statevector-vqe"
    / "results" / "vqe_results.json"
)

for _folder in ("chemistry", "hamiltonian", "circuits", "simulators", "vqe"):
    sys.path.insert(0, str(ENGINE_ROOT / _folder))

from molecular_geometry import h2_geometry  # noqa: E402

from molecular_hamiltonian import build_mapped_hamiltonian  # noqa: E402

from ansatz import (  # noqa: E402
    HARDWARE_EFFICIENT,
    SMALL_RANDOM_INIT,
    UCCSD_STYLE,
    UCCSD_TIED,
    UCCSD_TIED_PLAIN,
    gate_level_ansatz,
    gate_shift_rule,
)

from circuit_builder import build_energy_node, build_state_node  # noqa: E402

from statevector_simulator import statevector_device  # noqa: E402
from shot_simulator import shot_device  # noqa: E402

from energy_estimation import (  # noqa: E402
    ShotEnergyEstimator,
    analyse_state,
    group_report,
    group_variances,
    predicted_standard_error,
    sector_observables,
    split_identity,
    qwc_groups,
)

from optimizer import (  # noqa: E402
    ADAM,
    LBFGSB,
    SPSA,
    SPSA_A,
    SPSA_ALPHA,
    SPSA_C,
    SPSA_GAMMA,
    parameter_shift_gradient,
)

from shot_vqe import run_shot_vqe  # noqa: E402


EXPERIMENT_ID = "QEXP-0004"

MAPPING = "jordan_wigner"
ELECTRONS = 2

CHEMICAL_ACCURACY = 1.6e-3
SECTOR_TOLERANCE = 1e-6
EXACT_AGREEMENT_TOLERANCE = 1e-10
VARIANCE_AGREEMENT_TOLERANCE = 0.20
UNBIASED_SIGMA = 3.0

# Pre-registered before the run. Both budgets were chosen from a noise-free
# probe so that the exact (shots=None) case converges well inside chemical
# accuracy; a budget that only just reached 1.6e-3 without noise would make
# the iteration count, not the shot count, the binding constraint and the
# hypothesis untestable.
ADAM_ITERATIONS = 60
SPSA_ITERATIONS = 300
LBFGSB_ITERATIONS = 100

ADAM_STEPSIZE = 0.1

SHOT_SETTINGS = (None, 1_000, 10_000, 100_000)

ANSATZE = (UCCSD_TIED, UCCSD_STYLE)

OPTIMIZERS = (ADAM, SPSA)

# 20 seeds, listed so the distribution is reproducible and not cherry-picked.
SEEDS = (
    42, 7, 21, 123, 2024, 1, 2, 3, 5, 8,
    13, 31, 77, 101, 199, 256, 512, 777, 999, 1337,
)

# L-BFGS-B is a documented failure case, not part of the main grid.
LBFGSB_SEEDS = (42, 7, 21, 123, 2024)
LBFGSB_SHOTS = 10_000

# Experiment B
REPEATS = 200
EXPERIMENT_B_SHOTS = (1_000, 10_000, 100_000)

DETERMINISM_REPEATS = 2


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def process_rss_mb():
    try:
        import psutil
    except ImportError:
        return None
    return psutil.Process().memory_info().rss / 1024 ** 2


def system_memory():
    try:
        import psutil
    except ImportError:
        return None
    virtual = psutil.virtual_memory()
    return {
        "total_gb": virtual.total / 1024 ** 3,
        "available_gb": virtual.available / 1024 ** 3,
        "percent_used": virtual.percent,
    }


def environment_record() -> dict:
    try:
        import matplotlib
        matplotlib_version = matplotlib.__version__
    except ImportError:
        matplotlib_version = None

    return {
        "python": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "executable": sys.executable,
        "pennylane": qml.version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "matplotlib": matplotlib_version,
    }


def load_frozen_reference() -> dict:
    """Load QEXP-0001's frozen energies. Never recompute them."""

    if not FROZEN_REFERENCE_PATH.exists():
        raise FileNotFoundError(
            f"QEXP-0001 reference artifact not found at "
            f"{FROZEN_REFERENCE_PATH}. Run QEXP-0001 first; this experiment "
            f"deliberately does not define its own reference energies."
        )

    with open(FROZEN_REFERENCE_PATH, encoding="utf-8") as handle:
        record = json.load(handle)

    if record.get("experiment") != "QEXP-0001":
        raise ValueError(
            f"Unexpected experiment id in frozen reference: "
            f"{record.get('experiment')!r}"
        )

    if not record.get("all_checks_passed"):
        raise ValueError(
            "QEXP-0001 artifact reports failing checks; its energies must not "
            "be used as a reference."
        )

    reference = record["reference"]

    return {
        "source": (
            "quantum-engine-0/experiments/QEXP-0001-h2-reference/"
            "results/reference_energies.json"
        ),
        "generated_utc": record["generated_utc"],
        "energy_hartree_fock": reference["energy_hartree_fock"],
        "energy_exact_ground_state": reference["energy_exact_dense_numpy"],
        "correlation_energy": reference["correlation_energy"],
        "qubits": reference["qubits"],
        "geometry": reference["geometry"],
        "basis": reference["basis"],
        "method": reference["method"],
        "mapping": reference["mapping"],
    }


def load_qexp0003() -> dict:
    """Load QEXP-0003's converged parameters. Refuse to invent them."""

    if not QEXP0003_RESULTS_PATH.exists():
        raise FileNotFoundError(
            f"QEXP-0003 artifact not found at {QEXP0003_RESULTS_PATH}. "
            f"Experiment B evaluates ITS converged parameters, so it cannot "
            f"run without them."
        )

    with open(QEXP0003_RESULTS_PATH, encoding="utf-8") as handle:
        record = json.load(handle)

    if record.get("experiment") != "QEXP-0003":
        raise ValueError("Unexpected experiment id in QEXP-0003 artifact.")

    return record


def best_qexp0003_parameters(record: dict) -> dict:
    """The lowest-error converged UCCSD-style point from QEXP-0003."""

    candidates = [
        run for run in record["runs"]
        if run["configuration"] == "uccsd_style"
        and run["optimizer"] == "l-bfgs-b"
        and not run["failed"]
    ]

    if not candidates:
        raise ValueError("No converged UCCSD-style L-BFGS-B run in QEXP-0003.")

    best = min(candidates, key=lambda run: run["absolute_error"])

    return {
        "run_id": best["run_id"],
        "parameters": [float(value) for value in best["final_parameters"]],
        "energy": float(best["final_energy"]),
        "absolute_error": float(best["absolute_error"]),
    }


def distribution(values) -> dict:
    """Mean, std, min, max. Empty input gives Nones, not an error."""

    array = np.asarray(
        [value for value in values
         if value is not None and np.isfinite(value)],
        dtype=float,
    )

    if array.size == 0:
        return {"count": 0, "mean": None, "std": None, "min": None,
                "max": None, "median": None}

    return {
        "count": int(array.size),
        "mean": float(array.mean()),
        "std": float(array.std(ddof=0)),
        "min": float(array.min()),
        "max": float(array.max()),
        "median": float(np.median(array)),
    }


# ---------------------------------------------------------------------------
# Experiment A - optimisation under shot noise
# ---------------------------------------------------------------------------


def run_experiment_a(hamiltonian, qubits, hf_state, reference_energy,
                     observables):
    """Every ansatz x shot budget x optimiser x seed. Failures included."""

    runs = []

    for ansatz_name in ANSATZE:

        for shots in SHOT_SETTINGS:

            for optimizer_name in OPTIMIZERS:

                iterations = (
                    ADAM_ITERATIONS if optimizer_name == ADAM
                    else SPSA_ITERATIONS
                )

                errors = []

                for seed in SEEDS:

                    record = run_shot_vqe(
                        hamiltonian, qubits, hf_state, ansatz_name,
                        optimizer_name, SMALL_RANDOM_INIT, seed, shots,
                        reference_energy, observables,
                        iterations=iterations, electrons=ELECTRONS,
                        stepsize=ADAM_STEPSIZE,
                    )

                    record["experiment"] = "A"
                    record["run_id"] = (
                        f"{ansatz_name} / {optimizer_name} / "
                        f"shots{shots} / seed{seed}"
                    )

                    runs.append(record)
                    errors.append(record["exact_absolute_error"])

                print(
                    f"  A {ansatz_name:12s} {optimizer_name:5s} "
                    f"shots={str(shots):>7s} "
                    f"mean|dE|={np.mean(errors):.3e} "
                    f"max|dE|={np.max(errors):.3e} "
                    f"within1.6e-3={sum(1 for e in errors if e < CHEMICAL_ACCURACY)}"
                    f"/{len(errors)}"
                )

    return runs


def run_lbfgsb_failure_case(hamiltonian, qubits, hf_state, reference_energy,
                            observables):
    """L-BFGS-B on a sampled objective. Recorded as a failure case."""

    runs = []

    for seed in LBFGSB_SEEDS:

        record = run_shot_vqe(
            hamiltonian, qubits, hf_state, UCCSD_TIED, LBFGSB,
            SMALL_RANDOM_INIT, seed, LBFGSB_SHOTS, reference_energy,
            observables, iterations=LBFGSB_ITERATIONS, electrons=ELECTRONS,
        )

        record["experiment"] = "A-lbfgsb"
        record["run_id"] = (
            f"{UCCSD_TIED} / {LBFGSB} / shots{LBFGSB_SHOTS} / seed{seed}"
        )

        runs.append(record)

    # The same configuration with exact gradients, for contrast.
    for seed in LBFGSB_SEEDS:

        record = run_shot_vqe(
            hamiltonian, qubits, hf_state, UCCSD_TIED, LBFGSB,
            SMALL_RANDOM_INIT, seed, None, reference_energy,
            observables, iterations=LBFGSB_ITERATIONS, electrons=ELECTRONS,
        )

        record["experiment"] = "A-lbfgsb-exact"
        record["run_id"] = (
            f"{UCCSD_TIED} / {LBFGSB} / shotsNone / seed{seed}"
        )

        runs.append(record)

    noisy = [r for r in runs if r["experiment"] == "A-lbfgsb"]
    exact = [r for r in runs if r["experiment"] == "A-lbfgsb-exact"]

    print(
        f"  A L-BFGS-B sampled objective: self-reported mean|dE|="
        f"{np.mean([r['noisy_absolute_error'] for r in noisy]):.3e} "
        f"({sum(1 for r in noisy if r['noisy_absolute_error'] < CHEMICAL_ACCURACY)}"
        f"/{len(noisy)} within 1.6e-3), exact-oracle mean|dE|="
        f"{np.mean([r['exact_absolute_error'] for r in noisy]):.3e} "
        f"({sum(1 for r in noisy if r['reached_chemical_accuracy'])}/{len(noisy)})"
    )
    print(
        f"  A L-BFGS-B exact gradients  : mean|dE|="
        f"{np.mean([r['exact_absolute_error'] for r in exact]):.3e} "
        f"({sum(1 for r in exact if r['reached_chemical_accuracy'])}/{len(exact)})"
    )

    return runs


def summarise_a(runs) -> list:
    """Distributions per ansatz x shot budget x optimiser."""

    summaries = []

    for ansatz_name in ANSATZE:
        for shots in SHOT_SETTINGS:
            for optimizer_name in OPTIMIZERS:

                subset = [
                    run for run in runs
                    if run["experiment"] == "A"
                    and run["ansatz"] == ansatz_name
                    and run["shots_requested"] == shots
                    and run["optimizer"] == optimizer_name
                ]

                if not subset:
                    continue

                summaries.append({
                    "ansatz": ansatz_name,
                    "ansatz_label": subset[0]["ansatz_label"],
                    "free_parameters": subset[0]["free_parameters"],
                    "optimizer": optimizer_name,
                    "shots_requested": shots,
                    "shots_per_evaluation": subset[0]["shots_per_evaluation"],
                    "shots_per_group": subset[0]["shots_per_group"],
                    "iterations_budget": subset[0]["iterations_budget"],
                    "runs": len(subset),
                    "exact_absolute_error": distribution(
                        [r["exact_absolute_error"] for r in subset]),
                    "noisy_absolute_error": distribution(
                        [r["noisy_absolute_error"] for r in subset]),
                    "total_shots": distribution(
                        [r["total_shots"] for r in subset]),
                    "energy_evaluations": distribution(
                        [r["energy_evaluations"] for r in subset]),
                    "wall_seconds": distribution(
                        [r["wall_seconds"] for r in subset]),
                    "crossing_shots": distribution(
                        [r["crossing_shots"] for r in subset]),
                    "reached_chemical_accuracy": sum(
                        1 for r in subset if r["reached_chemical_accuracy"]),
                    "reached_chemical_accuracy_noisy": sum(
                        1 for r in subset
                        if r["noisy_absolute_error"] < CHEMICAL_ACCURACY),
                    "never_crossed": sum(
                        1 for r in subset if r["crossing_shots"] is None),
                    "in_physical_sector": sum(
                        1 for r in subset if r["in_physical_sector"]),
                    "spin_squared": distribution(
                        [abs(r["total_spin_squared"]) for r in subset]),
                    "noisy_below_reference": sum(
                        1 for r in subset
                        if r["noisy_energy_below_reference"]),
                })

    return summaries


# ---------------------------------------------------------------------------
# Experiment B - the estimator itself, at fixed parameters
# ---------------------------------------------------------------------------


def run_experiment_b(hamiltonian, qubits, hf_state, converged):
    """Repeated energy estimates at QEXP-0003's converged parameters.

    This isolates the estimator from the optimiser: the parameters never move,
    so everything measured here is sampling error.
    """

    apply_gate_level, gate_kinds, free_to_gate, label = gate_level_ansatz(
        UCCSD_STYLE, qubits, hf_state
    )

    gate_parameters = np.asarray(converged["parameters"], dtype=float)

    exact_node = build_energy_node(
        hamiltonian, apply_gate_level, statevector_device(qubits)
    )
    state_node = build_state_node(
        apply_gate_level, statevector_device(qubits)
    )

    exact_energy = float(exact_node(
        pnp.array(gate_parameters, requires_grad=False)
    ))

    state = np.asarray(state_node(
        pnp.array(gate_parameters, requires_grad=False)
    )).reshape(-1)

    probe = ShotEnergyEstimator(
        hamiltonian, apply_gate_level, qubits, statevector_device(qubits), None
    )

    variances = group_variances(
        probe.grouped_observables, probe.grouped_coefficients, state, qubits
    )

    rows = []
    results = []

    for shots in EXPERIMENT_B_SHOTS:

        shots_per_group = shots // probe.groups

        estimator = ShotEnergyEstimator(
            hamiltonian, apply_gate_level, qubits,
            shot_device(qubits, seed=20004), shots_per_group,
        )

        start = time.perf_counter()

        energies = estimator.energies([gate_parameters] * REPEATS)

        elapsed = time.perf_counter() - start

        measured_mean = float(np.mean(energies))
        measured_std = float(np.std(energies, ddof=1))

        predicted = predicted_standard_error(variances, shots_per_group)

        standard_error = measured_std / np.sqrt(REPEATS)

        bias = measured_mean - exact_energy

        results.append({
            "shots_requested": shots,
            "shots_per_group": shots_per_group,
            "shots_per_evaluation": estimator.shots_per_evaluation,
            "repeats": REPEATS,
            "exact_energy": exact_energy,
            "measured_mean": measured_mean,
            "measured_std": measured_std,
            "predicted_std": predicted,
            "std_ratio": (
                measured_std / predicted if predicted else None
            ),
            "bias": bias,
            "standard_error_of_mean": standard_error,
            "bias_in_standard_errors": (
                bias / standard_error if standard_error else None
            ),
            "unbiased": bool(abs(bias) < UNBIASED_SIGMA * standard_error),
            "variance_agrees": bool(
                predicted and
                abs(measured_std / predicted - 1.0)
                < VARIANCE_AGREEMENT_TOLERANCE
            ),
            "min": float(np.min(energies)),
            "max": float(np.max(energies)),
            "below_reference_count": None,
            "total_shots": estimator.total_shots,
            "wall_seconds": elapsed,
        })

        for index, energy in enumerate(energies):
            rows.append({
                "shots_requested": shots,
                "shots_per_group": shots_per_group,
                "repeat": index,
                "energy": energy,
                "error_vs_exact": energy - exact_energy,
            })

        print(
            f"  B shots={shots:7d} mean={measured_mean:+.9f} "
            f"bias={bias:+.2e} ({results[-1]['bias_in_standard_errors']:+.2f} se) "
            f"std={measured_std:.3e} predicted={predicted:.3e} "
            f"ratio={results[-1]['std_ratio']:.3f}"
        )

    return {
        "ansatz": UCCSD_STYLE,
        "ansatz_label": label,
        "source_run": converged["run_id"],
        "gate_parameters": gate_parameters.tolist(),
        "exact_energy": exact_energy,
        "group_variances": variances,
        "total_group_variance": float(sum(variances)),
        "measurements": results,
    }, rows


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------


def check_infinite_shot_limit(hamiltonian, qubits, hf_state, qexp0003):
    """Check 3 - at shots=None the estimator reproduces QEXP-0003 exactly."""

    comparisons = []

    estimators = {}

    for run in qexp0003["runs"]:

        if run["failed"]:
            continue

        name = run["ansatz"]
        depth = run["depth"] if run["depth"] else 1

        key = (name, depth)

        if key not in estimators:
            apply_gate_level, _, _, _ = gate_level_ansatz(
                name, qubits, hf_state, depth=depth
            )
            estimators[key] = ShotEnergyEstimator(
                hamiltonian, apply_gate_level, qubits,
                statevector_device(qubits), None,
            )

        estimator = estimators[key]

        energy = estimator.energy(
            np.asarray(run["final_parameters"], dtype=float)
        )

        comparisons.append({
            "run_id": run["run_id"],
            "qexp0003_energy": run["final_energy"],
            "grouped_estimator_energy": energy,
            "difference": abs(energy - run["final_energy"]),
        })

    differences = [entry["difference"] for entry in comparisons]

    return {
        "compared_runs": len(comparisons),
        "max_difference": max(differences) if differences else float("nan"),
        "tolerance": EXACT_AGREEMENT_TOLERANCE,
        "agrees": all(
            difference < EXACT_AGREEMENT_TOLERANCE
            for difference in differences
        ),
        "worst": max(
            comparisons, key=lambda entry: entry["difference"]
        ) if comparisons else None,
    }


def check_sectors(runs) -> dict:
    """Check 4 - exact <N> and <S^2> at every run's final parameters."""

    offenders = [
        {
            "run_id": run["run_id"],
            "ansatz": run["ansatz"],
            "shots_requested": run["shots_requested"],
            "particle_number": run["particle_number"],
            "total_spin_squared": run["total_spin_squared"],
            "exact_absolute_error": run["exact_absolute_error"],
        }
        for run in runs
        if abs(run["particle_number"] - ELECTRONS) > SECTOR_TOLERANCE
        or abs(run["total_spin_squared"]) > SECTOR_TOLERANCE
    ]

    by_ansatz = {}

    for ansatz_name in ANSATZE:

        subset = [run for run in runs if run["ansatz"] == ansatz_name]

        bad = [
            run for run in subset
            if abs(run["particle_number"] - ELECTRONS) > SECTOR_TOLERANCE
            or abs(run["total_spin_squared"]) > SECTOR_TOLERANCE
        ]

        by_ansatz[ansatz_name] = {
            "runs": len(subset),
            "offenders": len(bad),
            "max_particle_number_error": max(
                (run["particle_number_error"] for run in subset),
                default=float("nan")),
            "max_spin_squared": max(
                (abs(run["total_spin_squared"]) for run in subset),
                default=float("nan")),
            "mean_spin_squared": float(np.mean(
                [abs(run["total_spin_squared"]) for run in subset]
            )) if subset else float("nan"),
        }

    return {
        "tolerance": SECTOR_TOLERANCE,
        "offender_count": len(offenders),
        "passed": len(offenders) == 0,
        "by_ansatz": by_ansatz,
        "offenders": offenders[:40],
        "offenders_truncated": max(0, len(offenders) - 40),
    }


def check_determinism(hamiltonian, qubits, hf_state, reference_energy,
                      observables) -> dict:
    """Check 5 - fixed seeds give bitwise identical results on re-run."""

    configurations = [
        (UCCSD_TIED, ADAM, 10_000, 42),
        (UCCSD_TIED, SPSA, 1_000, 7),
        (UCCSD_STYLE, ADAM, 100_000, 21),
    ]

    entries = []

    for ansatz_name, optimizer_name, shots, seed in configurations:

        iterations = (
            ADAM_ITERATIONS if optimizer_name == ADAM else SPSA_ITERATIONS
        )

        energies = []
        shot_counts = []

        for _ in range(DETERMINISM_REPEATS):

            record = run_shot_vqe(
                hamiltonian, qubits, hf_state, ansatz_name, optimizer_name,
                SMALL_RANDOM_INIT, seed, shots, reference_energy, observables,
                iterations=iterations, electrons=ELECTRONS,
                stepsize=ADAM_STEPSIZE,
            )

            energies.append(record["noisy_final_energy"])
            shot_counts.append(record["total_shots"])

        entries.append({
            "configuration": (
                f"{ansatz_name} / {optimizer_name} / shots{shots} / seed{seed}"
            ),
            "repeats": DETERMINISM_REPEATS,
            "noisy_energies": energies,
            "distinct_energies": len({repr(value) for value in energies}),
            "total_shots": shot_counts,
            "bitwise_identical": len({repr(value) for value in energies}) == 1,
        })

    return {
        "configurations": entries,
        "passed": all(entry["bitwise_identical"] for entry in entries),
    }


def check_variational(runs, reference_energy) -> dict:
    """Check 6 - noisy energies below E0 are fluctuations, not violations.

    A sampled energy below the true ground state is expected: it is a mean of
    random variables and has a two-sided distribution. What must never happen
    is the EXACT energy at those same parameters falling below E0, which would
    mean the variational principle itself had been broken.
    """

    below = [
        {
            "run_id": run["run_id"],
            "shots_requested": run["shots_requested"],
            "noisy_final_energy": run["noisy_final_energy"],
            "exact_final_energy": run["exact_final_energy"],
            "noisy_margin": run["noisy_final_energy"] - reference_energy,
            "exact_margin": run["margin_above_reference"],
            "predicted_standard_error": run["predicted_standard_error"],
            "noisy_deviation_in_sigma": (
                (run["noisy_final_energy"] - run["exact_final_energy"])
                / run["predicted_standard_error"]
                if run["predicted_standard_error"] else None
            ),
            "exact_violates": run["exact_violates_variational_bound"],
        }
        for run in runs
        if run["noisy_energy_below_reference"]
    ]

    exact_violations = [
        run["run_id"] for run in runs
        if run["exact_violates_variational_bound"]
    ]

    deviations = [
        entry["noisy_deviation_in_sigma"] for entry in below
        if entry["noisy_deviation_in_sigma"] is not None
    ]

    # The list above is conditioned on the noisy energy having landed below E0,
    # which selects downward fluctuations: its mean is negative and its spread
    # narrow by construction, and it says nothing about the estimator. The
    # unconditional version over every sampled run is the one to read as a
    # check that the final readout is a fair draw: mean 0, std 1.
    all_deviations = [
        (run["noisy_final_energy"] - run["exact_final_energy"])
        / run["predicted_standard_error"]
        for run in runs
        if run["predicted_standard_error"]
    ]

    return {
        "noisy_below_reference_count": len(below),
        "total_runs": len(runs),
        "exact_violation_count": len(exact_violations),
        "exact_violations": exact_violations,
        "passed": len(exact_violations) == 0,
        "worst_noisy_margin": min(
            (entry["noisy_margin"] for entry in below), default=0.0),
        "deviation_in_sigma": distribution(deviations),
        "deviation_in_sigma_all_runs": distribution(all_deviations),
        "sampled_runs": len(all_deviations),
        "examples": sorted(below, key=lambda e: e["noisy_margin"])[:15],
    }


# ---------------------------------------------------------------------------
# Experiment C - cost curve
# ---------------------------------------------------------------------------


def run_experiment_c(runs) -> list:
    """Shots needed to reach chemical accuracy, as a distribution."""

    rows = []

    for ansatz_name in ANSATZE:
        for optimizer_name in OPTIMIZERS:
            for shots in SHOT_SETTINGS:

                if shots is None:
                    continue

                subset = [
                    run for run in runs
                    if run["experiment"] == "A"
                    and run["ansatz"] == ansatz_name
                    and run["optimizer"] == optimizer_name
                    and run["shots_requested"] == shots
                ]

                if not subset:
                    continue

                crossed = [
                    run["crossing_shots"] for run in subset
                    if run["crossing_shots"] is not None
                ]

                rows.append({
                    "ansatz": ansatz_name,
                    "optimizer": optimizer_name,
                    "shots_per_evaluation": subset[0]["shots_per_evaluation"],
                    "runs": len(subset),
                    "crossed": len(crossed),
                    "never_crossed": len(subset) - len(crossed),
                    "final_within_tolerance": sum(
                        1 for run in subset
                        if run["reached_chemical_accuracy"]),
                    "shots_to_accuracy": distribution(crossed),
                    "total_shots_spent": distribution(
                        [run["total_shots"] for run in subset]),
                })

    return rows


# ---------------------------------------------------------------------------
# Spin-adaptation diagnostic
# ---------------------------------------------------------------------------


SPIN_GRID = (0.0, 0.1, 0.225, 0.4, 0.7)


def run_spin_diagnostic(qubits, hf_state) -> dict:
    """Separate the two causes of spin contamination, by measurement.

    Three constructions are compared on an exact simulator over a grid of
    parameter values:

      * `uccsd_style` with UNEQUAL single amplitudes - the QEXP-0003 ansatz
      * `uccsd_tied_plain` - amplitudes tied, bare `SingleExcitation`
      * `uccsd_tied` - amplitudes tied, `FermionicSingleExcitation`

    The point is to find out which fix actually buys spin purity instead of
    asserting it. Costs no shots: this is exact statevector evaluation.
    """

    observables = sector_observables(ELECTRONS, qubits)

    constructions = [
        (UCCSD_STYLE, "unequal amplitudes, no parity string", False),
        (UCCSD_TIED_PLAIN, "tied amplitudes, no parity string", True),
        (UCCSD_TIED, "tied amplitudes, parity string", True),
    ]

    rows = []
    summary = []

    for name, description, tied in constructions:

        apply_gate_level, gate_kinds, free_to_gate, label = gate_level_ansatz(
            name, qubits, hf_state
        )

        state_node = build_state_node(
            apply_gate_level, statevector_device(qubits)
        )

        values = []

        for double in SPIN_GRID:
            for single in SPIN_GRID:

                if tied:
                    free = np.array([double, single], dtype=float)
                else:
                    # Deliberately unequal: the untied ansatz is given a 20%
                    # mismatch between the alpha and beta amplitudes, which
                    # is the situation shot noise creates.
                    free = np.array([double, single, single * 0.8],
                                    dtype=float)

                gate_parameters = free_to_gate @ free

                state = np.asarray(state_node(pnp.array(
                    gate_parameters, requires_grad=False
                ))).reshape(-1)

                analysis = analyse_state(
                    state, observables, electrons=ELECTRONS
                )

                rows.append({
                    "construction": name,
                    "description": description,
                    "theta_double": double,
                    "theta_single": single,
                    "particle_number": analysis["particle_number"],
                    "total_spin_z": analysis["total_spin_z"],
                    "total_spin_squared": analysis["total_spin_squared"],
                })

                values.append(abs(analysis["total_spin_squared"]))

        summary.append({
            "construction": name,
            "label": label,
            "description": description,
            "grid_points": len(values),
            "max_spin_squared": float(max(values)),
            "mean_spin_squared": float(np.mean(values)),
            "spin_pure": bool(max(values) < SECTOR_TOLERANCE),
        })

        print(
            f"  spin {name:18s} max|<S^2>|={max(values):.3e} "
            f"mean={np.mean(values):.3e} "
            f"{'SPIN-PURE' if max(values) < SECTOR_TOLERANCE else 'contaminated'}"
        )

    return {"grid": list(SPIN_GRID), "summary": summary, "rows": rows}


def write_spin_csv(rows, path):

    columns = ("construction", "description", "theta_double", "theta_single",
               "particle_number", "total_spin_z", "total_spin_squared")

    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


# ---------------------------------------------------------------------------
# Artifacts
# ---------------------------------------------------------------------------


RUN_COLUMNS = (
    "run_id", "experiment", "ansatz", "ansatz_label", "optimizer",
    "init_scheme", "seed", "free_parameters", "gate_parameters", "qubits",
    "shots_requested", "shots_per_group", "shots_per_evaluation",
    "measurement_groups", "iterations_budget", "iterations_run",
    "gradient_method", "stepsize", "energy_evaluations", "total_shots",
    "wall_seconds", "noisy_final_energy", "exact_final_energy",
    "reference_energy", "exact_absolute_error", "noisy_absolute_error",
    "reached_chemical_accuracy", "noisy_energy_below_reference",
    "exact_violates_variational_bound", "margin_above_reference",
    "crossing_shots", "crossing_iteration", "predicted_standard_error",
    "particle_number", "particle_number_error", "total_spin_z",
    "total_spin_squared", "in_physical_sector", "failed", "failure_reason",
    "scipy_status", "scipy_message", "final_parameters",
)


def write_runs_csv(runs, path):

    with open(path, "w", newline="", encoding="utf-8") as handle:

        writer = csv.DictWriter(handle, fieldnames=RUN_COLUMNS)
        writer.writeheader()

        for run in runs:
            row = {column: run.get(column) for column in RUN_COLUMNS}
            row["final_parameters"] = json.dumps(
                run.get("final_parameters", []))
            writer.writerow(row)


def write_traces_csv(runs, path):

    columns = (
        "run_id", "ansatz", "optimizer", "shots_requested", "seed",
        "iteration", "cumulative_shots", "exact_energy",
        "exact_absolute_error", "gradient_norm",
    )

    with open(path, "w", newline="", encoding="utf-8") as handle:

        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()

        for run in runs:
            for entry in run.get("trace", []):
                writer.writerow({
                    "run_id": run["run_id"],
                    "ansatz": run["ansatz"],
                    "optimizer": run["optimizer"],
                    "shots_requested": run["shots_requested"],
                    "seed": run["seed"],
                    "iteration": entry["iteration"],
                    "cumulative_shots": entry["cumulative_shots"],
                    "exact_energy": entry["exact_energy"],
                    "exact_absolute_error": entry["exact_absolute_error"],
                    "gradient_norm": entry["gradient_norm"],
                })


def write_estimator_csv(rows, path):

    columns = ("shots_requested", "shots_per_group", "repeat", "energy",
               "error_vs_exact")

    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def write_summary_csv(summaries, path):

    columns = (
        "ansatz", "ansatz_label", "free_parameters", "optimizer",
        "shots_requested", "shots_per_evaluation", "shots_per_group",
        "iterations_budget", "runs", "reached_chemical_accuracy",
        "reached_chemical_accuracy_noisy", "in_physical_sector", "noisy_below_reference", "never_crossed",
        "error_mean", "error_std", "error_min", "error_max", "error_median",
        "noisy_error_mean", "total_shots_mean", "evaluations_mean",
        "crossing_shots_mean", "crossing_shots_std", "spin_squared_mean",
        "wall_seconds_mean",
    )

    with open(path, "w", newline="", encoding="utf-8") as handle:

        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()

        for entry in summaries:
            writer.writerow({
                "ansatz": entry["ansatz"],
                "ansatz_label": entry["ansatz_label"],
                "free_parameters": entry["free_parameters"],
                "optimizer": entry["optimizer"],
                "shots_requested": entry["shots_requested"],
                "shots_per_evaluation": entry["shots_per_evaluation"],
                "shots_per_group": entry["shots_per_group"],
                "iterations_budget": entry["iterations_budget"],
                "runs": entry["runs"],
                "reached_chemical_accuracy":
                    entry["reached_chemical_accuracy"],
                "reached_chemical_accuracy_noisy":
                    entry["reached_chemical_accuracy_noisy"],
                "in_physical_sector": entry["in_physical_sector"],
                "noisy_below_reference": entry["noisy_below_reference"],
                "never_crossed": entry["never_crossed"],
                "error_mean": entry["exact_absolute_error"]["mean"],
                "error_std": entry["exact_absolute_error"]["std"],
                "error_min": entry["exact_absolute_error"]["min"],
                "error_max": entry["exact_absolute_error"]["max"],
                "error_median": entry["exact_absolute_error"]["median"],
                "noisy_error_mean": entry["noisy_absolute_error"]["mean"],
                "total_shots_mean": entry["total_shots"]["mean"],
                "evaluations_mean": entry["energy_evaluations"]["mean"],
                "crossing_shots_mean": entry["crossing_shots"]["mean"],
                "crossing_shots_std": entry["crossing_shots"]["std"],
                "spin_squared_mean": entry["spin_squared"]["mean"],
                "wall_seconds_mean": entry["wall_seconds"]["mean"],
            })


def write_cost_csv(rows, path):

    columns = (
        "ansatz", "optimizer", "shots_per_evaluation", "runs", "crossed",
        "never_crossed", "final_within_tolerance", "shots_to_accuracy_mean",
        "shots_to_accuracy_std", "shots_to_accuracy_min",
        "shots_to_accuracy_max", "total_shots_spent_mean",
    )

    with open(path, "w", newline="", encoding="utf-8") as handle:

        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()

        for entry in rows:
            writer.writerow({
                "ansatz": entry["ansatz"],
                "optimizer": entry["optimizer"],
                "shots_per_evaluation": entry["shots_per_evaluation"],
                "runs": entry["runs"],
                "crossed": entry["crossed"],
                "never_crossed": entry["never_crossed"],
                "final_within_tolerance": entry["final_within_tolerance"],
                "shots_to_accuracy_mean": entry["shots_to_accuracy"]["mean"],
                "shots_to_accuracy_std": entry["shots_to_accuracy"]["std"],
                "shots_to_accuracy_min": entry["shots_to_accuracy"]["min"],
                "shots_to_accuracy_max": entry["shots_to_accuracy"]["max"],
                "total_shots_spent_mean": entry["total_shots_spent"]["mean"],
            })


PLOT_NAME = "noise_vs_cost.png"


def write_plot(record, path) -> bool:
    """Three panels: estimator scaling, optimised error, and cost.

    Returns False if matplotlib is unavailable, so a missing plotting library
    degrades the report rather than failing the experiment.
    """

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False

    experiment_b = record["experiment_b"]
    summaries = record["summaries"]
    cost = record["experiment_c"]

    figure, axes = plt.subplots(1, 3, figsize=(16.5, 5.0))

    # Panel 1: estimator standard deviation vs shots, against 1/sqrt(shots).
    shots = np.array([
        entry["shots_per_evaluation"] for entry in experiment_b["measurements"]
    ], dtype=float)
    measured = np.array([
        entry["measured_std"] for entry in experiment_b["measurements"]
    ])
    predicted = np.array([
        entry["predicted_std"] for entry in experiment_b["measurements"]
    ])

    axis = axes[0]
    axis.loglog(shots, measured, "o-", color="#1f4e79", label="measured std")
    axis.loglog(shots, predicted, "s--", color="#c55a11",
                label="analytic prediction")

    reference = measured[0] * np.sqrt(shots[0] / shots)
    axis.loglog(shots, reference, ":", color="#7f7f7f",
                label=r"$1/\sqrt{\mathrm{shots}}$ through first point")

    axis.axhline(CHEMICAL_ACCURACY, color="#548235", linewidth=1.2,
                 label="chemical accuracy 1.6e-3")
    axis.set_xlabel("shots per energy evaluation")
    axis.set_ylabel("standard deviation of estimate (Ha)")
    axis.set_title(
        f"A. Estimator scaling at fixed parameters\n({REPEATS} repeats each)"
    )
    axis.grid(True, which="both", alpha=0.25)
    axis.legend(fontsize=8)

    # Panel 2: optimised error vs shot budget, per ansatz and optimiser.
    axis = axes[1]

    styles = {
        (UCCSD_TIED, ADAM): ("#1f4e79", "o-"),
        (UCCSD_TIED, SPSA): ("#2e75b6", "^-"),
        (UCCSD_STYLE, ADAM): ("#c55a11", "s--"),
        (UCCSD_STYLE, SPSA): ("#e8a33d", "v--"),
    }

    for ansatz_name in ANSATZE:
        for optimizer_name in OPTIMIZERS:

            points = [
                entry for entry in summaries
                if entry["ansatz"] == ansatz_name
                and entry["optimizer"] == optimizer_name
                and entry["shots_requested"] is not None
            ]

            if not points:
                continue

            x = [entry["shots_per_evaluation"] for entry in points]
            y = [entry["exact_absolute_error"]["mean"] for entry in points]
            error = [entry["exact_absolute_error"]["std"] for entry in points]

            colour, marker = styles[(ansatz_name, optimizer_name)]

            axis.errorbar(
                x, y, yerr=error, fmt=marker, color=colour, capsize=3,
                label=f"{ansatz_name} / {optimizer_name}",
                markersize=5, linewidth=1.3,
            )

            baseline = next(
                (entry for entry in summaries
                 if entry["ansatz"] == ansatz_name
                 and entry["optimizer"] == optimizer_name
                 and entry["shots_requested"] is None), None,
            )

            if baseline is not None:
                axis.axhline(
                    baseline["exact_absolute_error"]["mean"],
                    color=colour, linewidth=0.8, alpha=0.45, linestyle=":",
                )

    axis.axhline(CHEMICAL_ACCURACY, color="#548235", linewidth=1.4,
                 label="chemical accuracy 1.6e-3")
    axis.set_xscale("log")
    axis.set_yscale("log")
    axis.set_xlabel("shots per energy evaluation")
    axis.set_ylabel(r"mean exact $|E - E_0|$ at final parameters (Ha)")
    axis.set_title(
        f"B. Optimised error vs shot budget\n({len(SEEDS)} seeds, "
        f"dotted = noise-free baseline)"
    )
    axis.grid(True, which="both", alpha=0.25)
    axis.legend(fontsize=8)

    # Panel 3: cost to reach chemical accuracy.
    axis = axes[2]

    labels = []
    means = []
    errors = []
    colours = []

    for entry in cost:
        if entry["shots_to_accuracy"]["mean"] is None:
            continue
        labels.append(
            f"{entry['ansatz'].replace('uccsd_', '')}\n{entry['optimizer']}\n"
            f"{entry['shots_per_evaluation']:,}"
        )
        means.append(entry["shots_to_accuracy"]["mean"])
        errors.append(entry["shots_to_accuracy"]["std"] or 0.0)
        colours.append(styles[(entry["ansatz"], entry["optimizer"])][0])

    positions = np.arange(len(labels))

    axis.bar(positions, means, yerr=errors, capsize=3, color=colours,
             alpha=0.85)
    axis.set_xticks(positions)
    axis.set_xticklabels(labels, fontsize=6.5)
    axis.set_yscale("log")
    axis.set_ylabel("total shots to reach 1.6e-3 Ha")
    axis.set_title(
        "C. Cost to chemical accuracy\n(mean over seeds that crossed; "
        "error bar = std)"
    )
    axis.grid(True, axis="y", which="both", alpha=0.25)

    figure.suptitle(
        "QEXP-0004 - finite-shot VQE for H2 / STO-3G. Shot noise only: "
        "no hardware noise model, no quantum-advantage claim.",
        fontsize=9.5,
    )

    figure.tight_layout(rect=(0, 0, 1, 0.95))
    figure.savefig(path, dpi=150)
    plt.close(figure)

    return True


def fmt(value, spec=".3e"):
    """Format a number that may be None or NaN without crashing the report."""

    if value is None:
        return "n/a"
    try:
        if not np.isfinite(value):
            return "n/a"
    except TypeError:
        return str(value)
    return format(value, spec)


def span(values) -> str:
    """"4" when a range is degenerate, "2-4" when it is not."""

    values = list(values)
    low, high = min(values), max(values)

    return f"{low}" if low == high else f"{low}-{high}"


def escape_pipes(text) -> str:
    return str(text).replace("|", chr(92) + "|")


def build_checks(experiment_b, infinite, sectors, determinism,
                 variational) -> list:
    """The six checks, assembled from already-computed details.

    Kept separate from main() so that --report-only rebuilds the check
    text from the saved runs instead of trusting a stale copy."""

    unbiased = all(
        entry["unbiased"] for entry in experiment_b["measurements"]
    )
    variance_agrees = all(
        entry["variance_agrees"] for entry in experiment_b["measurements"]
    )

    checks = [
        {
            "check": 1,
            "name": "Shot estimator is unbiased",
            "passed": bool(unbiased),
            "detail": "; ".join(
                f"{entry['shots_per_evaluation']:,} shots: bias "
                f"{entry['bias']:+.3e} Ha = "
                f"{entry['bias_in_standard_errors']:+.2f} standard errors of "
                f"the mean over {REPEATS} repeats"
                for entry in experiment_b["measurements"]
            ) + f"; tolerance {UNBIASED_SIGMA:.0f} standard errors",
        },
        {
            "check": 2,
            "name": "Measured std matches the analytic prediction",
            "passed": bool(variance_agrees),
            "detail": "; ".join(
                f"{entry['shots_per_evaluation']:,} shots: measured "
                f"{entry['measured_std']:.3e}, predicted "
                f"{entry['predicted_std']:.3e}, ratio {entry['std_ratio']:.3f}"
                for entry in experiment_b["measurements"]
            ) + f"; tolerance {VARIANCE_AGREEMENT_TOLERANCE:.0%}",
        },
        {
            "check": 3,
            "name": "At shots=None the estimator reproduces QEXP-0003",
            "passed": bool(infinite["agrees"]),
            "detail": (
                f"{infinite['compared_runs']} QEXP-0003 runs re-evaluated at "
                f"their own final parameters through the grouped estimator; "
                f"max difference {infinite['max_difference']:.3e} Ha, "
                f"tolerance {EXACT_AGREEMENT_TOLERANCE:.0e}"
            ),
        },
        {
            "check": 4,
            "name": "Every final state has <N> = 2 and <S^2> = 0",
            "passed": bool(sectors["passed"]),
            "detail": (
                f"{sectors['offender_count']} of "
                f"{sum(entry['runs'] for entry in sectors['by_ansatz'].values())} runs "
                f"outside the sector at tolerance {SECTOR_TOLERANCE:.0e}. "
                + "; ".join(
                    f"{name}: {value['offenders']}/{value['runs']} offenders, "
                    f"max |<N>-2| {value['max_particle_number_error']:.2e}, "
                    f"max <S^2> {value['max_spin_squared']:.2e}"
                    for name, value in sectors["by_ansatz"].items()
                )
            ),
        },
        {
            "check": 5,
            "name": "Fixed seeds give bitwise identical results",
            "passed": bool(determinism["passed"]),
            "detail": "; ".join(
                f"{entry['configuration']}: "
                f"{entry['distinct_energies']} distinct energy over "
                f"{entry['repeats']} repeats"
                for entry in determinism["configurations"]
            ),
        },
        {
            "check": 6,
            "name": "Noisy energies below E0 are fluctuations, not violations",
            "passed": bool(variational["passed"]),
            "detail": (
                f"{variational['noisy_below_reference_count']} of "
                f"{variational['total_runs']} runs ended with a noisy energy "
                f"below E0 (lowest margin "
                f"{variational['worst_noisy_margin']:+.3e} Ha); the exact "
                f"energy at those same parameters violated the bound in "
                f"{variational['exact_violation_count']} runs. Noisy-minus-"
                f"exact deviation in predicted sigma over all "
                f"{variational['sampled_runs']} sampled runs: mean "
                f"{fmt(variational['deviation_in_sigma_all_runs']['mean'], '+.2f')}"
                f", std "
                f"{fmt(variational['deviation_in_sigma_all_runs']['std'], '.2f')}"
                f" (expected 0 and 1); over the below-E0 subset alone, which "
                f"is conditioned on a downward fluctuation, mean "
                f"{fmt(variational['deviation_in_sigma']['mean'], '+.2f')}, "
                f"std {fmt(variational['deviation_in_sigma']['std'], '.2f')}"
            ),
        },
    ]

    return checks

def write_report(record, config, path):

    frozen = record["frozen_reference"]
    summaries = record["summaries"]
    experiment_b = record["experiment_b"]
    cost = record["experiment_c"]
    checks = record["checks"]
    details = record["check_details"]
    environment = record["environment"]
    resources = record["resources"]

    memory = resources["system_memory"] or {}

    group_rows = "\n".join(
        f"| {entry['group']} | {entry['terms']} | "
        f"`{', '.join(entry['pauli_words'])}` | "
        f"{entry['absolute_coefficient_sum']:.4f} |"
        for entry in record["measurement_groups"]
    )

    b_rows = "\n".join(
        f"| {entry['shots_per_evaluation']:,} | {entry['shots_per_group']:,} | "
        f"{entry['measured_mean']:.9f} | {fmt(entry['bias'])} | "
        f"{entry['bias_in_standard_errors']:+.2f} | "
        f"{fmt(entry['measured_std'])} | {fmt(entry['predicted_std'])} | "
        f"{entry['std_ratio']:.3f} | "
        f"{'yes' if entry['measured_std'] < CHEMICAL_ACCURACY else 'no'} |"
        for entry in experiment_b["measurements"]
    )

    a_rows = "\n".join(
        f"| {entry['ansatz']} | {entry['free_parameters']} | "
        f"{entry['optimizer']} | "
        f"{'exact' if entry['shots_requested'] is None else format(entry['shots_per_evaluation'], ',')} | "
        f"{fmt(entry['exact_absolute_error']['mean'])} | "
        f"{fmt(entry['exact_absolute_error']['std'])} | "
        f"{fmt(entry['exact_absolute_error']['min'])} | "
        f"{fmt(entry['exact_absolute_error']['max'])} | "
        f"{entry['reached_chemical_accuracy']}/{entry['runs']} | "
        f"{entry['reached_chemical_accuracy_noisy']}/{entry['runs']} | "
        f"{entry['in_physical_sector']}/{entry['runs']} | "
        f"{fmt(entry['spin_squared']['mean'])} | "
        f"{fmt(entry['total_shots']['mean'], ',.0f')} |"
        for entry in summaries
    )

    cost_rows = "\n".join(
        f"| {entry['ansatz']} | {entry['optimizer']} | "
        f"{entry['shots_per_evaluation']:,} | "
        f"{entry['crossed']}/{entry['runs']} | "
        f"{entry['final_within_tolerance']}/{entry['runs']} | "
        f"{fmt(entry['shots_to_accuracy']['mean'], ',.0f')} | "
        f"{fmt(entry['shots_to_accuracy']['std'], ',.0f')} | "
        f"{fmt(entry['shots_to_accuracy']['min'], ',.0f')} | "
        f"{fmt(entry['shots_to_accuracy']['max'], ',.0f')} | "
        f"{entry['never_crossed']} |"
        for entry in cost
    )

    check_rows = "\n".join(
        f"| {entry['check']} | {escape_pipes(entry['name'])} | "
        f"{'PASS' if entry['passed'] else 'FAIL'} | "
        f"{escape_pipes(entry['detail'])} |"
        for entry in checks
    )

    sector_rows = "\n".join(
        f"| {name} | {value['runs']} | {value['offenders']} | "
        f"{fmt(value['max_particle_number_error'])} | "
        f"{fmt(value['mean_spin_squared'])} | "
        f"{fmt(value['max_spin_squared'])} |"
        for name, value in details["sectors"]["by_ansatz"].items()
    )

    determinism_rows = "\n".join(
        f"| `{entry['configuration']}` | {entry['repeats']} | "
        f"{entry['distinct_energies']} | "
        f"{entry['noisy_energies'][0]:.15f} | "
        f"{'yes' if entry['bitwise_identical'] else 'NO'} |"
        for entry in details["determinism"]["configurations"]
    )

    fluctuation_rows = "\n".join(
        f"| `{entry['run_id']}` | {entry['noisy_final_energy']:.9f} | "
        f"{entry['noisy_margin']:+.3e} | {entry['exact_final_energy']:.9f} | "
        f"{entry['exact_margin']:+.3e} | "
        f"{fmt(entry['predicted_standard_error'])} |"
        for entry in details["variational"]["examples"]
    ) or "| _none_ | | | | | |"

    lbfgsb_noisy = [
        run for run in record["lbfgsb_runs"]
        if run["experiment"] == "A-lbfgsb"
    ]
    lbfgsb_exact = [
        run for run in record["lbfgsb_runs"]
        if run["experiment"] == "A-lbfgsb-exact"
    ]

    lbfgsb_rows = "\n".join(
        f"| {run['seed']} | {run['iterations_run']} | "
        f"{run['energy_evaluations']:,} | "
        f"{fmt(run['noisy_absolute_error'])} | "
        f"{'yes' if run['noisy_absolute_error'] < CHEMICAL_ACCURACY else 'no'} | "
        f"{fmt(run['exact_absolute_error'])} | "
        f"{'yes' if run['reached_chemical_accuracy'] else 'no'} | "
        f"{escape_pipes(run['scipy_message'][:48])} |"
        for run in lbfgsb_noisy
    )

    spin_rows = "\n".join(
        f"| `{entry['construction']}` | {entry['description']} | "
        f"{fmt(entry['max_spin_squared'])} | "
        f"{fmt(entry['mean_spin_squared'])} | "
        f"{'**yes**' if entry['spin_pure'] else 'no'} |"
        for entry in record["spin_diagnostic"]["summary"]
    )

    tied = [entry for entry in summaries if entry["ansatz"] == UCCSD_TIED]
    untied = [entry for entry in summaries if entry["ansatz"] == UCCSD_STYLE]

    tied_sector = details["sectors"]["by_ansatz"][UCCSD_TIED]
    untied_sector = details["sectors"]["by_ansatz"][UCCSD_STYLE]

    tied_plain_spin = next(
        entry for entry in record["spin_diagnostic"]["summary"]
        if entry["construction"] == UCCSD_TIED_PLAIN
    )

    if details["sectors"]["passed"]:
        sector_commentary = "All runs stayed in the physical sector."
    else:
        sector_commentary = (
            "**Check 4 fails, and the split is the result.** The tied ansatz "
            "holds the singlet exactly; the original 3-parameter version does "
            "not. Both conserve electron number exactly \u2014 every "
            "excitation gate is particle-number preserving \u2014 so the "
            "failure is entirely in \u27e8S\u00b2\u27e9, and it is entirely "
            "in the untied variant.\n\n"
            "The cause is the gate, not the amplitudes. `uccsd_style` uses "
            "bare `SingleExcitation` rotations on wires (0,2) and (1,3), "
            "which omit the Jordan-Wigner Z parity string on the "
            "spin-orbital between them; the spin-adaptation diagnostic above "
            "shows that tying the amplitudes while keeping that gate gives "
            "\u27e8S\u00b2\u27e9 up to "
            f"{fmt(tied_plain_spin['max_spin_squared'])}, no better than "
            "leaving them independent. What shot noise adds is permanence: "
            "in QEXP-0003 the contamination was visible only in runs stopped "
            "early, because it scales with the single-excitation amplitudes "
            "and those vanish at the H2 optimum by Brillouin's theorem. "
            "Under sampling noise no run ever sits exactly at the optimum, "
            "so the amplitudes never quite reach zero and the contamination "
            "never quite disappears."
        )

    # The smallest sampled budget whose measured estimator std is already
    # below chemical accuracy, and the smallest optimised budget that got
    # every seed inside it.
    estimator_threshold = next(
        (entry["shots_per_evaluation"]
         for entry in experiment_b["measurements"]
         if entry["measured_std"] < CHEMICAL_ACCURACY), None,
    )

    # Interpolated rather than grid-snapped: the shot count at which the
    # estimator's own standard error equals chemical accuracy, from the
    # analytic Pauli variances. sigma scales as 1/sqrt(shots), so this is
    # exact given the variance model that check 2 validated.
    reference_measurement = experiment_b["measurements"][0]
    estimator_threshold_exact = int(round(
        reference_measurement["shots_per_evaluation"]
        * (reference_measurement["predicted_std"] / CHEMICAL_ACCURACY) ** 2
    ))

    optimised_threshold = {}

    for ansatz_name in ANSATZE:
        for optimizer_name in OPTIMIZERS:
            hits = []
            for field in (
                "reached_chemical_accuracy",
                "reached_chemical_accuracy_noisy",
            ):
                hits.append(next(
                    (entry["shots_per_evaluation"] for entry in summaries
                     if entry["ansatz"] == ansatz_name
                     and entry["optimizer"] == optimizer_name
                     and entry["shots_requested"] is not None
                     and entry[field] == entry["runs"]),
                    None,
                ))
            optimised_threshold[(ansatz_name, optimizer_name)] = tuple(hits)

    threshold_rows = "\n".join(
        f"| {ansatz_name} | {optimizer_name} | "
        f"{('%s' % format(values[0], ',')) if values[0] else 'not reached at 100,000'} | "
        f"{('%s' % format(values[1], ',')) if values[1] else 'not reached at 100,000'} |"
        for (ansatz_name, optimizer_name), values
        in optimised_threshold.items()
    )

    measured = np.array([
        entry["measured_std"] for entry in experiment_b["measurements"]
    ])
    shot_values = np.array([
        entry["shots_per_evaluation"] for entry in experiment_b["measurements"]
    ], dtype=float)

    slope = float(np.polyfit(np.log(shot_values), np.log(measured), 1)[0])

    report = f"""# {record['experiment']} — Finite-Shot VQE for H2: Noise vs Cost

**Project:** OTODUS QUANTARA
**Engine:** quantum-engine-0
**Status:** {f'Completed — all {len(checks)} checks passed' if record['all_checks_passed'] else f"Completed — {sum(1 for entry in checks if not entry['passed'])}/{len(checks)} checks failed (check {', '.join(str(entry['check']) for entry in checks if not entry['passed'])}), reported in full below"}
**Generated:** {record['generated_utc']}
**Artifacts:** `results/vqe_runs.csv`, `results/convergence_traces.csv`, `results/estimator_repeats.csv`, `results/summary_experiment_a.csv`, `results/shot_cost_curve.csv`, `results/{PLOT_NAME}`, `results/vqe_results.json`, `results/experiment_config.json`

This report is generated by `scripts/run_qexp0004.py`. Every number below was
computed by the run that wrote it.

## Scope, stated plainly

**This is a noiseless-hardware shot-noise simulation only.** State
preparation is exact. The single error source is finite sampling of
measurement outcomes. There is **no hardware noise model**: no decoherence, no
gate infidelity, no readout error, no crosstalk and no connectivity
constraint. Those errors do not shrink as the shot count grows, so everything
below is an optimistic bound on device behaviour rather than a prediction of
it.

**No quantum advantage is demonstrated or claimed.** The H2 / STO-3G
Hamiltonian is a {2 ** config['qubits']}×{2 ** config['qubits']} matrix that QEXP-0001 diagonalised exactly. The
purpose here is to measure the statistical cost of the variational route to an
answer already known.

## Hypothesis and outcome

> With a shot-based estimator, the error of the converged UCCSD energy scales
> roughly as 1/sqrt(shots), and chemical accuracy is reached at some shot
> budget that we measure rather than assume.

| Claim | Outcome |
|---|---|
| Estimator error falls as 1/sqrt(shots) | **Held.** Fitted log-log slope of the measured standard deviation over {len(shot_values)} budgets is **{slope:.3f}** against the predicted −0.5 |
| Measured spread matches the analytic Pauli variances | **Held.** Measured/predicted standard deviation ratios: {', '.join(f"{entry['std_ratio']:.3f}" for entry in experiment_b['measurements'])} |
| Chemical accuracy is reached at a measured budget | **Measured, not assumed.** A single energy evaluation reaches a standard error of 1.6e-3 Ha at **{estimator_threshold_exact:,}** shots, interpolated from the validated variance model ({f'{estimator_threshold:,}' if estimator_threshold else 'above 100,000'} on the tested grid); the budget at which *every* seed of an optimised run finishes inside 1.6e-3 is given below |

### Shot budget at which every seed finished within chemical accuracy

Two columns, because they answer different questions. "Exact" judges each run
by the true energy at its final parameters — an oracle no hardware has.
"Self-reported" judges it by the noisy number the run itself produced, which
is all a real experiment would know.

| Ansatz | Optimiser | Shots/eval — exact | Shots/eval — self-reported |
|---|---|---:|---:|
{threshold_rows}

### Headline

The 1/sqrt(shots) scaling holds **for the estimator**, and the analytic
variance model predicts the spread to within {max(abs(entry['std_ratio'] - 1) for entry in experiment_b['measurements']) * 100:.0f}%. The cost is the
finding: a single energy evaluation needs {estimator_threshold_exact:,} shots to reach a
1.6e-3 Ha standard error, a full optimisation needs hundreds of evaluations on
top of that, and the cheapest route to the threshold cost
{fmt(min((entry['shots_to_accuracy']['mean'] for entry in cost if entry['shots_to_accuracy']['mean']), default=float('nan')), ',.0f')} shots against
{fmt(max((entry['shots_to_accuracy']['mean'] for entry in cost if entry['shots_to_accuracy']['mean']), default=float('nan')), ',.0f')} for the most expensive.

**The scaling does not carry over to the optimised energy, and that is the
main result.** 1/sqrt(shots) is a property of the estimator at fixed
parameters, which Experiment B measures directly. The error of an *optimised*
run is the sum of that sampling error and the optimiser's own convergence
error, and the second does not shrink with shots at all. Three of the four
ansatz/optimiser arms leave the noise-limited regime before 100,000 shots:
`uccsd_style` + SPSA is the clearest case, flat at
{fmt(next(e['exact_absolute_error']['mean'] for e in summaries if e['ansatz'] == UCCSD_STYLE and e['optimizer'] == SPSA and e['shots_requested'] == 10_000))} and
{fmt(next(e['exact_absolute_error']['mean'] for e in summaries if e['ansatz'] == UCCSD_STYLE and e['optimizer'] == SPSA and e['shots_requested'] == 100_000))} Ha across a
tenfold budget increase, against its own noise-free floor of
{fmt(next(e['exact_absolute_error']['mean'] for e in summaries if e['ansatz'] == UCCSD_STYLE and e['optimizer'] == SPSA and e['shots_requested'] is None))} Ha. Those extra shots bought
nothing. Reading a 1/sqrt(shots) law off optimised energies would be reading
the pre-registered iteration budget, not the physics.

**A run cannot tell whether it succeeded.** Judged by the exact energy at
their final parameters, {sum(e['reached_chemical_accuracy'] for e in summaries if e['shots_requested'] == 1_000)} of
{sum(e['runs'] for e in summaries if e['shots_requested'] == 1_000)} runs at 1,000 shots per evaluation reached chemical
accuracy. Judged by the noisy energy each run actually reported — the only
number hardware would have — just
{sum(e['reached_chemical_accuracy_noisy'] for e in summaries if e['shots_requested'] == 1_000)} of
{sum(e['runs'] for e in summaries if e['shots_requested'] == 1_000)} did, because the per-evaluation standard error there is
{fmt(experiment_b['measurements'][0]['measured_std'])} Ha, {experiment_b['measurements'][0]['measured_std'] / CHEMICAL_ACCURACY:.1f}x the threshold being tested. Every
success count in this report is therefore given twice, and the two must not be
conflated.

The singlet-adapted ansatz is exactly spin-pure and the original is not:
⟨S²⟩ stays at {fmt(tied_sector['max_spin_squared'])} across all {tied_sector['runs']} tied runs, while the 3-parameter
version drifts to a mean ⟨S²⟩ of {fmt(untied_sector['mean_spin_squared'])} and leaves the singlet sector in
{untied_sector['offenders']} of {untied_sector['runs']} runs. In QEXP-0003 that defect was a ~1e-6 residual
visible only in runs stopped early; under sampling noise no run is ever
exactly at the optimum, so it becomes a permanent feature.

**This corrects the mechanism QEXP-0003 gave for that residual.** That report
attributed it to the two single-excitation amplitudes being independent. The
diagnostic below shows that tying them is *not sufficient*: `SingleExcitation`
is a bare Givens rotation on its two wires and is the Jordan-Wigner image of a
fermionic excitation only when those wires are adjacent. For 0→2 and 1→3 there
is an intervening spin-orbital whose Z parity string is missing, and with that
omission the state carries ⟨S²⟩ of order 1e-1 **even at equal amplitudes**.
Spin purity needs the tie *and* `FermionicSingleExcitation`. QEXP-0003's
numbers are unaffected - its residuals really do track distance from the
optimum, because the contamination scales with the single amplitudes and those
go to zero for H2 - but its explanation of the cause was wrong.

## System and frozen reference

Reference energies are **loaded**, not recomputed, from QEXP-0001. The script
refuses to run if that artifact is missing.

| Item | Value |
|---|---|
| Source | `{frozen['source']}` |
| QEXP-0001 generated | {frozen['generated_utc']} |
| Molecule / geometry | H2, H at (0,0,0) and (0,0,{frozen['geometry']['bond_length']}) Å |
| Basis / integrals | {frozen['basis'].upper()} / `method="{frozen['method']}"` |
| Mapping | {frozen['mapping']} |
| Qubits | {config['qubits']} |
| E_HF (frozen) | {frozen['energy_hartree_fock']:.12f} Ha |
| **E₀ (frozen)** | **{frozen['energy_exact_ground_state']:.12f} Ha** |
| Simulator | `{config['device']}`, seeded per run |

## Measurement decomposition

The Hamiltonian has {config['hamiltonian_terms']} terms. The identity term is split off as a
constant worth {record['identity_offset']:.12f} Ha: it costs no shots and has zero variance.
The remaining {config['pauli_terms']} Pauli words partition into **{config['measurement_groups']} qubit-wise commuting
groups**, so one energy evaluation is {config['measurement_groups']} circuit executions and the shot
budget is split uniformly, {config['measurement_groups']} ways.

| Group | Terms | Pauli words | Σ\\|c\\| |
|---:|---:|---|---:|
{group_rows}

Two consequences worth stating. First, the samples **within** a group are
shared, so that group's estimator is a mean of the single random variable
Σᵢcᵢ Pᵢ and its variance includes the covariances between those Paulis; the
analytic prediction below uses that shared-sample model, and check 2 tests it.
Second, uniform allocation is not optimal — group {max(range(len(record['measurement_groups'])), key=lambda i: record['group_variances'][i])} carries the largest
variance and would deserve more shots — so these costs are an upper bound for
this grouping.

## Spin adaptation — which fix actually works

Exact statevector evaluation over a {len(record['spin_diagnostic']['grid'])}×{len(record['spin_diagnostic']['grid'])} grid of (θ_double, θ_single), costing no
shots. The untied construction is given a deliberate 20% mismatch between its
alpha and beta amplitudes, which is the situation shot noise creates.

| Construction | What it changes | max ⟨S²⟩ over grid | mean ⟨S²⟩ | Spin-pure? |
|---|---|---:|---:|---|
{spin_rows}

Only the third is spin-pure, and it is pure at **every** grid point rather
than just near the optimum. Tying the amplitudes while keeping the bare
`SingleExcitation` gate does not help: on this grid it is marginally *worse*
than leaving them unequal ({fmt(record['spin_diagnostic']['summary'][1]['max_spin_squared'])} against {fmt(record['spin_diagnostic']['summary'][0]['max_spin_squared'])} max ⟨S²⟩). The
parity string, not the tie, is what buys spin purity here; the tie is needed
as well, but only once the gate is the right one. Full grid in
`results/spin_adaptation.csv`.

## Design

| Setting | Value |
|---|---|
| Ansatze | `{UCCSD_TIED}` (singlet-adapted, 2 free parameters, 3 gates) and `{UCCSD_STYLE}` (3 free parameters, 3 gates) |
| Initial state | Hartree-Fock, `{config['hf_state']}` |
| Initialisation | `{SMALL_RANDOM_INIT}`, N(0, 0.1) |
| Shot budgets | exact (shots=None), {', '.join(format(value, ',') for value in SHOT_SETTINGS if value)} per energy evaluation |
| Optimisers | Adam (step {ADAM_STEPSIZE}, parameter-shift gradients) and SPSA (a={SPSA_A}, c={SPSA_C}, α={SPSA_ALPHA}, γ={SPSA_GAMMA}) |
| Iteration budgets | Adam {ADAM_ITERATIONS}, SPSA {SPSA_ITERATIONS} — **pre-registered**, fixed from a noise-free probe |
| Seeds | {len(SEEDS)} per cell: {', '.join(str(seed) for seed in SEEDS)} |
| Total experiment A runs | {record['experiment_a_runs']} |

Budgets were fixed before the sweep so that the exact case converges well
inside chemical accuracy. A budget that only just reached 1.6e-3 without noise
would make the iteration count, not the shot count, the binding constraint and
the hypothesis untestable.

The gradient needs comment. `SingleExcitation` and `DoubleExcitation` have
parameter frequencies (½, 1), so the **four-term** shift rule applies, not the
two-term rule used for `RY`. One Adam gradient therefore costs 4 × 3 gates =
12 energy evaluations against SPSA's 2, whatever the parameter count. The
rules are read from PennyLane rather than written into this engine. For the
tied ansatz a free parameter feeds two gates, so the gradient is assembled
through the chain rule `dE/dfree = Σᵢ M[i,j] dE/dgateᵢ`; shifting the shared
free parameter directly would be wrong.

## Experiment B — the estimator alone, at fixed parameters

Parameters are held at QEXP-0003's best converged point
(`{experiment_b['source_run']}`, θ = {[round(value, 9) for value in experiment_b['gate_parameters']]}), whose exact energy is
{experiment_b['exact_energy']:.12f} Ha. Nothing moves, so everything measured is sampling error.
{REPEATS} independent repeats per budget.

| Shots/eval | Shots/group | Mean (Ha) | Bias (Ha) | Bias (σ of mean) | Measured std | Predicted std | Ratio | std < 1.6e-3? |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
{b_rows}

Total single-shot variance across groups: {experiment_b['total_group_variance']:.6f} Ha², distributed as
{', '.join(f'{value:.5f}' for value in experiment_b['group_variances'])} over the {config['measurement_groups']} groups.

The fitted log-log slope of measured standard deviation against shots is
**{slope:.3f}**, against the −0.5 that sampling theory requires. That is the
hypothesis's central claim, and it holds.

## Experiment A — optimisation under shot noise

The reported error is the **exact** energy at each run's final parameters, not
the noisy estimate the optimiser saw. Both are in `results/vqe_runs.csv`; the
exact value is what "did this run find the ground state" means, and the noisy
one is what a real experiment would have reported.

| Ansatz | Params | Optimiser | Shots/eval | mean \\|ΔE\\| | std | min | max | ≤1.6e-3 exact | ≤1.6e-3 self-reported | in sector | mean ⟨S²⟩ | mean total shots |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{a_rows}

Energies in Hartree. "in sector" counts runs whose final state has 2 electrons
*and* ⟨S²⟩ = 0 within {SECTOR_TOLERANCE:.0e}.

### L-BFGS-B as a documented failure case

L-BFGS-B was run on the noisy estimator to record how it fails, not to assert
that it would. It builds a curvature model from gradient differences and runs
line searches, both of which assume that re-evaluating the objective at the
same point returns the same number.

| Seed | Iterations | Energy evaluations | self-reported \\|ΔE\\| | ≤1.6e-3 | exact \\|ΔE\\| | ≤1.6e-3 | scipy message |
|---:|---:|---:|---:|---|---:|---|---|
{lbfgsb_rows}

**It fails, and the failure is a premature stop.** Every noisy run terminated
after {span(run['iterations_run'] for run in lbfgsb_noisy)} iterations reporting
`CONVERGENCE: RELATIVE REDUCTION OF F <= FACTR*EPSMCH` — scipy saw the
objective stop improving, because sampling noise of order
{fmt(float(np.mean([run['predicted_standard_error'] for run in lbfgsb_noisy])))} Ha per evaluation swamps the real
improvement long before the minimum. On its own reported energy it reached
chemical accuracy in only
{sum(1 for run in lbfgsb_noisy if run['noisy_absolute_error'] < CHEMICAL_ACCURACY)}/{len(lbfgsb_noisy)} runs, mean error
{fmt(float(np.mean([run['noisy_absolute_error'] for run in lbfgsb_noisy])))} Ha, worst
{fmt(max(run['noisy_absolute_error'] for run in lbfgsb_noisy))} Ha.

The contrast is the point. The identical configuration with **exact**
gradients stopped after the same
{span(run['iterations_run'] for run in lbfgsb_exact)} iterations and the same
scipy message, but landed at a mean error of
{fmt(float(np.mean([run['exact_absolute_error'] for run in lbfgsb_exact])))} Ha —
{float(np.mean([run['noisy_absolute_error'] for run in lbfgsb_noisy]) / np.mean([run['exact_absolute_error'] for run in lbfgsb_exact])):.1e}x
better for the same iteration count. The optimiser is not at fault; the
assumption it rests on is.

Two caveats on how harsh this test is. First, scipy was given an **analytic
parameter-shift Jacobian**, not finite differences of the sampled objective,
so this is the *gentler* of the two failure modes. With scipy's default
finite-difference step of 1.49e-8 the gradient is not merely noisy but
meaningless: measured at a representative point it returns +6.4e+04 where the
true gradient is -1.0e-01, wrong by six orders of magnitude and in the wrong
direction, because the step is far smaller than the noise. That is pinned by
`test_finite_difference_gradients_are_destroyed_by_shot_noise`. Second, the
exact-oracle column uses an energy no hardware can see; a real run would have
only the self-reported column.

## Experiment C — cost to chemical accuracy

Shots consumed before the exact energy first came within 1.6e-3 Ha of E₀,
reported as a distribution over the {len(SEEDS)} seeds. Runs that never crossed are
counted, not dropped.

| Ansatz | Optimiser | Shots/eval | crossed | final within | mean | std | min | max | never crossed |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
{cost_rows}

**This figure uses an exact oracle no hardware has.** It is the cumulative
shot count at the iteration where the *true* energy first entered the
tolerance band, which the simulator can see for free and a device cannot.
Deciding when to stop on a real machine costs shots of its own, so these
numbers are a lower bound on a real protocol and a diagnostic of the
optimiser, not a recipe.

![Noise versus cost]({PLOT_NAME})

## Validation checks

| # | Check | Result | Detail |
|---|---|---|---|
{check_rows}

### Check 4 — electron number and spin, by ansatz

| Ansatz | Runs | Offenders | max \\|⟨N⟩−2\\| | mean ⟨S²⟩ | max ⟨S²⟩ |
|---|---:|---:|---:|---:|---:|
{sector_rows}

{sector_commentary}


### Check 5 — determinism

| Configuration | Repeats | Distinct energies | First noisy energy (Ha) | Identical |
|---|---:|---:|---:|---|
{determinism_rows}

Reproducibility here is not automatic: it requires the sampling device to be
seeded per run and SPSA's perturbation directions to come from a seeded
generator. Both are.

### Check 6 — noisy energies below E₀

{details['variational']['noisy_below_reference_count']} of {details['variational']['total_runs']} runs ended with a **noisy** energy below the exact ground
state, the lowest by {fmt(details['variational']['worst_noisy_margin'])} Ha. That is expected and is not a
variational violation: a sampled energy is a mean of random variables with a
two-sided distribution, so it falls below the true value roughly half the time
whenever the parameters are close to optimal.

The final readout is one fresh evaluation at the converged parameters, so its
deviation from the exact energy there should be a fair draw: mean 0, standard
deviation 1, in units of the predicted standard error. Over all
{details['variational']['sampled_runs']} sampled runs it is mean
{fmt(details['variational']['deviation_in_sigma_all_runs']['mean'], '+.2f')}, std
{fmt(details['variational']['deviation_in_sigma_all_runs']['std'], '.2f')}, which is a fourth
independent confirmation of the variance model.

Over the below-E₀ subset alone the same quantity is mean
{fmt(details['variational']['deviation_in_sigma']['mean'], '+.2f')}, std
{fmt(details['variational']['deviation_in_sigma']['std'], '.2f')}. That is **not** a bias: the
subset is defined by having fluctuated downward, so a negative mean and a
narrow spread follow by construction. It is recorded to make the selection
explicit, not as a property of the estimator.

What would be a real violation is the **exact** energy at those parameters
falling below E₀. That happened in {details['variational']['exact_violation_count']} runs.

| Run | Noisy E (Ha) | Noisy margin | Exact E (Ha) | Exact margin | Predicted σ |
|---|---:|---:|---:|---:|---:|
{fluctuation_rows}

## Limitations

1. **Shot noise only.** No hardware noise model of any kind. Decoherence,
   gate error and readout error do not average away with more shots, so the
   shot budgets here are optimistic bounds, not device estimates.
2. **No quantum advantage is demonstrated or claimed.** The problem is a
   {2 ** config['qubits']}×{2 ** config['qubits']} matrix, already solved exactly in QEXP-0001.
3. **The cost figures use an exact stopping oracle.** See experiment C above.
   A device-realisable protocol would spend extra shots deciding when to stop
   and would stop at the wrong time sometimes.
4. **Uniform shot allocation across groups.** Variance-weighted allocation
   would reach the same accuracy for fewer shots. The group variances needed
   to do it are reported above but not used.
5. **Pre-registered, untuned optimiser settings.** The Adam step size
   {ADAM_STEPSIZE} and the SPSA schedule were fixed before the sweep. A poor
   fixed setting is indistinguishable in these results from a hard landscape.
6. **Same integrals throughout.** PennyLane's differentiable Hartree-Fock
   (`method="dhf"`), as in QEXP-0001 to QEXP-0003. Still no PySCF cross-check.
7. **One molecule, one geometry, minimal basis.** H2 at {frozen['geometry']['bond_length']} Å in STO-3G, where a
   single double excitation spans the exact ground state. The shot costs of a
   system with many more Pauli terms would be far higher, and the term count
   grows as O(N⁴) in orbitals.
8. **The tie is specific to a closed-shell singlet.** The singlet-adapted
   ansatz is the right fix here and the wrong one for an open-shell or
   spin-broken target.

## Environment and resources

| Item | Value |
|---|---|
| Python | {environment['python']} ({environment['python_implementation']}) |
| Platform | {environment['platform']} |
| Interpreter | `{environment['executable']}` |
| PennyLane | {environment['pennylane']} |
| numpy / scipy / matplotlib | {environment['numpy']} / {environment['scipy']} / {environment['matplotlib']} |
| Device | `{config['device']}` |
| Total shots consumed | {record['total_shots_consumed']:,} |
| Wall time (whole experiment) | {resources['wall_seconds']:.1f} s ({resources['wall_seconds'] / 60:.1f} min) |
| Process RSS peak (sampled) | {fmt(resources['process_rss_peak_sampled_mb'], '.1f')} MB |
| System memory | {fmt(memory.get('total_gb'), '.2f')} GB total, {fmt(memory.get('available_gb'), '.2f')} GB available at end |

## Reproduce

```
.venv\\Scripts\\python.exe quantum-engine-0/experiments/QEXP-0004-finite-shot-vqe/scripts/run_qexp0004.py
.venv\\Scripts\\python.exe quantum-engine-0/tests/test_qexp0004.py
```

`--report-only` regenerates this report from the saved artifacts without
repeating the sweep.
"""

    path.write_text(report, encoding="utf-8")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


RESULTS_JSON = "vqe_results.json"
CONFIG_JSON = "experiment_config.json"


def build_config(record, geometry, frozen, qubits, hf_state, resources):

    return {
        "experiment": EXPERIMENT_ID,
        "title": "Finite-shot VQE for H2: noise vs cost",
        "generated_utc": record["generated_utc"],
        "engine": "quantum-engine-0",
        "molecule": "H2",
        "geometry": geometry.as_record(),
        "basis": frozen["basis"],
        "method": frozen["method"],
        "mapping": MAPPING,
        "qubits": qubits,
        "electrons": ELECTRONS,
        "hf_state": [int(value) for value in hf_state],
        "device": record["device"]["name"],
        "hamiltonian_terms": record["hamiltonian_terms"],
        "pauli_terms": record["pauli_terms"],
        "measurement_groups": record["device"]["measurement_groups"],
        "grouping": "qubit-wise commuting (rlf)",
        "shot_allocation": "uniform across groups",
        "shot_noise": True,
        "hardware_noise_model": None,
        "exact_statevector_preparation": True,
        "quantum_hardware_used": False,
        "quantum_advantage_claimed": False,
        "cross_validated_with_pyscf": False,
        "ansatze": list(ANSATZE),
        "optimizers": {
            ADAM: {
                "stepsize": ADAM_STEPSIZE,
                "iterations": ADAM_ITERATIONS,
                "gradient": "parameter-shift (four-term for excitations)",
            },
            SPSA: {
                "iterations": SPSA_ITERATIONS,
                "a": SPSA_A, "c": SPSA_C,
                "alpha": SPSA_ALPHA, "gamma": SPSA_GAMMA,
            },
            LBFGSB: {
                "iterations": LBFGSB_ITERATIONS,
                "role": "documented failure case",
                "shots": LBFGSB_SHOTS,
            },
        },
        "shot_settings": list(SHOT_SETTINGS),
        "seeds": list(SEEDS),
        "initialisation": SMALL_RANDOM_INIT,
        "experiment_b_repeats": REPEATS,
        "tolerances": {
            "chemical_accuracy": CHEMICAL_ACCURACY,
            "sector": SECTOR_TOLERANCE,
            "exact_agreement": EXACT_AGREEMENT_TOLERANCE,
            "variance_agreement": VARIANCE_AGREEMENT_TOLERANCE,
            "unbiased_sigma": UNBIASED_SIGMA,
        },
        "frozen_reference_source": frozen["source"],
        "frozen_reference_recomputed": False,
        "qexp0003_source": (
            "quantum-engine-0/experiments/QEXP-0003-statevector-vqe/"
            "results/vqe_results.json"
        ),
        "test_set_used": False,
        "environment": record["environment"],
        "resources": resources,
    }


def regenerate_report():
    """Rebuild the report from saved artifacts, without rerunning anything."""

    with open(RESULTS_DIR / RESULTS_JSON, encoding="utf-8") as handle:
        record = json.load(handle)

    with open(RESULTS_DIR / CONFIG_JSON, encoding="utf-8") as handle:
        config = json.load(handle)

    # Recompute everything that is *derived* from the saved runs, so a prose
    # or table change here never depends on the sweep being rerun. The runs
    # themselves are never recomputed and never resampled.
    record["summaries"] = summarise_a(record["runs"])

    record["check_details"]["variational"] = check_variational(
        record["runs"] + record["lbfgsb_runs"],
        record["frozen_reference"]["energy_exact_ground_state"],
    )

    record["checks"] = build_checks(
        record["experiment_b"],
        record["check_details"]["infinite_shot_limit"],
        record["check_details"]["sectors"],
        record["check_details"]["determinism"],
        record["check_details"]["variational"],
    )

    record["all_checks_passed"] = all(
        entry["passed"] for entry in record["checks"]
    )

    write_summary_csv(
        record["summaries"], RESULTS_DIR / "summary_experiment_a.csv"
    )

    write_plot(record, RESULTS_DIR / PLOT_NAME)
    write_report(record, config, EXPERIMENT_DIR / "QEXP-0004_REPORT.md")

    print(f"report regenerated from {RESULTS_DIR / RESULTS_JSON}")

    return 0 if record["all_checks_passed"] else 1


def main() -> int:

    if "--report-only" in sys.argv:
        return regenerate_report()

    start = time.perf_counter()

    rss_samples = [process_rss_mb()]

    print("OTODUS QUANTARA - quantum-engine-0")
    print(f"{EXPERIMENT_ID} - Finite-shot VQE for H2: noise vs cost")
    print("=" * 78)

    frozen = load_frozen_reference()
    reference_energy = frozen["energy_exact_ground_state"]

    qexp0003 = load_qexp0003()
    converged = best_qexp0003_parameters(qexp0003)

    print(f"frozen E_HF  : {frozen['energy_hartree_fock']:.12f} Ha")
    print(f"frozen E0    : {reference_energy:.12f} Ha")
    print(f"QEXP-0003    : {converged['run_id']} "
          f"(|dE| = {converged['absolute_error']:.3e})")

    geometry = h2_geometry()

    hamiltonian, qubits = build_mapped_hamiltonian(geometry, MAPPING)

    if qubits != frozen["qubits"]:
        raise ValueError(
            f"Qubit count {qubits} does not match the frozen reference "
            f"{frozen['qubits']}."
        )

    hf_state = qml.qchem.hf_state(ELECTRONS, qubits)
    observables = sector_observables(ELECTRONS, qubits)

    all_coefficients, all_observables = hamiltonian.terms()

    offset, pauli_coefficients, pauli_observables = split_identity(hamiltonian)

    grouped_observables, grouped_coefficients = qwc_groups(
        pauli_coefficients, pauli_observables
    )

    groups = len(grouped_observables)

    measurement_groups = group_report(
        grouped_observables, grouped_coefficients, qubits
    )

    print(f"terms        : {len(all_coefficients)} "
          f"({len(pauli_observables)} Pauli + identity)")
    print(f"QWC groups   : {groups} "
          f"(sizes {[len(group) for group in grouped_observables]})")
    print(f"identity     : {offset:.12f} Ha (no shots, zero variance)")
    print()

    print("Spin-adaptation diagnostic (exact, no shots)")
    print("-" * 78)

    spin_diagnostic = run_spin_diagnostic(qubits, hf_state)

    print()
    print("Experiment A - optimisation under shot noise")
    print("-" * 78)

    experiment_a = run_experiment_a(
        hamiltonian, qubits, hf_state, reference_energy, observables
    )

    lbfgsb_runs = run_lbfgsb_failure_case(
        hamiltonian, qubits, hf_state, reference_energy, observables
    )

    rss_samples.append(process_rss_mb())

    summaries = summarise_a(experiment_a)

    print()
    print("Experiment B - the estimator alone")
    print("-" * 78)

    experiment_b, estimator_rows = run_experiment_b(
        hamiltonian, qubits, hf_state, converged
    )

    print()
    print("Experiment C - cost to chemical accuracy")
    print("-" * 78)

    experiment_c = run_experiment_c(experiment_a)

    for entry in experiment_c:
        print(
            f"  C {entry['ansatz']:12s} {entry['optimizer']:5s} "
            f"shots={entry['shots_per_evaluation']:>7,} "
            f"crossed={entry['crossed']}/{entry['runs']} "
            f"mean_shots_to_1.6e-3="
            f"{fmt(entry['shots_to_accuracy']['mean'], ',.0f')}"
        )

    print()
    print("Checks")
    print("-" * 78)

    all_runs = experiment_a + lbfgsb_runs

    infinite = check_infinite_shot_limit(
        hamiltonian, qubits, hf_state, qexp0003
    )
    sectors = check_sectors(experiment_a)
    determinism = check_determinism(
        hamiltonian, qubits, hf_state, reference_energy, observables
    )
    variational = check_variational(all_runs, reference_energy)

    rss_samples.append(process_rss_mb())

    checks = build_checks(
        experiment_b, infinite, sectors, determinism, variational
    )

    for entry in checks:
        print(f"  [{'PASS' if entry['passed'] else 'FAIL'}] "
              f"check {entry['check']}: {entry['name']}")
        print(f"         {entry['detail'][:300]}")

    all_passed = all(entry["passed"] for entry in checks)

    wall_seconds = time.perf_counter() - start

    rss_samples.append(process_rss_mb())

    valid_rss = [value for value in rss_samples if value is not None]

    resources = {
        "wall_seconds": wall_seconds,
        "process_rss_peak_sampled_mb": max(valid_rss) if valid_rss else None,
        "process_rss_end_mb": valid_rss[-1] if valid_rss else None,
        "system_memory": system_memory(),
    }

    device_info = {
        "name": "lightning.qubit",
        "wires": qubits,
        "measurement_groups": groups,
        "exact_state_preparation": True,
        "hardware_noise_model": None,
        "seeded_per_run": True,
    }

    record = {
        "experiment": EXPERIMENT_ID,
        "title": "Finite-shot VQE for H2: noise vs cost",
        "generated_utc": utc_now(),
        "frozen_reference": frozen,
        "qexp0003_converged_point": converged,
        "device": device_info,
        "hamiltonian_terms": len(all_coefficients),
        "pauli_terms": len(pauli_observables),
        "identity_offset": offset,
        "measurement_groups": measurement_groups,
        "group_variances": experiment_b["group_variances"],
        "spin_diagnostic": {
            "grid": spin_diagnostic["grid"],
            "summary": spin_diagnostic["summary"],
        },
        "experiment_a_runs": len(experiment_a),
        "total_shots_consumed": int(sum(
            run["total_shots"] for run in all_runs
        ) + sum(
            entry["total_shots"] for entry in experiment_b["measurements"]
        )),
        "summaries": summaries,
        "experiment_b": experiment_b,
        "experiment_c": experiment_c,
        "runs": [
            {key: value for key, value in run.items() if key != "trace"}
            for run in experiment_a
        ],
        "lbfgsb_runs": [
            {key: value for key, value in run.items() if key != "trace"}
            for run in lbfgsb_runs
        ],
        "check_details": {
            "infinite_shot_limit": infinite,
            "sectors": sectors,
            "determinism": determinism,
            "variational": variational,
        },
        "checks": checks,
        "all_checks_passed": all_passed,
        "environment": environment_record(),
        "resources": resources,
    }

    config = build_config(record, geometry, frozen, qubits, hf_state,
                          resources)

    write_runs_csv(all_runs, RESULTS_DIR / "vqe_runs.csv")
    write_traces_csv(all_runs, RESULTS_DIR / "convergence_traces.csv")
    write_estimator_csv(estimator_rows, RESULTS_DIR / "estimator_repeats.csv")
    write_summary_csv(summaries, RESULTS_DIR / "summary_experiment_a.csv")
    write_cost_csv(experiment_c, RESULTS_DIR / "shot_cost_curve.csv")
    write_spin_csv(
        spin_diagnostic["rows"], RESULTS_DIR / "spin_adaptation.csv"
    )

    with open(RESULTS_DIR / RESULTS_JSON, "w", encoding="utf-8") as handle:
        json.dump(record, handle, indent=4, default=str)

    with open(RESULTS_DIR / CONFIG_JSON, "w", encoding="utf-8") as handle:
        json.dump(config, handle, indent=4, default=str)

    plotted = write_plot(record, RESULTS_DIR / PLOT_NAME)

    write_report(record, config, EXPERIMENT_DIR / "QEXP-0004_REPORT.md")

    print()
    print(f"experiment A runs : {len(experiment_a)} "
          f"(+{len(lbfgsb_runs)} L-BFGS-B failure-case runs)")
    print(f"total shots       : {record['total_shots_consumed']:,}")
    print(f"plot written      : {plotted}")
    print(f"all checks pass   : {all_passed}")
    print(f"wall seconds      : {wall_seconds:.1f} ({wall_seconds / 60:.1f} min)")
    print(f"artifacts         : {RESULTS_DIR}")

    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
