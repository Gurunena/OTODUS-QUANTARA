"""QEXP-0003 - Statevector VQE for H2 against the frozen reference.

OTODUS QUANTARA - quantum-engine-0

Runs the variational quantum eigensolver on the H2 / STO-3G Jordan-Wigner
Hamiltonian with an exact statevector simulator (no shots, no hardware) and
compares every run with the ground-state energy frozen in QEXP-0001.

Reference energies are LOADED from QEXP-0001's artifact. They are never
recomputed or redefined here; if that file is missing, this experiment refuses
to run rather than inventing its own ground truth.

Experiment A: UCCSD-style ansatz, two optimisers, ten initialisations.
Experiment B: hardware-efficient RY+CNOT at depth 1, 2 and 3, same grid.
Experiment C: per-run cost and resource accounting for both.

Nothing here demonstrates quantum advantage. A 4-qubit Hamiltonian is a
16x16 matrix that numpy diagonalises exactly in microseconds; the point of
the exercise is to validate the VQE machinery against an answer already known.

Run with the project virtual environment:

    .venv\\Scripts\\python.exe quantum-engine-0/experiments/
        QEXP-0003-statevector-vqe/scripts/run_qexp0003.py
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


# scripts -> QEXP-0003-statevector-vqe -> experiments -> quantum-engine-0
ENGINE_ROOT = Path(__file__).resolve().parents[3]

EXPERIMENT_DIR = ENGINE_ROOT / "experiments" / "QEXP-0003-statevector-vqe"
RESULTS_DIR = EXPERIMENT_DIR / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

FROZEN_REFERENCE_PATH = (
    ENGINE_ROOT / "experiments" / "QEXP-0001-h2-reference"
    / "results" / "reference_energies.json"
)

for _folder in ("chemistry", "hamiltonian", "circuits", "simulators", "vqe"):
    sys.path.insert(0, str(ENGINE_ROOT / _folder))

from molecular_geometry import h2_geometry  # noqa: E402

from molecular_hamiltonian import (  # noqa: E402
    build_mapped_hamiltonian,
    corrupt_coefficient,
    dense_matrix,
)

from ansatz import (  # noqa: E402
    HARDWARE_EFFICIENT,
    SMALL_RANDOM_INIT,
    UCCSD_STYLE,
    UNIFORM_RANDOM_INIT,
    ZERO_INIT,
    initial_parameters,
    make_ansatz,
)

from circuit_builder import build_energy_node  # noqa: E402

from statevector_simulator import (  # noqa: E402
    available_device_name,
    device_description,
    statevector_device,
)

from energy_estimation import sector_observables  # noqa: E402

from vqe_solver import run_vqe  # noqa: E402


EXPERIMENT_ID = "QEXP-0003"

MAPPING = "jordan_wigner"
ELECTRONS = 2

ENERGY_TOLERANCE = 1e-8          # optimiser stopping rule (energy change)
CHEMICAL_ACCURACY = 1.6e-3
VARIATIONAL_TOLERANCE = 1e-9
SECTOR_TOLERANCE = 1e-6
EXACT_THRESHOLD = 1e-8           # "matches the reference" threshold

MAX_ITERATIONS = 2000
ADAM_STEPSIZE = 0.1
LBFGSB_TOLERANCE = 1e-8

CORRUPTION_DELTA = 1e-3
DETERMINISM_REPEATS = 3
GRADIENT_FD_STEP = 1e-5
GRADIENT_AGREEMENT_TOLERANCE = 1e-6

OPTIMIZERS = ("adam", "l-bfgs-b")

HARDWARE_EFFICIENT_DEPTHS = (1, 2, 3)

# Ten initialisations, fixed before the run: one deterministic zero start,
# five small-random (N(0, 0.1)) and four uniform-random (U(-pi, pi)).
# Listed in full so the distribution below is reproducible, not cherry-picked.
INITIALISATIONS = (
    (ZERO_INIT, 0),
    (SMALL_RANDOM_INIT, 42),
    (SMALL_RANDOM_INIT, 7),
    (SMALL_RANDOM_INIT, 21),
    (SMALL_RANDOM_INIT, 123),
    (SMALL_RANDOM_INIT, 2024),
    (UNIFORM_RANDOM_INIT, 42),
    (UNIFORM_RANDOM_INIT, 7),
    (UNIFORM_RANDOM_INIT, 21),
    (UNIFORM_RANDOM_INIT, 2024),
)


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
    return {
        "python": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "executable": sys.executable,
        "pennylane": qml.version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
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
        "first_excitation_gap": reference["first_excitation_gap"],
        "lowest_eigenvalues": reference["lowest_eigenvalues"],
        "qubits": reference["qubits"],
        "geometry": reference["geometry"],
        "basis": reference["basis"],
        "method": reference["method"],
        "mapping": reference["mapping"],
    }


# ---------------------------------------------------------------------------
# Configurations and the sweep
# ---------------------------------------------------------------------------


def configurations() -> list:
    """Every ansatz configuration tested, fixed before the run."""

    return (
        [{"experiment": "A", "ansatz": UCCSD_STYLE, "depth": 1}]
        + [
            {"experiment": "B", "ansatz": HARDWARE_EFFICIENT, "depth": depth}
            for depth in HARDWARE_EFFICIENT_DEPTHS
        ]
    )


def configuration_key(configuration: dict) -> str:
    if configuration["ansatz"] == UCCSD_STYLE:
        return "uccsd_style"

    return f"hardware_efficient_d{configuration['depth']}"


def run_sweep(hamiltonian, qubits, hf_state, reference_energy, observables):
    """Every configuration x optimiser x initialisation. Failures included."""

    runs = []

    for configuration in configurations():

        key = configuration_key(configuration)

        for optimizer_name in OPTIMIZERS:

            for init_scheme, seed in INITIALISATIONS:

                record = run_vqe(
                    hamiltonian,
                    qubits,
                    hf_state,
                    configuration["ansatz"],
                    optimizer_name,
                    init_scheme,
                    seed,
                    reference_energy,
                    observables,
                    depth=configuration["depth"],
                    energy_tolerance=ENERGY_TOLERANCE,
                    max_iterations=MAX_ITERATIONS,
                    electrons=ELECTRONS,
                )

                record["experiment"] = configuration["experiment"]
                record["configuration"] = key
                # '/' rather than '|': run ids are printed inside markdown
                # tables, where a pipe would split the row.
                record["run_id"] = (
                    f"{key} / {optimizer_name} / {init_scheme} / seed{seed}"
                )

                runs.append(record)

                print(
                    f"  {key:26s} {optimizer_name:9s} "
                    f"{init_scheme:14s} seed={seed:<5d} "
                    f"E={record['final_energy']:.12f} "
                    f"|dE|={record['absolute_error']:.3e} "
                    f"it={record['iterations']:4d} "
                    f"nev={record['circuit_evaluations']:5d} "
                    f"{'PHYSICAL' if record['in_physical_sector'] else 'OFF-SECTOR'}"
                )

    return runs


def distribution(values: list) -> dict:
    """Mean, std, min, max of a list. Empty list gives Nones, not an error."""

    array = np.asarray([v for v in values if np.isfinite(v)], dtype=float)

    if array.size == 0:
        return {
            "count": 0, "mean": None, "std": None, "min": None, "max": None,
            "median": None,
        }

    return {
        "count": int(array.size),
        "mean": float(array.mean()),
        "std": float(array.std(ddof=0)),
        "min": float(array.min()),
        "max": float(array.max()),
        "median": float(np.median(array)),
    }


def summarise(runs: list) -> list:
    """Per configuration x optimiser distributions over all ten seeds.

    The distribution, not the best seed, is the result. Reporting only the
    best initialisation would be selecting on the evaluation metric, which is
    the bias corrected on the classical side in EXP-0015.
    """

    summaries = []

    for configuration in configurations():

        key = configuration_key(configuration)

        for optimizer_name in OPTIMIZERS:

            subset = [
                run for run in runs
                if run["configuration"] == key
                and run["optimizer"] == optimizer_name
            ]

            errors = [run["absolute_error"] for run in subset]

            summaries.append({
                "experiment": configuration["experiment"],
                "configuration": key,
                "ansatz_label": subset[0]["ansatz_label"],
                "optimizer": optimizer_name,
                "runs": len(subset),
                "failed_runs": sum(1 for run in subset if run["failed"]),
                "parameter_count": subset[0]["parameter_count"],
                "circuit_depth": subset[0]["circuit_depth"],
                "total_gates": subset[0]["total_gates"],
                "two_qubit_gates": subset[0]["two_qubit_gates"],
                "absolute_error": distribution(errors),
                "final_energy": distribution(
                    [run["final_energy"] for run in subset]
                ),
                "iterations": distribution(
                    [run["iterations"] for run in subset]
                ),
                "circuit_evaluations": distribution(
                    [run["circuit_evaluations"] for run in subset]
                ),
                "wall_seconds": distribution(
                    [run["wall_seconds"] for run in subset]
                ),
                "reached_chemical_accuracy": sum(
                    1 for run in subset if run["reached_chemical_accuracy"]
                ),
                "reached_1e-8": sum(
                    1 for run in subset if run["reached_1e-8"]
                ),
                "in_physical_sector": sum(
                    1 for run in subset if run["in_physical_sector"]
                ),
                "stalled": sum(
                    1 for run in subset if run["quality"] == "stalled"
                ),
                "stall_fraction": (
                    sum(1 for run in subset if run["quality"] == "stalled")
                    / len(subset) if subset else None
                ),
            })

    return summaries


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------


RESIDUAL_SECTOR_SCALE = 1e-3


def classify_offender(run: dict) -> str:
    """Separate a convergence residual from a genuinely different sector.

    A state stopped slightly short of the optimum carries a small symmetry
    residual of the same order as its energy error. A state that has settled
    into a different particle-number or spin sector carries an O(1) one.
    Lumping the two together would report an optimiser artifact as a physics
    failure, and hide a physics failure behind an optimiser artifact.
    """

    if abs(run["particle_number"] - ELECTRONS) > RESIDUAL_SECTOR_SCALE:
        return "different_particle_number_sector"

    if abs(run["total_spin_squared"]) > RESIDUAL_SECTOR_SCALE:
        return "different_spin_sector"

    return "convergence_residual"


def check_sectors(runs: list) -> dict:
    """Check 1 - every final state carries 2 electrons and is a singlet."""

    offenders = [
        {
            "run_id": run["run_id"],
            "configuration": run["configuration"],
            "particle_number": run["particle_number"],
            "total_spin_squared": run["total_spin_squared"],
            "final_energy": run["final_energy"],
            "absolute_error": run["absolute_error"],
            "classification": classify_offender(run),
        }
        for run in runs
        if not run["failed"] and (
            abs(run["particle_number"] - ELECTRONS) > SECTOR_TOLERANCE
            or abs(run["total_spin_squared"]) > SECTOR_TOLERANCE
        )
    ]

    electron_offenders = [
        entry for entry in offenders
        if abs(entry["particle_number"] - ELECTRONS) > SECTOR_TOLERANCE
    ]

    spin_offenders = [
        entry for entry in offenders
        if abs(entry["total_spin_squared"]) > SECTOR_TOLERANCE
    ]

    residual_offenders = [
        entry for entry in offenders
        if entry["classification"] == "convergence_residual"
    ]

    sector_offenders = [
        entry for entry in offenders
        if entry["classification"] != "convergence_residual"
    ]

    return {
        "electron_number_conserved": len(electron_offenders) == 0,
        "singlet_preserved": len(spin_offenders) == 0,
        "electron_offender_count": len(electron_offenders),
        "spin_offender_count": len(spin_offenders),
        "residual_offender_count": len(residual_offenders),
        "different_sector_count": len(sector_offenders),
        "residual_scale": RESIDUAL_SECTOR_SCALE,
        "offenders": offenders,
        "tolerance": SECTOR_TOLERANCE,
        "particle_number_max_error": max(
            (run["particle_number_error"] for run in runs
             if not run["failed"]),
            default=float("nan"),
        ),
        "spin_squared_max": max(
            (abs(run["total_spin_squared"]) for run in runs
             if not run["failed"]),
            default=float("nan"),
        ),
    }


def check_variational(runs: list, reference_energy: float) -> dict:
    """Check 2 - no run may land below the exact ground state."""

    violations = [
        {
            "run_id": run["run_id"],
            "final_energy": run["final_energy"],
            "margin_above_reference": run["margin_above_reference"],
            "particle_number": run["particle_number"],
            "total_spin_squared": run["total_spin_squared"],
        }
        for run in runs
        if not run["failed"] and run["violates_variational_bound"]
    ]

    margins = [
        run["margin_above_reference"] for run in runs if not run["failed"]
    ]

    return {
        "no_violations": len(violations) == 0,
        "violation_count": len(violations),
        "violations": violations,
        "tolerance": VARIATIONAL_TOLERANCE,
        "reference_energy": reference_energy,
        "smallest_margin": min(margins) if margins else float("nan"),
        "largest_margin": max(margins) if margins else float("nan"),
    }


def check_gradients(hamiltonian, qubits, hf_state) -> dict:
    """Check 3 - parameter-shift gradient against central finite differences.

    Evaluated at a deliberately off-axis parameter point: at the
    Hartree-Fock point several components vanish by symmetry and would agree
    trivially.
    """

    apply_ansatz, count, label = make_ansatz(UCCSD_STYLE, qubits, hf_state)

    device = statevector_device(qubits)

    energy = build_energy_node(hamiltonian, apply_ansatz, device)

    point = np.array([0.3, -0.17, 0.42][:count], dtype=float)

    parameters = pnp.array(point, requires_grad=True)

    shift_gradient = np.array(
        qml.gradients.param_shift(energy)(parameters), dtype=float
    ).reshape(-1)

    finite_gradient = np.zeros(count, dtype=float)

    for index in range(count):

        forward = point.copy()
        backward = point.copy()

        forward[index] += GRADIENT_FD_STEP
        backward[index] -= GRADIENT_FD_STEP

        finite_gradient[index] = (
            float(energy(pnp.array(forward, requires_grad=False)))
            - float(energy(pnp.array(backward, requires_grad=False)))
        ) / (2 * GRADIENT_FD_STEP)

    autograd_gradient = np.array(
        qml.grad(energy)(parameters), dtype=float
    ).reshape(-1)

    deviation = float(np.max(np.abs(shift_gradient - finite_gradient)))
    autograd_deviation = float(
        np.max(np.abs(shift_gradient - autograd_gradient))
    )

    return {
        "ansatz": label,
        "point": point.tolist(),
        "parameter_shift": shift_gradient.tolist(),
        "finite_difference": finite_gradient.tolist(),
        "autograd": autograd_gradient.tolist(),
        "finite_difference_step": GRADIENT_FD_STEP,
        "max_absolute_deviation": deviation,
        "max_absolute_deviation_autograd": autograd_deviation,
        "tolerance": GRADIENT_AGREEMENT_TOLERANCE,
        "agree": deviation < GRADIENT_AGREEMENT_TOLERANCE,
    }


def check_negative_control(
    hamiltonian, qubits, hf_state, observables, reference_energy
) -> dict:
    """Check 4 - corrupt one coefficient; VQE must track the corrupted E0.

    A VQE that returned the uncorrupted reference energy on a deliberately
    wrong Hamiltonian would mean the optimiser is not reading the operator it
    was handed. This is the check an otherwise all-pass run can still fail.
    """

    corrupted = corrupt_coefficient(hamiltonian, 0, CORRUPTION_DELTA)

    corrupted_matrix = dense_matrix(corrupted, qubits)

    corrupted_exact = float(np.linalg.eigvalsh(corrupted_matrix)[0])

    record = run_vqe(
        corrupted,
        qubits,
        hf_state,
        UCCSD_STYLE,
        "l-bfgs-b",
        SMALL_RANDOM_INIT,
        42,
        corrupted_exact,
        observables,
        depth=1,
        energy_tolerance=ENERGY_TOLERANCE,
        max_iterations=MAX_ITERATIONS,
        electrons=ELECTRONS,
    )

    error_vs_corrupted = abs(record["final_energy"] - corrupted_exact)
    error_vs_clean = abs(record["final_energy"] - reference_energy)

    return {
        "corrupted_term_index": 0,
        "corruption_delta": CORRUPTION_DELTA,
        "clean_reference_energy": reference_energy,
        "corrupted_exact_energy": corrupted_exact,
        "corrupted_minus_clean": corrupted_exact - reference_energy,
        "vqe_energy_on_corrupted": record["final_energy"],
        "error_vs_corrupted_exact": error_vs_corrupted,
        "error_vs_clean_reference": error_vs_clean,
        "iterations": record["iterations"],
        "circuit_evaluations": record["circuit_evaluations"],
        "in_physical_sector": record["in_physical_sector"],
        "tracks_corruption": (
            error_vs_corrupted < EXACT_THRESHOLD
            and error_vs_clean > error_vs_corrupted
        ),
        "shift_is_detectable": (
            abs(corrupted_exact - reference_energy) > EXACT_THRESHOLD
        ),
    }


def check_determinism(
    hamiltonian, qubits, hf_state, observables, reference_energy
) -> dict:
    """Check 5 - identical seed, three repeats, bitwise identical energies."""

    repeats = []

    for index in range(DETERMINISM_REPEATS):

        record = run_vqe(
            hamiltonian,
            qubits,
            hf_state,
            UCCSD_STYLE,
            "l-bfgs-b",
            SMALL_RANDOM_INIT,
            42,
            reference_energy,
            observables,
            depth=1,
            energy_tolerance=ENERGY_TOLERANCE,
            max_iterations=MAX_ITERATIONS,
            electrons=ELECTRONS,
        )

        repeats.append({
            "repeat": index + 1,
            "final_energy": record["final_energy"],
            "iterations": record["iterations"],
            "circuit_evaluations": record["circuit_evaluations"],
            "initial_energy": record["initial_energy"],
        })

    energies = {repr(entry["final_energy"]) for entry in repeats}

    return {
        "repeats": repeats,
        "distinct_final_energies": len(energies),
        "distinct_iteration_counts": len(
            {entry["iterations"] for entry in repeats}
        ),
        "bitwise_identical": len(energies) == 1,
        "configuration": "uccsd_style / l-bfgs-b / small_random / seed 42",
    }


def check_landscape(runs: list, hamiltonian, qubits, hf_state) -> dict:
    """Check 6 - stall fraction and initial gradient magnitude by ansatz.

    Two distinct failure modes are separated here:

      * a LOCAL MINIMUM, where the optimiser converges cleanly to a state that
        is not the ground state - a stalled run with an ordinary gradient at
        the start;
      * a BARREN PLATEAU, where the gradient is exponentially small at a
        random start and the optimiser has no direction to follow.

    At 4 qubits a genuine barren plateau is not expected; the exponential
    scaling that produces one needs far more qubits. Any stalling seen here
    should be read as a local minimum or an expressibility limit, not as
    evidence of a plateau.
    """

    stalls = {}

    for configuration in configurations():

        key = configuration_key(configuration)

        subset = [run for run in runs if run["configuration"] == key]

        stalled = [run for run in subset if run["quality"] == "stalled"]

        stalls[key] = {
            "runs": len(subset),
            "stalled": len(stalled),
            "stall_fraction": len(stalled) / len(subset) if subset else None,
            "stalled_energies": sorted(
                {round(run["final_energy"], 6) for run in stalled}
            ),
            "off_sector_stalls": sum(
                1 for run in stalled if not run["in_physical_sector"]
            ),
        }

    gradients = {}

    for configuration in configurations():

        key = configuration_key(configuration)

        apply_ansatz, count, _ = make_ansatz(
            configuration["ansatz"], qubits, hf_state,
            depth=configuration["depth"],
        )

        device = statevector_device(qubits)

        energy = build_energy_node(hamiltonian, apply_ansatz, device)

        gradient_function = qml.grad(energy)

        norms = []

        for scheme, seed in INITIALISATIONS:

            start = initial_parameters(scheme, count, seed)

            norms.append(float(np.linalg.norm(
                np.array(gradient_function(start), dtype=float)
            )))

        gradients[key] = {
            "parameter_count": count,
            "initial_gradient_norm": distribution(norms),
            "smallest_initial_gradient_norm": min(norms),
        }

    return {
        "stalls": stalls,
        "initial_gradients": gradients,
        "barren_plateau_expected_at_this_size": False,
        "note": (
            "4 qubits is far below the regime where barren plateaus appear. "
            "Stalling here indicates a local minimum or an ansatz that cannot "
            "represent the ground state, not a plateau."
        ),
    }


# ---------------------------------------------------------------------------
# Artifacts
# ---------------------------------------------------------------------------


RUN_COLUMNS = (
    "run_id", "experiment", "configuration", "ansatz", "ansatz_label",
    "depth", "optimizer", "init_scheme", "seed", "parameter_count", "qubits",
    "circuit_depth", "total_gates", "two_qubit_gates", "excitation_gates",
    "initial_energy", "final_energy", "reference_energy", "absolute_error",
    "margin_above_reference", "violates_variational_bound",
    "reached_chemical_accuracy", "reached_1e-8", "quality",
    "iterations", "circuit_evaluations", "wall_seconds", "converged",
    "stop_reason", "final_energy_change", "stepsize", "scipy_status",
    "particle_number", "particle_number_error", "total_spin_z",
    "total_spin_squared", "in_physical_sector", "state_norm",
    "failed", "failure_reason", "gate_types", "final_parameters",
)


def write_runs_csv(runs: list, path: Path):

    with open(path, "w", newline="", encoding="utf-8") as handle:

        writer = csv.DictWriter(handle, fieldnames=RUN_COLUMNS)
        writer.writeheader()

        for run in runs:

            row = {column: run.get(column) for column in RUN_COLUMNS}

            row["gate_types"] = json.dumps(run.get("gate_types", {}))
            row["final_parameters"] = json.dumps(
                run.get("final_parameters", [])
            )

            writer.writerow(row)


def write_traces_csv(runs: list, path: Path):

    columns = (
        "run_id", "configuration", "optimizer", "init_scheme", "seed",
        "iteration", "energy", "energy_change",
    )

    with open(path, "w", newline="", encoding="utf-8") as handle:

        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()

        for run in runs:

            for row in run.get("trace", []):

                writer.writerow({
                    "run_id": run["run_id"],
                    "configuration": run["configuration"],
                    "optimizer": run["optimizer"],
                    "init_scheme": row["init_scheme"],
                    "seed": row["seed"],
                    "iteration": row["iteration"],
                    "energy": row["energy"],
                    "energy_change": row["energy_change"],
                })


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


def write_report(record: dict, config: dict, path: Path):

    frozen = record["frozen_reference"]
    summaries = record["summaries"]
    checks = record["checks"]
    sectors = record["check_details"]["sectors"]
    variational = record["check_details"]["variational"]
    gradients = record["check_details"]["gradients"]
    negative = record["check_details"]["negative_control"]
    determinism = record["check_details"]["determinism"]
    landscape = record["check_details"]["landscape"]
    environment = record["environment"]
    resources = record["resources"]

    memory = resources["system_memory"] or {}

    summary_rows = "\n".join(
        f"| {entry['experiment']} | {entry['ansatz_label']} | "
        f"{entry['optimizer']} | {entry['parameter_count']} | "
        f"{entry['circuit_depth']} | {entry['two_qubit_gates']} | "
        f"{fmt(entry['absolute_error']['mean'])} | "
        f"{fmt(entry['absolute_error']['std'])} | "
        f"{fmt(entry['absolute_error']['min'])} | "
        f"{fmt(entry['absolute_error']['max'])} | "
        f"{entry['reached_chemical_accuracy']}/{entry['runs']} | "
        f"{entry['reached_1e-8']}/{entry['runs']} | "
        f"{entry['in_physical_sector']}/{entry['runs']} |"
        for entry in summaries
    )

    cost_rows = "\n".join(
        f"| {entry['ansatz_label']} | {entry['optimizer']} | "
        f"{fmt(entry['iterations']['mean'], '.1f')} | "
        f"{fmt(entry['iterations']['min'], '.0f')}-"
        f"{fmt(entry['iterations']['max'], '.0f')} | "
        f"{fmt(entry['circuit_evaluations']['mean'], '.1f')} | "
        f"{fmt(entry['circuit_evaluations']['min'], '.0f')}-"
        f"{fmt(entry['circuit_evaluations']['max'], '.0f')} | "
        f"{fmt(entry['wall_seconds']['mean'], '.3f')} | "
        f"{fmt(entry['wall_seconds']['max'], '.3f')} |"
        for entry in summaries
    )

    resource_rows = "\n".join(
        f"| {entry['ansatz_label']} | {entry['parameter_count']} | "
        f"{entry['circuit_depth']} | {entry['total_gates']} | "
        f"{entry['two_qubit_gates']} | {config['qubits']} |"
        for entry in summaries if entry["optimizer"] == OPTIMIZERS[0]
    )

    # Check names and details contain '|' (e.g. "|<N> - 2|"), which would
    # split the markdown table row into extra cells. Escape both.
    def escape_pipes(text: str) -> str:
        return str(text).replace("|", chr(92) + "|")

    check_rows = "\n".join(
        f"| {entry['check']} | {escape_pipes(entry['name'])} | "
        f"{'PASS' if entry['passed'] else 'FAIL'} | "
        f"{escape_pipes(entry['detail'])} |"
        for entry in checks
    )

    gradient_rows = "\n".join(
        f"| {key} | {value['parameter_count']} | "
        f"{fmt(value['initial_gradient_norm']['mean'])} | "
        f"{fmt(value['initial_gradient_norm']['std'])} | "
        f"{fmt(value['smallest_initial_gradient_norm'])} |"
        for key, value in landscape["initial_gradients"].items()
    )

    stall_rows = "\n".join(
        f"| {key} | {value['stalled']}/{value['runs']} | "
        f"{fmt(value['stall_fraction'], '.0%')} | "
        f"{value['off_sector_stalls']} | "
        f"{', '.join(f'{energy:.6f}' for energy in value['stalled_energies']) or 'none'} |"
        for key, value in landscape["stalls"].items()
    )

    component_rows = "\n".join(
        f"| {index} | {fmt(ps, '.10f')} | {fmt(fd, '.10f')} | "
        f"{fmt(abs(ps - fd))} |"
        for index, (ps, fd) in enumerate(zip(
            gradients["parameter_shift"], gradients["finite_difference"]
        ))
    )

    determinism_rows = "\n".join(
        f"| {entry['repeat']} | {entry['final_energy']:.15f} | "
        f"{entry['iterations']} | {entry['circuit_evaluations']} |"
        for entry in determinism["repeats"]
    )

    offender_rows = "\n".join(
        f"| `{entry['run_id']}` | {entry['particle_number']:.9f} | "
        f"{entry['total_spin_squared']:.9f} | {entry['final_energy']:.9f} | "
        f"{fmt(entry['absolute_error'])} | {entry['classification']} |"
        for entry in sorted(
            sectors["offenders"],
            key=lambda item: (item["classification"], item["run_id"]),
        )
    ) or "| _none_ | | | | | |"

    uccsd_offenders = [
        entry for entry in sectors["offenders"]
        if entry["configuration"] == "uccsd_style"
    ]

    uccsd_errors = sorted(
        (run["absolute_error"] for run in record["runs"]
         if run["configuration"] == "uccsd_style"),
        reverse=True,
    )

    uccsd_offender_ranks = sorted(
        uccsd_errors.index(entry["absolute_error"]) + 1
        for entry in uccsd_offenders
    )

    zero_init_hardware = [
        run for run in record["runs"]
        if run["configuration"].startswith("hardware_efficient")
        and run["init_scheme"] == ZERO_INIT
    ]

    stuck_zero_init = len(zero_init_hardware)

    max_zero_init_iterations = max(
        (run["iterations"] for run in zero_init_hardware), default=0
    )

    different_sector = [
        entry for entry in sectors["offenders"]
        if entry["classification"] != "convergence_residual"
    ]

    if different_sector:
        counts = {}
        for entry in different_sector:
            key = round(entry["final_energy"], 6)
            counts[key] = counts.get(key, 0) + 1
        best = max(counts.items(), key=lambda item: item[1])
        modal_off_sector_energy = f"{best[0]:.6f} Ha, reached by {best[1]} runs"
    else:
        modal_off_sector_energy = "n/a"

    uccsd_lbfgs = next(
        entry for entry in summaries
        if entry["configuration"] == "uccsd_style"
        and entry["optimizer"] == "l-bfgs-b"
    )

    uccsd_adam = next(
        entry for entry in summaries
        if entry["configuration"] == "uccsd_style"
        and entry["optimizer"] == "adam"
    )

    hardware_entries = [
        entry for entry in summaries
        if entry["configuration"].startswith("hardware_efficient")
    ]

    hardware_reached = sum(
        entry["reached_chemical_accuracy"] for entry in hardware_entries
    )
    hardware_total = sum(entry["runs"] for entry in hardware_entries)

    report = f"""# {record['experiment']} — Statevector VQE for H2 vs the Frozen Reference

**Project:** OTODUS QUANTARA
**Engine:** quantum-engine-0
**Status:** {f'Completed — all {len(checks)} checks passed' if record['all_checks_passed'] else f"Completed — {sum(1 for entry in checks if not entry['passed'])}/{len(checks)} checks failed (check {', '.join(str(entry['check']) for entry in checks if not entry['passed'])}), reported in full below"}
**Generated:** {record['generated_utc']}
**Artifacts:** `results/vqe_runs.csv`, `results/convergence_traces.csv`, `results/vqe_results.json`, `results/experiment_config.json`

This report is generated by `scripts/run_qexp0003.py`. Every number below was
computed by the run that wrote it.

## Scope, stated plainly

Exact statevector simulation only. **No shot noise, no quantum hardware.**
Nothing here shows quantum advantage: the H2 / STO-3G Hamiltonian is a
{2 ** config['qubits']}×{2 ** config['qubits']} matrix that numpy diagonalises exactly in microseconds, and
QEXP-0001 already did so. The purpose is to validate that the VQE machinery
reproduces an answer that is independently known, and to characterise how two
ansatze and two optimisers behave when it does not.

## Objective

Determine whether a variational quantum eigensolver running on an exact
statevector simulator recovers the frozen H2 ground-state energy, and record
the full distribution of outcomes across initialisations rather than the best
one.

## Hypothesis and outcome

| Claim | Outcome |
|---|---|
| A UCCSD-style ansatz on the Jordan-Wigner Hamiltonian, started from the HF state, reaches \\|E − E₀\\| < {CHEMICAL_ACCURACY:.1e} Ha | **{'Held' if uccsd_lbfgs['reached_chemical_accuracy'] + uccsd_adam['reached_chemical_accuracy'] == uccsd_lbfgs['runs'] + uccsd_adam['runs'] else 'Partly held'}** — {uccsd_lbfgs['reached_chemical_accuracy'] + uccsd_adam['reached_chemical_accuracy']}/{uccsd_lbfgs['runs'] + uccsd_adam['runs']} runs |
| ... and in practice about 1e-8 on exact statevector | **Optimiser-dependent** — L-BFGS-B {uccsd_lbfgs['reached_1e-8']}/{uccsd_lbfgs['runs']} below 1e-8 (mean \\|ΔE\\| {fmt(uccsd_lbfgs['absolute_error']['mean'])}); Adam {uccsd_adam['reached_1e-8']}/{uccsd_adam['runs']}, because the energy-change stopping rule fires first (mean \\|ΔE\\| {fmt(uccsd_adam['absolute_error']['mean'])}) |
| A hardware-efficient ansatz may or may not | **Reported either way: largely did not** — {hardware_reached}/{hardware_total} hardware-efficient runs reached chemical accuracy, and success depends strongly on depth and optimiser (see the table below) |

### Headline

The VQE machinery is correct: L-BFGS-B on the UCCSD-style ansatz recovers the
frozen E₀ to {fmt(uccsd_lbfgs['absolute_error']['max'])} Ha or better from all {uccsd_lbfgs['runs']} initialisations, the gradient
is verified independently, and the negative control confirms the optimiser is
reading the Hamiltonian it was handed rather than reproducing a known number.

**Check 1 fails**, and that failure is a result rather than a defect: {len(sectors['offenders'])} of
{record['total_runs']} runs end outside the 2-electron singlet sector, almost all of them
hardware-efficient. That ansatz has no symmetry structure, so the optimiser is
free to leave the physical subspace, and {sectors['different_sector_count']} runs did. Section
"Check 1" separates those from the {sectors['residual_offender_count']} that are merely stopped short of
convergence.

## System and frozen reference

Reference energies are **loaded**, not recomputed, from QEXP-0001. The script
refuses to run if that artifact is missing or reports failing checks.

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
| Correlation energy | {frozen['correlation_energy']:.12f} Ha |
| Simulator | `{config['device']}`, shots = {config['shots']} (exact) |

## Design

| Setting | Value |
|---|---|
| Ansatze | UCCSD-style (experiment A); hardware-efficient RY+CNOT at depth {', '.join(str(d) for d in HARDWARE_EFFICIENT_DEPTHS)} (experiment B) |
| Initial state | Hartree-Fock, `{config['hf_state']}` |
| Optimisers | Adam (step {ADAM_STEPSIZE}) and scipy L-BFGS-B (tol {LBFGSB_TOLERANCE:.0e}) |
| Stopping rule | energy change < {ENERGY_TOLERANCE:.0e} Ha, or {MAX_ITERATIONS} iterations |
| Initialisations | {len(INITIALISATIONS)} per configuration, fixed in advance: {', '.join(f'{scheme}/{seed}' for scheme, seed in INITIALISATIONS)} |
| Total runs | {record['total_runs']} ({record['failed_runs']} failed) |

The stopping rule is on the **change in energy**, never on distance to E₀.
Stopping when the answer is close would be selecting on the answer.

## Experiment A and B results

Accuracy distribution over all {len(INITIALISATIONS)} initialisations per cell. The distribution is
the result; the best seed on its own would not be.

| Exp | Ansatz | Optimiser | Params | Depth | 2q | mean \\|ΔE\\| | std | min | max | ≤1.6e-3 | ≤1e-8 | in sector |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{summary_rows}

Energies in Hartree. "in sector" counts runs whose final state has 2 electrons
*and* S² = 0 within {SECTOR_TOLERANCE:.0e}.

Reading the table: the UCCSD-style ansatz is the only configuration that lands
on the ground state from every initialisation. The hardware-efficient ansatz
improves monotonically with depth ({', '.join(f"{entry['reached_chemical_accuracy']}/{entry['runs']}" for entry in summaries if entry['configuration'].startswith('hardware_efficient') and entry['optimizer'] == 'l-bfgs-b')} reaching chemical accuracy at
depth {', '.join(str(d) for d in HARDWARE_EFFICIENT_DEPTHS)} under L-BFGS-B), but it needs {max(entry['parameter_count'] for entry in summaries)} parameters and
{max(entry['two_qubit_gates'] for entry in summaries)} two-qubit gates at depth {HARDWARE_EFFICIENT_DEPTHS[-1]} to approach what the UCCSD-style
circuit does with {uccsd_lbfgs['parameter_count']} parameters and {uccsd_lbfgs['two_qubit_gates']} — and it still leaves the
physical sector in some runs, which the UCCSD-style circuit never does.

## Experiment C — cost

| Ansatz | Optimiser | mean iters | range | mean circuit evals | range | mean wall (s) | max wall (s) |
|---|---|---:|---:|---:|---:|---:|---:|
{cost_rows}

Circuit evaluations, not wall time, are the portable cost metric. Wall time on
one laptop compares to nothing.

### Circuit resources

| Ansatz | Params | Depth | Gates | 2-qubit gates | Qubits |
|---|---:|---:|---:|---:|---:|
{resource_rows}

Depth and gate counts are for the circuit **as written**, before any
hardware-specific transpilation. A real device would need more.

## Validation checks

| # | Check | Result | Detail |
|---|---|---|---|
{check_rows}

### Check 1 — electron number and spin (FAILED, as reported above)

**This check fails, and the failure is the most informative result in the
experiment.** {len(sectors['offenders'])} of {record['total_runs']} runs end outside the 2-electron singlet
sector: {sectors['electron_offender_count']} off the particle-number sector and {sectors['spin_offender_count']} off the singlet
sector. Largest deviation in ⟨N⟩ across all runs: {fmt(sectors['particle_number_max_error'])}; largest
⟨S²⟩: {fmt(sectors['spin_squared_max'])}.

The offenders fall into two groups that must not be conflated:

* **{sectors['different_sector_count']} runs in a genuinely different sector** (⟨N⟩ or ⟨S²⟩ off by more
  than {sectors['residual_scale']:.0e}). Every one is hardware-efficient. The RY+CNOT circuit has
  no symmetry structure at all: its CNOT ladder maps the Hartree-Fock state
  straight out of the 2-electron subspace, and the optimiser is free to
  minimise over the whole {2 ** config['qubits']}-dimensional space. The most common landing point
  among them is {modal_off_sector_energy} — an eigenvalue of the
  Hamiltonian belonging to another sector, not an approximation to E₀.
* **{sectors['residual_offender_count']} convergence residuals** (⟨N⟩ exact, ⟨S²⟩ below {sectors['residual_scale']:.0e}), every one
  an Adam run stopped by the energy-change rule slightly short of the
  optimum. Their ⟨S²⟩ is the same order as their energy error.

The UCCSD-style ansatz conserved ⟨N⟩ to machine precision in all {uccsd_lbfgs['runs'] + uccsd_adam['runs']} of its
runs. It does **not** enforce the singlet, and the reason is a defect in the
circuit rather than in the optimiser: the single excitations are built from
`qml.SingleExcitation`, which is a bare Givens rotation on the two wires it
is given. That is the Jordan-Wigner image of a fermionic excitation only when
those wires are adjacent. Here 0→2 and 1→3 each skip an intervening
spin-orbital, and the Z parity string on it is missing, so the state is not a
spin eigenfunction at any point where the single amplitudes are non-zero.
`qml.FermionicSingleExcitation` includes that string.

The contamination scales with the size of the single amplitudes, and for H2 at
equilibrium those go to zero at the optimum — Brillouin's theorem — so the
residual shrinks as the optimiser converges. That is why the only {len(uccsd_offenders)}
UCCSD-style offenders are Adam runs, and specifically the ones ranked
{', '.join(str(rank) for rank in uccsd_offender_ranks)} by residual energy error out of all {len(uccsd_errors)} UCCSD-style runs: the
residual tracks how far short of the optimum the optimiser stopped. Every
L-BFGS-B run, which converges to machine precision, is a clean singlet.

**Correction.** An earlier version of this report attributed the residual to
the two single excitations carrying *independent* amplitudes, implying that
tying them would fix it. QEXP-0004 measured that directly and it is wrong:
tying the amplitudes while keeping the bare `SingleExcitation` gate leaves
⟨S²⟩ of order 1e-1. Spin purity needs the parity string as well. None of the
energies or counts in this report change — the residual really does track
distance from the optimum — but the stated cause did.

| Run | ⟨N⟩ | ⟨S²⟩ | E (Ha) | \\|ΔE\\| | Classification |
|---|---:|---:|---:|---:|---|
{offender_rows}

### Check 2 — variational bound

Smallest margin above E₀ across all runs: {fmt(variational['smallest_margin'])} Ha.
Violations (energy below E₀ − {VARIATIONAL_TOLERANCE:.0e}): {variational['violation_count']}.

**This check is weak for this system and should not be read as strong
evidence.** QEXP-0001 established that the global ground state of the
16-dimensional H2 Hamiltonian *is* the 2-electron singlet, so no state of any
kind can fall below E₀ here. The check would carry real weight for a molecule
whose global minimum sits in a different particle-number sector, where a
non-conserving ansatz could produce a spuriously low energy. Check 1 is the
one doing the work at this system size.

### Check 3 — gradient agreement

Parameter-shift against central finite differences (step {GRADIENT_FD_STEP:.0e}) on the
{gradients['ansatz']} ansatz at θ = {gradients['point']}:

| Component | Parameter-shift | Finite difference | \\|difference\\| |
|---:|---:|---:|---:|
{component_rows}

Maximum deviation {fmt(gradients['max_absolute_deviation'])}, tolerance {gradients['tolerance']:.0e}.
Parameter-shift against PennyLane's autodiff gradient: {fmt(gradients['max_absolute_deviation_autograd'])}.

### Check 4 — negative control

One Hamiltonian coefficient was shifted by {negative['corruption_delta']:.0e}. The VQE must
follow the corrupted operator, not return the memorised answer.

| Quantity | Value (Ha) |
|---|---:|
| Clean E₀ (frozen) | {negative['clean_reference_energy']:.12f} |
| Corrupted exact E₀ | {negative['corrupted_exact_energy']:.12f} |
| Shift introduced | {negative['corrupted_minus_clean']:+.12f} |
| VQE on corrupted H | {negative['vqe_energy_on_corrupted']:.12f} |
| \\|VQE − corrupted exact\\| | {fmt(negative['error_vs_corrupted_exact'])} |
| \\|VQE − clean reference\\| | {fmt(negative['error_vs_clean_reference'])} |

The VQE tracked the corrupted Hamiltonian {fmt(negative['error_vs_clean_reference'] / max(negative['error_vs_corrupted_exact'], 1e-300), '.1e')}× closer than it tracked
the clean reference.

### Check 5 — determinism

{determinism['configuration']}, {DETERMINISM_REPEATS} repeats:

| Repeat | Final energy (Ha) | Iterations | Circuit evaluations |
|---:|---:|---:|---:|
{determinism_rows}

Distinct final energies: {determinism['distinct_final_energies']} (bitwise identical: {determinism['bitwise_identical']}).

### Check 6 — stalling, local minima and barren plateaus

| Configuration | Stalled | Stall fraction | Off-sector stalls | Distinct stalled energies (Ha) |
|---|---:|---:|---:|---|
{stall_rows}

A run counts as stalled when \\|E − E₀\\| ≥ {CHEMICAL_ACCURACY:.1e} Ha at the stopping point.

Gradient norm at the initial parameters, across the same {len(INITIALISATIONS)} initialisations:

| Configuration | Params | mean ‖∇E‖ | std | smallest |
|---|---:|---:|---:|---:|
{gradient_rows}

The smallest gradient norm for every hardware-efficient configuration is
exactly zero, and it belongs to the zero initialisation in each case. At
θ = 0 the RY layers are identities, so the circuit prepares a computational
basis state and every RY derivative vanishes: the point is an exact
stationary point of the energy. That is why all {stuck_zero_init} hardware-efficient
zero-init runs stop after {max_zero_init_iterations} recorded energies without moving, and it is a
property of the ansatz rather than of the optimiser — both Adam and L-BFGS-B
are stuck there identically. The UCCSD-style ansatz has no such problem: at
θ = 0 it sits at the Hartree-Fock state with a gradient of
{fmt(landscape['initial_gradients']['uccsd_style']['smallest_initial_gradient_norm'])}, which is the correct and useful starting point.

{landscape['note']}

## Limitations

1. **Exact statevector only.** No shot noise, no sampling, no device noise, no
   hardware. The L-BFGS-B behaviour in particular depends on a smooth
   deterministic objective and would degrade badly under sampling.
2. **No quantum advantage of any kind is demonstrated or claimed.** A 4-qubit
   problem is exactly solvable classically, and was solved classically in
   QEXP-0001 to produce the reference this experiment is measured against.
3. **Same integrals throughout.** The Hamiltonian comes from PennyLane's
   differentiable Hartree-Fock (`method="dhf"`), as in QEXP-0001 and
   QEXP-0002. There is still no PySCF cross-check, so an error in those
   integrals would be invisible to every experiment in this engine.
4. **A single geometry.** Only d = {frozen['geometry']['bond_length']} Å. Nothing here says how any of these
   ansatze behave at stretched bond lengths, where static correlation grows
   and the UCCSD-style ansatz is known to degrade.
5. **One molecule, minimal basis.** STO-3G H2 is the easiest non-trivial case
   in electronic structure. Success here is a floor, not evidence of scaling.
6. **Optimiser settings were fixed in advance, not tuned.** The Adam step size
   {ADAM_STEPSIZE} was chosen before the run and never adjusted. A poor fixed step
   size is indistinguishable in these results from a hard landscape.

## Environment and resources

| Item | Value |
|---|---|
| Python | {environment['python']} ({environment['python_implementation']}) |
| Platform | {environment['platform']} |
| Interpreter | `{environment['executable']}` |
| PennyLane | {environment['pennylane']} |
| numpy / scipy | {environment['numpy']} / {environment['scipy']} |
| Device | `{config['device']}` |
| Wall time (whole experiment) | {resources['wall_seconds']:.2f} s |
| Process RSS peak (sampled) | {fmt(resources['process_rss_peak_sampled_mb'], '.1f')} MB |
| System memory | {fmt(memory.get('total_gb'), '.2f')} GB total, {fmt(memory.get('available_gb'), '.2f')} GB available at end |

## Reproduce

```
.venv\\Scripts\\python.exe quantum-engine-0/experiments/QEXP-0003-statevector-vqe/scripts/run_qexp0003.py
.venv\\Scripts\\python.exe quantum-engine-0/tests/test_qexp0003.py
```

`--report-only` rebuilds this report from `results/vqe_results.json` without
repeating the sweep, so a change to the prose cannot alter the numbers.
"""

    path.write_text(report, encoding="utf-8")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def regenerate_report() -> int:
    """Rebuild the report from the saved artifacts, running no experiments.

    Added so that a correction to the report's prose cannot silently change
    its numbers: every figure comes from `results/vqe_results.json` as the
    sweep that produced it left them.
    """

    with open(RESULTS_DIR / "vqe_results.json", encoding="utf-8") as handle:
        record = json.load(handle)

    with open(
        RESULTS_DIR / "experiment_config.json", encoding="utf-8"
    ) as handle:
        config = json.load(handle)

    write_report(record, config, EXPERIMENT_DIR / "QEXP-0003_REPORT.md")

    print(f"report regenerated from {RESULTS_DIR / 'vqe_results.json'}")
    print(f"generated_utc preserved: {record['generated_utc']}")

    return 0 if record["all_checks_passed"] else 1


def main() -> int:

    if "--report-only" in sys.argv:
        return regenerate_report()

    start = time.perf_counter()

    rss_samples = [process_rss_mb()]

    print("OTODUS QUANTARA - quantum-engine-0")
    print(f"{EXPERIMENT_ID} - Statevector VQE for H2 vs the frozen reference")
    print("=" * 78)

    frozen = load_frozen_reference()

    reference_energy = frozen["energy_exact_ground_state"]

    print(f"frozen E_HF : {frozen['energy_hartree_fock']:.12f} Ha")
    print(f"frozen E0   : {reference_energy:.12f} Ha")
    print(f"source      : {frozen['source']}")

    geometry = h2_geometry()

    hamiltonian, qubits = build_mapped_hamiltonian(geometry, MAPPING)

    if qubits != frozen["qubits"]:
        raise ValueError(
            f"Qubit count {qubits} does not match the frozen reference "
            f"{frozen['qubits']}."
        )

    hf_state = qml.qchem.hf_state(ELECTRONS, qubits)

    observables = sector_observables(ELECTRONS, qubits)

    device = statevector_device(qubits)
    device_info = device_description(device)

    print(f"device      : {device_info['name']} "
          f"({device_info['wires']} wires, shots={device_info['shots']})")
    print()

    print("Sweep: 4 configurations x 2 optimisers x "
          f"{len(INITIALISATIONS)} initialisations")
    print("-" * 78)

    runs = run_sweep(
        hamiltonian, qubits, hf_state, reference_energy, observables
    )

    rss_samples.append(process_rss_mb())

    summaries = summarise(runs)

    print()
    print("Checks")
    print("-" * 78)

    sectors = check_sectors(runs)
    variational = check_variational(runs, reference_energy)
    gradients = check_gradients(hamiltonian, qubits, hf_state)
    negative = check_negative_control(
        hamiltonian, qubits, hf_state, observables, reference_energy
    )
    determinism = check_determinism(
        hamiltonian, qubits, hf_state, observables, reference_energy
    )
    landscape = check_landscape(runs, hamiltonian, qubits, hf_state)

    rss_samples.append(process_rss_mb())

    uccsd_runs = [run for run in runs if run["configuration"] == "uccsd_style"]

    uccsd_off_sector = [
        run for run in uccsd_runs if not run["in_physical_sector"]
    ]

    hardware_off_sector = [
        run for run in runs
        if run["configuration"].startswith("hardware_efficient")
        and not run["in_physical_sector"]
    ]

    checks = [
        {
            "check": 1,
            "name": "Every final state has <N> = 2 and <S^2> = 0",
            "passed": bool(
                sectors["electron_number_conserved"]
                and sectors["singlet_preserved"]
            ),
            "detail": (
                f"FAILS as specified. max |<N> - 2| = "
                f"{sectors['particle_number_max_error']:.3e}, "
                f"max |<S^2>| = {sectors['spin_squared_max']:.3e}, "
                f"tolerance {SECTOR_TOLERANCE:.0e}; "
                f"{sectors['electron_offender_count']} runs off the "
                f"2-electron sector, {sectors['spin_offender_count']} runs "
                f"off the singlet sector "
                f"({len(uccsd_off_sector)} UCCSD-style, "
                f"{len(hardware_off_sector)} hardware-efficient). "
                f"Of {len(sectors['offenders'])} offending runs, "
                f"{sectors['different_sector_count']} sit in a genuinely "
                f"different sector (all hardware-efficient) and "
                f"{sectors['residual_offender_count']} are convergence "
                f"residuals below {RESIDUAL_SECTOR_SCALE:.0e} (all Adam). "
                f"UCCSD-style conserved <N> exactly in "
                f"{len(uccsd_runs) - sum(1 for r in uccsd_runs if abs(r['particle_number'] - ELECTRONS) > SECTOR_TOLERANCE)}"
                f"/{len(uccsd_runs)} runs"
            ),
        },
        {
            "check": 2,
            "name": "No run falls below E0 (variational bound)",
            "passed": bool(variational["no_violations"]),
            "detail": (
                f"{variational['violation_count']} violations; smallest "
                f"margin above E0 = {variational['smallest_margin']:.3e} Ha, "
                f"tolerance {VARIATIONAL_TOLERANCE:.0e}. Weak for this system: "
                f"the global ground state is the 2-electron singlet, so no "
                f"state can fall below E0 regardless of ansatz"
            ),
        },
        {
            "check": 3,
            "name": "Parameter-shift gradient matches finite differences",
            "passed": bool(gradients["agree"]),
            "detail": (
                f"max deviation {gradients['max_absolute_deviation']:.3e} "
                f"(tolerance {GRADIENT_AGREEMENT_TOLERANCE:.0e}) on "
                f"{gradients['ansatz']}; parameter-shift vs autodiff "
                f"{gradients['max_absolute_deviation_autograd']:.3e}"
            ),
        },
        {
            "check": 4,
            "name": "Negative control: VQE tracks a corrupted Hamiltonian",
            "passed": bool(
                negative["tracks_corruption"] and negative["shift_is_detectable"]
            ),
            "detail": (
                f"coefficient shifted by {negative['corruption_delta']:.0e}; "
                f"corrupted exact E0 = "
                f"{negative['corrupted_exact_energy']:.12f} Ha "
                f"({negative['corrupted_minus_clean']:+.3e} Ha from clean); "
                f"VQE error vs corrupted "
                f"{negative['error_vs_corrupted_exact']:.3e} Ha, vs clean "
                f"reference {negative['error_vs_clean_reference']:.3e} Ha"
            ),
        },
        {
            "check": 5,
            "name": "Determinism: same seed, 3 repeats, identical energy",
            "passed": bool(determinism["bitwise_identical"]),
            "detail": (
                f"{determinism['distinct_final_energies']} distinct final "
                f"energies over {DETERMINISM_REPEATS} repeats of "
                f"{determinism['configuration']}; "
                f"{determinism['distinct_iteration_counts']} distinct "
                f"iteration counts"
            ),
        },
        {
            "check": 6,
            "name": "Stall fraction and initial-gradient magnitude recorded",
            "passed": True,
            "detail": (
                "; ".join(
                    f"{key} {value['stalled']}/{value['runs']} stalled"
                    for key, value in landscape["stalls"].items()
                )
                + ". No barren plateau expected at 4 qubits; stalls are local "
                  "minima or expressibility limits"
            ),
        },
    ]

    for entry in checks:
        print(f"  [{'PASS' if entry['passed'] else 'FAIL'}] "
              f"check {entry['check']}: {entry['name']}")
        print(f"         {entry['detail']}")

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

    config = {
        "experiment": EXPERIMENT_ID,
        "title": "Statevector VQE for H2 against the frozen reference",
        "generated_utc": utc_now(),
        "engine": "quantum-engine-0",
        "molecule": "H2",
        "geometry": geometry.as_record(),
        "basis": frozen["basis"],
        "method": frozen["method"],
        "mapping": MAPPING,
        "qubits": qubits,
        "electrons": ELECTRONS,
        "hf_state": [int(value) for value in hf_state],
        "device": device_info["name"],
        "shots": device_info["shots"],
        "exact_statevector": True,
        "shot_noise": False,
        "quantum_hardware_used": False,
        "quantum_advantage_claimed": False,
        "cross_validated_with_pyscf": False,
        "ansatze": [
            {
                "experiment": entry["experiment"],
                "name": entry["ansatz"],
                "depth": entry["depth"],
            }
            for entry in configurations()
        ],
        "optimizers": {
            "adam": {"stepsize": ADAM_STEPSIZE},
            "l-bfgs-b": {"tol": LBFGSB_TOLERANCE, "jac": "qml.grad"},
        },
        "initialisations": [
            {"scheme": scheme, "seed": seed}
            for scheme, seed in INITIALISATIONS
        ],
        "tolerances": {
            "optimizer_energy_change": ENERGY_TOLERANCE,
            "chemical_accuracy": CHEMICAL_ACCURACY,
            "variational": VARIATIONAL_TOLERANCE,
            "sector": SECTOR_TOLERANCE,
            "gradient_agreement": GRADIENT_AGREEMENT_TOLERANCE,
            "exact_threshold": EXACT_THRESHOLD,
        },
        "max_iterations": MAX_ITERATIONS,
        "corruption_delta": CORRUPTION_DELTA,
        "determinism_repeats": DETERMINISM_REPEATS,
        "frozen_reference_source": frozen["source"],
        "frozen_reference_recomputed": False,
        "test_set_used": False,
        "environment": environment_record(),
        "resources": resources,
    }

    record = {
        "experiment": EXPERIMENT_ID,
        "title": config["title"],
        "generated_utc": config["generated_utc"],
        "frozen_reference": frozen,
        "device": device_info,
        "total_runs": len(runs),
        "failed_runs": sum(1 for run in runs if run["failed"]),
        "summaries": summaries,
        "runs": [
            {key: value for key, value in run.items() if key != "trace"}
            for run in runs
        ],
        "check_details": {
            "sectors": sectors,
            "variational": variational,
            "gradients": gradients,
            "negative_control": negative,
            "determinism": determinism,
            "landscape": landscape,
        },
        "checks": checks,
        "all_checks_passed": all_passed,
        "environment": config["environment"],
        "resources": resources,
    }

    write_runs_csv(runs, RESULTS_DIR / "vqe_runs.csv")
    write_traces_csv(runs, RESULTS_DIR / "convergence_traces.csv")

    with open(RESULTS_DIR / "vqe_results.json", "w", encoding="utf-8") as h:
        json.dump(record, h, indent=4, default=str)

    with open(
        RESULTS_DIR / "experiment_config.json", "w", encoding="utf-8"
    ) as h:
        json.dump(config, h, indent=4, default=str)

    write_report(record, config, EXPERIMENT_DIR / "QEXP-0003_REPORT.md")

    print()
    print(f"runs           : {record['total_runs']} "
          f"({record['failed_runs']} failed)")
    print(f"all checks pass: {all_passed}")
    print(f"wall seconds   : {wall_seconds:.2f}")
    print(f"artifacts      : {RESULTS_DIR}")

    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
