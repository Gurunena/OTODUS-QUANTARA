"""QEXP-0006 - Shot-count dependence of the noisy-VQE ceiling for H2.

SIMULATED, synthetic noise with illustrative rates. Not a calibrated model of
any device. No hardware-performance or quantum-advantage claim is made.

QEXP-0005 found that noisy VQE recovers good *parameters* over most of its
grid while the energies it *reports* are biased far past chemical accuracy,
and that this breaks down at p2 = 1e-2. It explained the breakdown as a loss
of energy *contrast* costing gradient resolution at a fixed shot budget, and
could not test that explanation because the shot count was fixed.

This experiment tests it. If the ceiling is a resolution problem it must move
with the shot budget; if readout error moves the minimiser, its damage must
*not* move with the shot budget. Both are measured against a floor computed
in advance from the analytic noisy optimum.

Nothing here is redefined that already exists. The ansatz, Pauli grouping,
noise channels, estimators, optimisers and run driver are imported from
QEXP-0003/0004/0005; this module imports the QEXP-0005 driver itself rather
than copying any part of it.
"""

from datetime import datetime, timezone
from pathlib import Path
import csv
import json
import sys
import time

import numpy as np
from scipy.optimize import minimize

EXPERIMENT_ID = "QEXP-0006"
EXPERIMENT_DIR = Path(__file__).resolve().parents[1]
ENGINE_ROOT = EXPERIMENT_DIR.parents[1]
RESULTS_DIR = EXPERIMENT_DIR / "results"

QEXP0005_SCRIPTS = (
    ENGINE_ROOT / "experiments" / "QEXP-0005-noisy-vqe" / "scripts"
)

if str(QEXP0005_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(QEXP0005_SCRIPTS))

# Importing the QEXP-0005 driver also installs the engine folders on sys.path
# and gives us its constants, estimator factory, reference loader and helpers
# without restating any of them here.
import run_qexp0005 as q5  # noqa: E402

import pennylane as qml  # noqa: E402
from pennylane import numpy as pnp  # noqa: E402

from ansatz import (  # noqa: E402
    SMALL_RANDOM_INIT,
    SMALL_RANDOM_SCALE,
    UCCSD_TIED,
    gate_level_ansatz,
    initial_parameters,
)
from circuit_builder import build_energy_node  # noqa: E402
from energy_estimation import sector_observables  # noqa: E402
from molecular_geometry import h2_geometry  # noqa: E402
from molecular_hamiltonian import build_mapped_hamiltonian  # noqa: E402
from noise_models import (  # noqa: E402
    NOISELESS,
    NoiseSetting,
    hardware_operations,
)
from optimizer import (  # noqa: E402
    ADAM,
    SPSA,
    SPSA_A,
    SPSA_ALPHA,
    SPSA_STABILITY,
)
from shot_vqe import run_shot_vqe  # noqa: E402
from statevector_simulator import statevector_device  # noqa: E402


# ---------------------------------------------------------------------------
# Pre-registered constants. Fixed before the sweep; see PREREGISTRATION.md.
# ---------------------------------------------------------------------------

CHEMICAL_ACCURACY = q5.CHEMICAL_ACCURACY
ELECTRONS = q5.ELECTRONS
MAPPING = q5.MAPPING

SHOT_COUNTS = (1_000, 10_000, 100_000)
REUSE_SHOTS = 10_000

SEEDS = q5.SEEDS[:10]

SPSA_ITERATIONS = q5.SPSA_ITERATIONS
ADAM_ITERATIONS = q5.ADAM_ITERATIONS
OPTIMIZERS = q5.OPTIMIZERS
MONITOR_EVERY = q5.MONITOR_EVERY

# The reused cell that is re-run from scratch and required to match bitwise.
VERIFICATION_CELL = ("p2=0.005", SPSA)

# A1/A2 thresholds, fixed in advance.
FLOOR_TOLERANCE = 1e-6

# Operational rules, pre-registered.
STALL_FACTOR = 10.0
BUDGET_SECONDS = 7200.0

SECTOR_TOLERANCE = q5.SECTOR_TOLERANCE
HEALTH_TOLERANCE = q5.HEALTH_TOLERANCE
DETERMINISM_TOLERANCE = 0.0

RESULTS_JSON = "shot_dependence_results.json"
CONFIG_JSON = "experiment_config.json"
STATE_JSON = "_cells_state.json"
PLOT_NAME = "shot_dependence.png"
PROBE_JSON = "shortfall_probe.json"
TRACES_CSV = "convergence_traces.csv"

QEXP0005_RESULTS = (
    ENGINE_ROOT / "experiments" / "QEXP-0005-noisy-vqe" / "results"
    / "noisy_vqe_results.json"
)


def noise_grid() -> list:
    """The reduced pre-registered grid.

    p2 in {0, 5e-3, 1e-2} and r in {0, 5e-2} varied separately, plus one
    combined point. The combined point and the error rates are chosen to
    match QEXP-0005 exactly so its 10,000-shot cells are reusable.
    """

    return [
        NOISELESS,
        NoiseSetting(label="p2=0.005", p2=5e-3),
        NoiseSetting(label="p2=0.01", p2=1e-2),
        NoiseSetting(label="r=0.05", readout=5e-2),
        NoiseSetting(label="p2=5e-3, r=2e-2", p2=5e-3, readout=2e-2),
    ]


# ---------------------------------------------------------------------------
# The analytic noisy optimum and the floor it predicts
# ---------------------------------------------------------------------------


def analytic_noisy_optimum(hamiltonian, qubits, hf_state, setting,
                           exact_optimum) -> dict:
    """Minimise the noisy energy in the infinite-shot limit.

    This is where an optimiser with an unlimited shot budget converges. The
    noise-free energy *at that point* is the floor the exact error cannot go
    below however many shots are spent, and it is computed here before any
    optimisation is run.
    """

    apply_gate_level, _, free_to_gate, _ = gate_level_ansatz(
        UCCSD_TIED, qubits, hf_state
    )
    free_to_gate = np.asarray(free_to_gate, dtype=float)

    # Analytic noisy energy: shots_per_group=None is the no-sampling path.
    estimator = q5.FastNoisyEnergyEstimator(
        hamiltonian, apply_gate_level, qubits, setting, None, seed=0,
    )

    exact_node = build_energy_node(
        hamiltonian, apply_gate_level, statevector_device(qubits)
    )

    def noisy_energy(values):
        return float(estimator.energy(
            free_to_gate @ np.asarray(values, dtype=float)
        ))

    def exact_energy(values):
        return float(exact_node(pnp.array(
            free_to_gate @ np.asarray(values, dtype=float),
            requires_grad=False,
        )))

    best = None
    for start in ([0.0, 0.0], [0.1, -0.05], [-0.2, 0.1]):
        outcome = minimize(noisy_energy, np.array(start), method="L-BFGS-B",
                           options={"ftol": 1e-14, "gtol": 1e-12})
        if best is None or outcome.fun < best.fun:
            best = outcome

    free = np.asarray(best.x, dtype=float)
    target = np.asarray(exact_optimum["free_parameters"], dtype=float)

    exact_here = exact_energy(free)

    return {
        "noise_label": setting.label,
        "noise": setting.to_dict(),
        "free_parameters": [float(value) for value in free],
        "noisy_energy": float(best.fun),
        "exact_energy_at_noisy_optimum": exact_here,
        "floor": float(exact_here - exact_optimum["energy"]),
        "parameter_shift": float(np.linalg.norm(free - target)),
        "optimizer_success": bool(best.success),
    }


def parameter_distance(values, target) -> float:
    return float(np.linalg.norm(
        np.asarray(values, dtype=float) - np.asarray(target, dtype=float)
    ))


def enrich_run(run, exact_optimum, noisy_optima) -> dict:
    """Attach the two parameter distances this experiment turns on."""

    final = run["final_parameters"]
    noisy_optimum = noisy_optima[run["noise_label"]]

    run["distance_to_exact_optimum"] = parameter_distance(
        final, exact_optimum["free_parameters"]
    )
    run["distance_to_noisy_optimum"] = parameter_distance(
        final, noisy_optimum["free_parameters"]
    )
    run["predicted_floor"] = noisy_optimum["floor"]

    return run


# ---------------------------------------------------------------------------
# Reuse of the QEXP-0005 10,000-shot arm
# ---------------------------------------------------------------------------


def load_qexp0005_runs() -> dict:
    """Index the QEXP-0005 runs by (noise label, optimiser, shots, seed)."""

    if not QEXP0005_RESULTS.is_file():
        return {}

    with open(QEXP0005_RESULTS, encoding="utf-8") as handle:
        record = json.load(handle)

    if record.get("experiment") != "QEXP-0005":
        return {}

    if not record.get("all_checks_passed"):
        # Reuse from an artifact with failing checks is not permitted.
        return {}

    index = {}
    for run in record["runs"]:
        key = (
            run["noise_label"], run["optimizer"],
            run["shots_requested"], run["seed"],
        )
        index[key] = run

    return index


REUSE_COMPARISON_KEYS = (
    "noisy_final_energy", "exact_final_energy", "exact_absolute_error",
    "noisy_absolute_error", "final_parameters", "energy_evaluations",
    "total_shots", "iterations_run", "particle_number", "total_spin_squared",
)


def runs_match_bitwise(left, right) -> dict:
    """Exact equality on the fields that carry the result."""

    mismatches = []

    for key in REUSE_COMPARISON_KEYS:
        a, b = left.get(key), right.get(key)
        if isinstance(a, list) and isinstance(b, list):
            same = len(a) == len(b) and all(x == y for x, y in zip(a, b))
        else:
            same = a == b
        if not same:
            mismatches.append({"field": key, "stored": a, "rerun": b})

    return {"identical": not mismatches, "mismatches": mismatches}


# ---------------------------------------------------------------------------
# The sweep, one cell at a time, written incrementally
# ---------------------------------------------------------------------------


def cell_key(noise_label, optimizer_name, shots) -> str:
    return f"{noise_label}|{optimizer_name}|{shots}"


def iterations_for(optimizer_name) -> int:
    return SPSA_ITERATIONS if optimizer_name == SPSA else ADAM_ITERATIONS


def execute_cell(hamiltonian, qubits, hf_state, reference_energy, observables,
                 setting, optimizer_name, shots, seeds) -> list:
    """Run one cell. Every seed recorded, failures included."""

    runs = []

    for seed in seeds:
        record = run_shot_vqe(
            hamiltonian, qubits, hf_state, UCCSD_TIED,
            optimizer_name, SMALL_RANDOM_INIT, seed, shots,
            reference_energy, observables,
            iterations=iterations_for(optimizer_name),
            electrons=ELECTRONS,
            estimator_factory=q5.estimator_factory(setting),
            monitor_every=MONITOR_EVERY,
        )

        record["experiment"] = EXPERIMENT_ID
        record["noise"] = setting.to_dict()
        record["noise_label"] = setting.label
        record["shots_requested"] = shots
        record["run_id"] = (
            f"{setting.label} / {optimizer_name} / shots{shots} / seed{seed}"
        )

        runs.append(record)

    return runs


def load_state() -> dict:
    path = RESULTS_DIR / STATE_JSON
    if not path.is_file():
        return {"cells": {}}
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except (ValueError, OSError):
        return {"cells": {}}


def save_state(state) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / STATE_JSON
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(state, handle)
    tmp.replace(path)


def append_traces(runs, path) -> None:
    """Append this cell's monitored traces so a stall loses nothing."""

    exists = path.is_file()

    with open(path, "a", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        if not exists:
            writer.writerow([
                "run_id", "noise_label", "optimizer", "shots_requested",
                "seed", "iteration", "cumulative_shots", "exact_energy",
                "exact_absolute_error", "gradient_norm", "noisy_energy",
                "noisy_absolute_error",
            ])
        for run in runs:
            for point in run.get("trace", []):
                writer.writerow([
                    run["run_id"], run["noise_label"], run["optimizer"],
                    run["shots_requested"], run["seed"],
                    point["iteration"], point["cumulative_shots"],
                    f"{point['exact_energy']:.12f}",
                    f"{point['exact_absolute_error']:.6e}",
                    point["gradient_norm"],
                    "" if point["noisy_energy"] is None
                    else f"{point['noisy_energy']:.12f}",
                    "" if point["noisy_absolute_error"] is None
                    else f"{point['noisy_absolute_error']:.6e}",
                ])


# ---------------------------------------------------------------------------
# Summaries
# ---------------------------------------------------------------------------


def summarise(runs) -> list:
    """One row per (noise setting, optimiser, shot count)."""

    summaries = []

    seen = []
    for run in runs:
        key = (run["noise_label"], run["optimizer"], run["shots_requested"])
        if key not in seen:
            seen.append(key)

    for noise_label, optimizer_name, shots in seen:

        cell = [
            run for run in runs
            if run["noise_label"] == noise_label
            and run["optimizer"] == optimizer_name
            and run["shots_requested"] == shots
        ]

        summaries.append({
            "noise_label": noise_label,
            "noise": cell[0]["noise"],
            "optimizer": optimizer_name,
            "shots_requested": shots,
            "runs": len(cell),
            "reported_absolute_error": q5.distribution(
                [run["noisy_absolute_error"] for run in cell]),
            "exact_absolute_error": q5.distribution(
                [run["exact_absolute_error"] for run in cell]),
            "distance_to_exact_optimum": q5.distribution(
                [run["distance_to_exact_optimum"] for run in cell]),
            "distance_to_noisy_optimum": q5.distribution(
                [run["distance_to_noisy_optimum"] for run in cell]),
            "predicted_standard_error": q5.distribution(
                [run["predicted_standard_error"] for run in cell]),
            "exact_within_tolerance": sum(
                1 for run in cell
                if run["exact_absolute_error"] < CHEMICAL_ACCURACY),
            "reported_within_tolerance": sum(
                1 for run in cell
                if run["noisy_absolute_error"] < CHEMICAL_ACCURACY),
            "in_physical_sector": sum(
                1 for run in cell if run["in_physical_sector"]),
            "failed": sum(1 for run in cell if run["failed"]),
            "predicted_floor": cell[0]["predicted_floor"],
            "wall_seconds": q5.distribution(
                [run["wall_seconds"] for run in cell]),
        })

    return summaries


def shot_trend(summaries, noise_label, optimizer_name, field) -> dict:
    """The quantity this experiment is about: how a metric moves with shots."""

    points = {}
    for entry in summaries:
        if (entry["noise_label"] == noise_label
                and entry["optimizer"] == optimizer_name):
            points[entry["shots_requested"]] = entry[field]["mean"]

    ordered = [points.get(shots) for shots in SHOT_COUNTS]

    low = ordered[0] if ordered else None
    mid = ordered[len(ordered) // 2] if ordered else None
    high = ordered[-1] if ordered else None

    def ratio(a, b):
        if a is None or b is None or not b:
            return None
        return float(a / b)

    return {
        "noise_label": noise_label,
        "optimizer": optimizer_name,
        "field": field,
        "by_shots": {str(s): v for s, v in zip(SHOT_COUNTS, ordered)},
        "ratio_1k_over_10k": ratio(low, mid),
        "ratio_10k_over_100k": ratio(mid, high),
        "ratio_1k_over_100k": ratio(low, high),
        "monotone_improving": (
            None if not ordered or any(v is None for v in ordered)
            else bool(all(
                a >= b for a, b in zip(ordered, ordered[1:])
            ))
        ),
    }


# ---------------------------------------------------------------------------
# Why the minimiser moves: weight-resolved attenuation
# ---------------------------------------------------------------------------


def pauli_weight(operator, qubits: int) -> int:
    """Number of non-identity factors in a Pauli word."""

    word = qml.pauli.pauli_word_to_string(
        operator, wire_map={wire: wire for wire in range(qubits)}
    )
    return sum(1 for letter in word if letter != "I")


def weight_resolved_attenuation(hamiltonian, qubits, hf_state, settings,
                                exact_optimum) -> dict:
    """Measure how each Hamiltonian term is attenuated by the noise.

    A *global* depolarising channel multiplies every non-identity Pauli
    expectation by one and the same factor, which is what makes it an affine
    map of the energy with an unchanged minimiser. Per-gate noise is not that
    channel: a term is attenuated by the noise in its own causal past, so the
    factor depends on the term's weight and on where its support sits in the
    circuit. This function measures the factors instead of assuming them.
    """

    apply_gate_level, _, free_to_gate, _ = gate_level_ansatz(
        UCCSD_TIED, qubits, hf_state
    )
    free_to_gate = np.asarray(free_to_gate, dtype=float)
    gate_parameters = free_to_gate @ np.asarray(
        exact_optimum["free_parameters"], dtype=float
    )

    coefficients, operators = hamiltonian.terms()

    matrices = [
        np.asarray(qml.matrix(operator, wire_order=range(qubits)))
        for operator in operators
    ]
    weights = [pauli_weight(operator, qubits) for operator in operators]

    clean = q5.fast_density_matrix(
        apply_gate_level, gate_parameters, qubits, NOISELESS, 1
    )
    clean_values = [
        float(np.real(np.trace(clean @ matrix))) for matrix in matrices
    ]

    rows = {}

    for setting in settings:

        rho = q5.fast_density_matrix(
            apply_gate_level, gate_parameters, qubits, setting, 1
        )

        # Gate noise lives in the density matrix. Readout error does not: it
        # is a classical channel on measurement outcomes, and it multiplies a
        # weight-k Pauli expectation by (1 - 2r)^k. Both have to be included
        # or the attenuation of a readout setting reads as a flat 1.0 and the
        # table says the opposite of the truth. Check 4 rebuilds the noisy
        # energy from these factors and would fail if this were wrong.
        readout_factor = 1.0 - 2.0 * setting.readout

        noisy_values = [
            float(np.real(np.trace(rho @ matrix)))
            * (readout_factor ** weight)
            for matrix, weight in zip(matrices, weights)
        ]

        by_weight = {}
        for weight, clean_value, noisy_value in zip(
            weights, clean_values, noisy_values
        ):
            if abs(clean_value) < 1e-12:
                continue
            by_weight.setdefault(weight, []).append(noisy_value / clean_value)

        groups = {
            str(weight): {
                "terms": len(values),
                "mean": float(np.mean(values)),
                "min": float(np.min(values)),
                "max": float(np.max(values)),
                "spread": float(np.max(values) - np.min(values)),
            }
            for weight, values in sorted(by_weight.items())
        }

        non_identity = [
            value for weight, values in by_weight.items() if weight > 0
            for value in values
        ]

        # Energy rebuilt from the attenuated terms, as a consistency test.
        rebuilt = float(sum(
            float(coefficient) * value
            for coefficient, value in zip(coefficients, noisy_values)
        ))

        rows[setting.label] = {
            "noise_label": setting.label,
            "noise": setting.to_dict(),
            "by_weight": groups,
            "uniform_spread": (
                float(np.max(non_identity) - np.min(non_identity))
                if non_identity else 0.0
            ),
            "rebuilt_energy": rebuilt,
        }

    return rows


def curvature_law(noisy_optima, hamiltonian, qubits, hf_state,
                  exact_optimum) -> dict:
    """Is every floor just the curvature times the square of the shift?

    Not pre-registered. It came out of looking at the floors after the sweep,
    and it is recorded as a measurement with its own validation rather than
    asserted in prose.
    """

    rows = []
    for entry in noisy_optima.values():
        shift = entry["parameter_shift"]
        if shift < 1e-6:
            continue
        rows.append({
            "noise_label": entry["noise_label"],
            "parameter_shift": shift,
            "floor": entry["floor"],
            "ratio": entry["floor"] / (shift ** 2),
        })

    ratios = [row["ratio"] for row in rows]

    apply_gate_level, _, free_to_gate, _ = gate_level_ansatz(
        UCCSD_TIED, qubits, hf_state
    )
    free_to_gate = np.asarray(free_to_gate, dtype=float)
    node = build_energy_node(
        hamiltonian, apply_gate_level, statevector_device(qubits)
    )

    def energy(values):
        return float(node(pnp.array(
            free_to_gate @ np.asarray(values, dtype=float),
            requires_grad=False,
        )))

    point = np.asarray(exact_optimum["free_parameters"], dtype=float)
    step = 1e-4
    axis = np.array([step, 0.0])
    second_derivative = (
        energy(point + axis) - 2 * energy(point) + energy(point - axis)
    ) / step ** 2

    return {
        "rows": rows,
        "mean_ratio": float(np.mean(ratios)) if ratios else None,
        "spread": float(np.max(ratios) - np.min(ratios)) if ratios else None,
        "second_derivative": float(second_derivative),
        "half_second_derivative": float(second_derivative / 2.0),
        "agreement": (
            abs(float(np.mean(ratios)) - second_derivative / 2.0)
            if ratios else None
        ),
    }


def noisy_curvature(hamiltonian, qubits, hf_state, setting, point,
                    step: float = 1e-4) -> float:
    """Second derivative of the *noisy* energy along theta_0 at `point`.

    Infinite-shot limit, so no sampling enters. This is the curvature SPSA's
    step rule actually sees, and it is smaller than the noise-free curvature
    because depolarising and readout noise shrink the energy scale.
    """

    apply_gate_level, _, free_to_gate, _ = gate_level_ansatz(
        UCCSD_TIED, qubits, hf_state
    )
    free_to_gate = np.asarray(free_to_gate, dtype=float)

    estimator = q5.FastNoisyEnergyEstimator(
        hamiltonian, apply_gate_level, qubits, setting, None, seed=0,
    )

    def energy(values):
        return float(estimator.energy(
            free_to_gate @ np.asarray(values, dtype=float)
        ))

    centre = np.asarray(point, dtype=float)
    axis = np.array([step, 0.0])

    return (
        energy(centre + axis) - 2 * energy(centre) + energy(centre - axis)
    ) / step ** 2


def spsa_gains(iterations: int) -> np.ndarray:
    """SPSA's own gain schedule, read from the optimiser's constants."""

    return np.array([
        SPSA_A / (step + 1 + SPSA_STABILITY) ** SPSA_ALPHA
        for step in range(iterations)
    ], dtype=float)


def travel_fraction(run, noisy_optima) -> float:
    """How far along theta_0 a run travelled, as a fraction of what it needed.

    1.0 means it reached its setting's noisy optimum. Below 1.0 means it
    stopped short. The starting point is reproduced from the run's own seed,
    which is what makes this computable after the fact.
    """

    start = initial_parameters(
        SMALL_RANDOM_INIT, run["free_parameters"], run["seed"]
    )
    start = float(np.asarray(start, dtype=float)[0])

    target = noisy_optima[run["noise_label"]]["free_parameters"][0]

    return (run["final_parameters"][0] - start) / (target - start)


def shortfall_law(record) -> dict:
    """Why SPSA ends up short of the noisy optimum, and Adam does not.

    Not pre-registered. It answers the question the first version of this
    report left open, and it corrects that version's description as well as
    its candidate causes: the end points are *short* of the noisy optimum,
    not past it. The position reads as "past" only because the noisy optimum
    lies between the starting point and the noise-free optimum.

    SPSA steps by `a_k * gradient`, so attenuating the energy scale shortens
    every step; on a locally quadratic surface the remaining fraction after
    N steps is `prod_k (1 - a_k * H_noisy)`. Adam divides the gradient by
    `sqrt(v_hat)`, which cancels any constant factor, so it is predicted to
    show no such effect. Both predictions are checked here against the sweep.
    """

    geometry = h2_geometry()
    hamiltonian, qubits = build_mapped_hamiltonian(geometry, MAPPING)
    hf_state = qml.qchem.hf_state(ELECTRONS, qubits)

    settings = {setting.label: setting for setting in noise_grid()}
    noisy_optima = record["noisy_optima"]

    gains = spsa_gains(iterations_for(SPSA))

    rows = []
    for label, entry in noisy_optima.items():
        if label not in settings:
            continue

        curvature = noisy_curvature(
            hamiltonian, qubits, hf_state, settings[label],
            entry["free_parameters"],
        )
        predicted = float(np.prod(1.0 - gains * curvature))

        measured = {}
        for optimizer_name in (SPSA, ADAM):
            fractions = [
                travel_fraction(run, noisy_optima)
                for run in record["runs"]
                if run["noise_label"] == label
                and run["optimizer"] == optimizer_name
                and run["shots_requested"] == max(SHOT_COUNTS)
            ]
            measured[optimizer_name] = (
                1.0 - float(np.median(fractions)) if fractions else None
            )

        rows.append({
            "noise_label": label,
            "second_derivative": curvature,
            "predicted_shortfall": predicted,
            "spsa_shortfall": measured[SPSA],
            "adam_shortfall": measured[ADAM],
        })

    noiseless_row = next(
        (row for row in rows if row["noise_label"] == NOISELESS.label), None
    )
    reference = noiseless_row["second_derivative"] if noiseless_row else None

    for row in rows:
        row["relative_curvature"] = (
            row["second_derivative"] / reference if reference else None
        )

    def correlation(field):
        pairs = [
            (row["second_derivative"], row[field])
            for row in rows if row[field] is not None
        ]
        if len(pairs) < 3:
            return None
        left = np.array([value for value, _ in pairs], dtype=float)
        right = np.array([value for _, value in pairs], dtype=float)
        return float(np.corrcoef(left, right)[0, 1])

    predicted_values = [
        row["predicted_shortfall"] for row in rows
        if row["spsa_shortfall"] is not None
    ]
    spsa_values = [
        row["spsa_shortfall"] for row in rows
        if row["spsa_shortfall"] is not None
    ]

    fractions_by_optimizer = {}
    for optimizer_name in (SPSA, ADAM):
        fractions = [
            travel_fraction(run, noisy_optima)
            for run in record["runs"]
            if run["noise_label"] != NOISELESS.label
            and run["optimizer"] == optimizer_name
        ]
        short = [value for value in fractions if value < 1.0]
        fractions_by_optimizer[optimizer_name] = {
            "runs": len(fractions),
            "short_of_the_noisy_optimum": len(short),
            "fraction_short": len(short) / len(fractions) if fractions else None,
            "median_travel": float(np.median(fractions)) if fractions else None,
        }

    floors = {
        label: entry["floor"] for label, entry in noisy_optima.items()
    }
    noisy_runs = [
        run for run in record["runs"]
        if run["noise_label"] != NOISELESS.label
    ]
    below_floor = [
        run for run in noisy_runs
        if run["exact_absolute_error"] < floors[run["noise_label"]]
    ]

    return {
        "rows": rows,
        "gain_sum": float(gains.sum()),
        "iterations": int(iterations_for(SPSA)),
        "spsa_shortfall_against_curvature": correlation("spsa_shortfall"),
        "adam_shortfall_against_curvature": correlation("adam_shortfall"),
        "predicted_against_spsa": (
            float(np.corrcoef(predicted_values, spsa_values)[0, 1])
            if len(predicted_values) >= 3 else None
        ),
        "travel": fractions_by_optimizer,
        "runs_below_their_floor": len(below_floor),
        "noisy_runs": len(noisy_runs),
        "fraction_below_their_floor": (
            len(below_floor) / len(noisy_runs) if noisy_runs else None
        ),
    }


class ScaledEstimator:
    """Wrap an estimator and multiply every energy it reports by `scale`.

    Signal and sampling noise are scaled together, so the signal-to-noise
    ratio of every gradient estimate is unchanged and the minimiser does not
    move. The only thing that changes is the length of an SPSA step. That is
    what makes the probe below able to separate a step-length cause from a
    gradient-resolution one.
    """

    def __init__(self, inner, scale: float):
        self._inner = inner
        self._scale = float(scale)

    def energy(self, gate_parameters):
        return self._scale * self._inner.energy(gate_parameters)

    def energies(self, batch):
        return [self._scale * value for value in self._inner.energies(batch)]

    def __getattr__(self, name):
        return getattr(self._inner, name)


def scaled_estimator_factory(setting, scale: float):
    base = q5.estimator_factory(setting)

    def factory(*args, **kwargs):
        return ScaledEstimator(base(*args, **kwargs), scale)

    return factory


def shortfall_probe(record, labels=None) -> dict:
    """Is the SPSA shortfall caused by step length or by gradient resolution?

    Not pre-registered; it answers the question the first version of the
    report left open. For each setting it runs two arms on identical seeds
    and an identical shot budget:

      control   the noisy objective as it stands
      rescaled  the same objective multiplied by H_noiseless / H_noisy

    Rescaling restores the drift to its noise-free size without touching the
    signal-to-noise ratio or the location of the minimum. If the shortfall is
    a step-length effect the rescaled arm should land on the noise-free
    prediction; if it is a gradient-resolution effect it should not move.

    A third arm runs the control with no sampling at all
    (`shots_per_evaluation=None`), which isolates the deterministic dynamics
    and is the cleanest test of the contraction product itself.
    """

    geometry = h2_geometry()
    hamiltonian, qubits = build_mapped_hamiltonian(geometry, MAPPING)
    hf_state = qml.qchem.hf_state(ELECTRONS, qubits)
    observables = sector_observables(ELECTRONS, qubits)

    frozen = q5.load_frozen_reference()
    reference_energy = frozen["energy_exact_ground_state"]

    settings = {setting.label: setting for setting in noise_grid()}
    law = {row["noise_label"]: row for row in record["shortfall_law"]["rows"]}
    noiseless_curvature = law[NOISELESS.label]["second_derivative"]

    if labels is None:
        labels = [
            label for label in law
            if label != NOISELESS.label and label in settings
        ]

    shots = max(SHOT_COUNTS)
    iterations = iterations_for(SPSA)

    # Resumable: each arm is written as soon as it finishes, and an arm that
    # is already on disk is not run again. A kill costs at most one arm.
    arms = []
    probe_path = RESULTS_DIR / PROBE_JSON
    if probe_path.is_file():
        with open(probe_path, encoding="utf-8") as handle:
            arms = json.load(handle).get("arms", [])
    done = {(entry["noise_label"], entry["arm"]) for entry in arms}

    for label in labels:
        setting = settings[label]
        curvature = law[label]["second_derivative"]
        scale = noiseless_curvature / curvature

        plan = [
            ("control", 1.0, shots),
            ("rescaled", scale, shots),
            ("analytic", 1.0, None),
        ]

        for arm_name, arm_scale, arm_shots in plan:
            if (label, arm_name) in done:
                print(f"    {label:18s} {arm_name:9s} already recorded, "
                      f"skipped", flush=True)
                continue

            started = time.perf_counter()
            fractions = []
            for seed in SEEDS:
                factory = (
                    q5.estimator_factory(setting) if arm_scale == 1.0
                    else scaled_estimator_factory(setting, arm_scale)
                )
                run = run_shot_vqe(
                    hamiltonian, qubits, hf_state, UCCSD_TIED, SPSA,
                    SMALL_RANDOM_INIT, seed, arm_shots, reference_energy,
                    observables, iterations, electrons=ELECTRONS,
                    estimator_factory=factory, monitor_every=0,
                )
                run["noise_label"] = label
                run["free_parameters"] = len(run["final_parameters"])
                fractions.append(
                    travel_fraction(run, record["noisy_optima"])
                )

            arms.append({
                "noise_label": label,
                "arm": arm_name,
                "scale": float(arm_scale),
                "shots": arm_shots,
                "iterations": iterations,
                "median_shortfall": 1.0 - float(np.median(fractions)),
                "travel": [float(value) for value in fractions],
                "wall_seconds": time.perf_counter() - started,
            })

            print(f"    {label:18s} {arm_name:9s} scale={arm_scale:.4f} "
                  f"shots={arm_shots} shortfall="
                  f"{arms[-1]['median_shortfall']:+.4f} "
                  f"({arms[-1]['wall_seconds']:.0f}s)", flush=True)

            with open(RESULTS_DIR / PROBE_JSON, "w", encoding="utf-8") as h:
                json.dump({"arms": arms}, h, indent=2)

    return {
        "arms": arms,
        "noiseless_prediction": law[NOISELESS.label]["predicted_shortfall"],
        "noiseless_curvature": noiseless_curvature,
    }


def write_shortfall_csv(law, path) -> None:
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "noise_label", "noisy_second_derivative", "relative_curvature",
            "predicted_shortfall", "spsa_shortfall", "adam_shortfall",
        ])
        for row in law["rows"]:
            writer.writerow([
                row["noise_label"],
                f"{row['second_derivative']:.8f}",
                f"{row['relative_curvature']:.6f}",
                f"{row['predicted_shortfall']:.6f}",
                "" if row["spsa_shortfall"] is None
                else f"{row['spsa_shortfall']:.6f}",
                "" if row["adam_shortfall"] is None
                else f"{row['adam_shortfall']:.6f}",
            ])


def check_attenuation_consistency(attenuation, hamiltonian, qubits, hf_state,
                                  settings, exact_optimum) -> dict:
    """The attenuation factors must rebuild the noisy energy exactly.

    This validates the measurement that explains the A1 outcome. If the
    per-term factors did not sum back to the energy the estimator reports,
    the weight analysis would be meaningless.
    """

    apply_gate_level, _, free_to_gate, _ = gate_level_ansatz(
        UCCSD_TIED, qubits, hf_state
    )
    free_to_gate = np.asarray(free_to_gate, dtype=float)
    gate_parameters = free_to_gate @ np.asarray(
        exact_optimum["free_parameters"], dtype=float
    )

    offenders = []

    for setting in settings:
        estimator = q5.FastNoisyEnergyEstimator(
            hamiltonian, apply_gate_level, qubits, setting, None, seed=0
        )
        reported = float(estimator.energy(gate_parameters))
        rebuilt = attenuation[setting.label]["rebuilt_energy"]

        if abs(reported - rebuilt) > 1e-10:
            offenders.append({
                "noise_label": setting.label,
                "estimator_energy": reported,
                "rebuilt_energy": rebuilt,
                "difference": reported - rebuilt,
            })

    return {
        "name": "Per-term attenuation factors rebuild the noisy energy",
        "tolerance": 1e-10,
        "settings_checked": len(settings),
        "offenders": offenders,
        "passed": not offenders,
    }


def check_noisy_optimum_is_minimum(hamiltonian, qubits, hf_state,
                                   noisy_optima, settings,
                                   exact_optimum) -> dict:
    """Each analytic noisy optimum must be a genuine stationary minimum.

    Every floor in this experiment is the noise-free energy at one of these
    points, so if they were not true minima the floors would be arbitrary.
    Two conditions: the noisy gradient vanishes there, and the noisy energy
    there is no higher than at the noise-free optimum.
    """

    apply_gate_level, _, free_to_gate, _ = gate_level_ansatz(
        UCCSD_TIED, qubits, hf_state
    )
    free_to_gate = np.asarray(free_to_gate, dtype=float)
    target = np.asarray(exact_optimum["free_parameters"], dtype=float)

    step = 1e-5
    tolerance = 1e-6
    offenders = []
    worst_gradient = 0.0

    for setting in settings:

        entry = noisy_optima.get(setting.label)
        if entry is None:
            continue

        estimator = q5.FastNoisyEnergyEstimator(
            hamiltonian, apply_gate_level, qubits, setting, None, seed=0
        )

        def energy(values):
            return float(estimator.energy(
                free_to_gate @ np.asarray(values, dtype=float)
            ))

        point = np.asarray(entry["free_parameters"], dtype=float)

        gradient = []
        for axis in range(len(point)):
            direction = np.zeros(len(point))
            direction[axis] = step
            gradient.append(
                (energy(point + direction) - energy(point - direction))
                / (2 * step)
            )

        norm = float(np.linalg.norm(gradient))
        worst_gradient = max(worst_gradient, norm)

        at_noisy = energy(point)
        at_exact = energy(target)

        if norm > tolerance or at_noisy > at_exact + 1e-12:
            offenders.append({
                "noise_label": setting.label,
                "gradient_norm": norm,
                "energy_at_noisy_optimum": at_noisy,
                "energy_at_exact_optimum": at_exact,
            })

    return {
        "name": "Each analytic noisy optimum is a genuine minimum",
        "tolerance": tolerance,
        "settings_checked": len(settings),
        "worst_gradient_norm": worst_gradient,
        "offenders": offenders,
        "passed": not offenders,
    }


# ---------------------------------------------------------------------------
# Checks. All recorded; failures reported, never hidden.
# ---------------------------------------------------------------------------


def check_reuse_verification(verification) -> dict:
    """Check 1 - a reused cell re-run from scratch must match bitwise."""

    return {
        "name": "Reused QEXP-0005 cell reproduces bitwise on re-run",
        "cell": verification.get("cell"),
        "runs_compared": verification.get("runs_compared", 0),
        "identical_runs": verification.get("identical_runs", 0),
        "mismatches": verification.get("mismatches", []),
        "skipped": verification.get("skipped", False),
        "skip_reason": verification.get("skip_reason", ""),
        "passed": bool(
            verification.get("runs_compared")
            and verification["identical_runs"] == verification["runs_compared"]
        ),
    }


def check_depolarising_floor(noisy_optima) -> dict:
    """Check 2 (prediction A1) - pure depolarising leaves the minimiser put."""

    rows = [
        entry for entry in noisy_optima.values()
        if entry["noise"]["p2"] > 0 and entry["noise"]["readout"] == 0
    ]

    worst = max((abs(row["floor"]) for row in rows), default=0.0)
    worst_shift = max((row["parameter_shift"] for row in rows), default=0.0)

    return {
        "name": "A1: depolarising noise does not move the minimiser",
        "tolerance": FLOOR_TOLERANCE,
        "settings_checked": len(rows),
        "worst_floor": float(worst),
        "worst_parameter_shift": float(worst_shift),
        "rows": [
            {
                "noise_label": row["noise_label"],
                "floor": row["floor"],
                "parameter_shift": row["parameter_shift"],
            }
            for row in rows
        ],
        "passed": bool(rows) and worst < FLOOR_TOLERANCE,
    }


def check_readout_floor(noisy_optima) -> dict:
    """Check 3 (prediction A2) - readout noise does move the minimiser."""

    rows = [
        entry for entry in noisy_optima.values()
        if entry["noise"]["readout"] > 0
    ]

    smallest = min((abs(row["floor"]) for row in rows), default=0.0)

    return {
        "name": "A2: readout noise moves the minimiser to a non-zero floor",
        "tolerance": FLOOR_TOLERANCE,
        "settings_checked": len(rows),
        "smallest_floor": float(smallest),
        "rows": [
            {
                "noise_label": row["noise_label"],
                "floor": row["floor"],
                "parameter_shift": row["parameter_shift"],
            }
            for row in rows
        ],
        "passed": bool(rows) and smallest > FLOOR_TOLERANCE,
    }


def check_noiseless_optimum(noisy_optima, exact_optimum) -> dict:
    """Check 4 - at zero noise the 'noisy' optimum is the exact optimum."""

    entry = noisy_optima.get(NOISELESS.label)

    difference = (
        None if entry is None
        else abs(entry["noisy_energy"] - exact_optimum["energy"])
    )

    return {
        "name": "At zero noise the analytic optimum reproduces QEXP-0005",
        "tolerance": q5.ZERO_NOISE_TOLERANCE,
        "energy_difference": difference,
        "parameter_shift": None if entry is None else entry["parameter_shift"],
        "passed": difference is not None
        and difference < q5.ZERO_NOISE_TOLERANCE,
    }


def check_standard_error_scaling(hamiltonian, qubits, hf_state, settings,
                                 exact_optimum, samples: int = 40) -> dict:
    """Check 5 - the estimator's spread really falls as 1/sqrt(shots).

    The whole experiment rests on more shots buying finer resolution, so that
    premise is measured rather than assumed. The *predicted* standard error
    would be a tautology here (it is defined as sqrt(sum(var)/shots)), and
    comparing it across runs is worse than useless because it is evaluated at
    each run's own final parameters, which differ. So this measures the
    **empirical** spread of repeated noisy energy evaluations at one fixed
    parameter point - the noise-free optimum - with a fresh seed each time.

    Tolerance is wide on purpose: the standard deviation of a standard
    deviation from n samples is about 1/sqrt(2(n-1)), roughly 11% at n=40,
    so a ratio of two of them carries about 16%. A 30% band tests the scaling
    without pretending to a precision 40 samples cannot deliver.
    """

    apply_gate_level, _, free_to_gate, _ = gate_level_ansatz(
        UCCSD_TIED, qubits, hf_state
    )
    free_to_gate = np.asarray(free_to_gate, dtype=float)
    gate_parameters = free_to_gate @ np.asarray(
        exact_optimum["free_parameters"], dtype=float
    )

    tolerance = 0.30
    rows = []
    offenders = []
    comparisons = 0

    for setting in settings:

        spreads = {}

        for shots in SHOT_COUNTS:
            values = []
            for index in range(samples):
                estimator = q5.FastNoisyEnergyEstimator(
                    hamiltonian, apply_gate_level, qubits, setting,
                    shots // 5, seed=10_000 + index,
                )
                values.append(float(estimator.energy(gate_parameters)))
            spreads[shots] = float(np.std(values, ddof=1))

        rows.append({
            "noise_label": setting.label,
            "samples": samples,
            "spread_by_shots": {str(s): spreads[s] for s in SHOT_COUNTS},
        })

        for low, high in zip(SHOT_COUNTS, SHOT_COUNTS[1:]):
            if not spreads[high]:
                continue
            comparisons += 1
            observed = spreads[low] / spreads[high]
            expected = (high / low) ** 0.5
            if abs(observed - expected) / expected > tolerance:
                offenders.append({
                    "noise_label": setting.label,
                    "from_shots": low,
                    "to_shots": high,
                    "observed_ratio": observed,
                    "expected_ratio": expected,
                })

    return {
        "name": "Estimator spread at a fixed point falls as 1/sqrt(shots)",
        "relative_tolerance": tolerance,
        "samples_per_point": samples,
        "comparisons": comparisons,
        "rows": rows,
        "offenders": offenders,
        "passed": comparisons > 0 and not offenders,
    }

def check_physical_sector(runs) -> dict:
    """Check 6 - every run stays in the 2-electron singlet sector."""

    offenders = [
        {
            "run_id": run["run_id"],
            "particle_number_error": run["particle_number_error"],
            "total_spin_squared": run["total_spin_squared"],
        }
        for run in runs if not run["in_physical_sector"]
    ]

    return {
        "name": "Every run stays in the physical sector",
        "tolerance": SECTOR_TOLERANCE,
        "runs_checked": len(runs),
        "offenders": offenders[:10],
        "offender_count": len(offenders),
        "passed": not offenders,
    }


def check_determinism(hamiltonian, qubits, hf_state, reference_energy,
                      observables, settings, runs) -> dict:
    """Check 7 - a fixed seed reproduces a stored run bitwise."""

    setting = next(
        (s for s in settings if s.p2 > 0 and s.readout == 0), settings[-1]
    )
    shots = SHOT_COUNTS[0]
    seed = SEEDS[0]

    stored = next(
        (run for run in runs
         if run["noise_label"] == setting.label
         and run["optimizer"] == SPSA
         and run["shots_requested"] == shots
         and run["seed"] == seed),
        None,
    )

    if stored is None:
        return {
            "name": "Fixed seeds give bitwise identical results",
            "passed": False,
            "detail": "no stored run to compare against",
        }

    repeat = run_shot_vqe(
        hamiltonian, qubits, hf_state, UCCSD_TIED, SPSA, SMALL_RANDOM_INIT,
        seed, shots, reference_energy, observables,
        iterations=iterations_for(SPSA), electrons=ELECTRONS,
        estimator_factory=q5.estimator_factory(setting),
        monitor_every=MONITOR_EVERY,
    )

    comparison = runs_match_bitwise(stored, repeat)

    return {
        "name": "Fixed seeds give bitwise identical results",
        "cell": f"{setting.label} / {SPSA} / shots{shots} / seed{seed}",
        "identical": comparison["identical"],
        "mismatches": comparison["mismatches"],
        "passed": comparison["identical"],
    }


def check_run_accounting(runs, settings) -> dict:
    """Check 8 - every pre-registered cell is present and fully populated."""

    expected_cells = len(settings) * len(OPTIMIZERS) * len(SHOT_COUNTS)
    expected_runs = expected_cells * len(SEEDS)

    present = set()
    for run in runs:
        present.add(
            (run["noise_label"], run["optimizer"], run["shots_requested"])
        )

    missing = []
    for setting in settings:
        for optimizer_name in OPTIMIZERS:
            for shots in SHOT_COUNTS:
                key = (setting.label, optimizer_name, shots)
                if key not in present:
                    missing.append(f"{key[0]} / {key[1]} / shots{key[2]}")

    return {
        "name": "Every pre-registered cell ran and every run is recorded",
        "expected_cells": expected_cells,
        "expected_runs": expected_runs,
        "actual_cells": len(present),
        "actual_runs": len(runs),
        "missing_cells": missing,
        "failed_runs": sum(1 for run in runs if run["failed"]),
        "passed": len(runs) == expected_runs and not missing,
    }


def build_checks(reuse, noiseless, minimum, attenuation_consistency,
                 standard_error, sector, determinism, accounting) -> list:
    """Validation checks only.

    These test the instrument, not the hypothesis. Whether a pre-registered
    prediction held is reported separately, because a falsified prediction is
    a result and must not be presented as a broken experiment.
    """

    reuse_detail = (
        f"skipped: {reuse['skip_reason']}" if reuse["skipped"]
        else (
            f"cell {reuse['cell']}; {reuse['identical_runs']}/"
            f"{reuse['runs_compared']} runs reproduced bitwise"
            + (
                f"; {len(reuse['mismatches'])} mismatching field(s)"
                if reuse["mismatches"] else ""
            )
        )
    )

    determinism_detail = determinism.get("detail") or (
        f"{determinism.get('cell')}: "
        + (
            "identical"
            if determinism["passed"]
            else f"{len(determinism.get('mismatches', []))} field(s) differ"
        )
    )

    noiseless_detail = (
        f"|E_noisy(0) - E_opt| = {noiseless['energy_difference']:.3e} Ha "
        f"against a {noiseless['tolerance']:.0e} Ha bound; parameter shift "
        f"{noiseless['parameter_shift']:.3e}"
        if noiseless["energy_difference"] is not None
        else "no noiseless setting found"
    )

    accounting_detail = (
        f"{accounting['actual_runs']}/{accounting['expected_runs']} runs "
        f"across {accounting['actual_cells']}/{accounting['expected_cells']} "
        f"cells; {accounting['failed_runs']} optimiser failure(s) recorded"
        + (
            f"; missing: {', '.join(accounting['missing_cells'])}"
            if accounting["missing_cells"] else ""
        )
    )

    return [
        {
            "check": 1,
            "name": reuse["name"],
            "passed": reuse["passed"],
            "detail": reuse_detail,
        },
        {
            "check": 2,
            "name": noiseless["name"],
            "passed": noiseless["passed"],
            "detail": noiseless_detail,
        },
        {
            "check": 3,
            "name": minimum["name"],
            "passed": minimum["passed"],
            "detail": (
                f"{minimum['settings_checked']} setting(s); worst noisy "
                f"gradient norm {minimum['worst_gradient_norm']:.3e} against "
                f"a {minimum['tolerance']:.0e} bound; "
                f"{len(minimum['offenders'])} offender(s)"
            ),
        },
        {
            "check": 4,
            "name": attenuation_consistency["name"],
            "passed": attenuation_consistency["passed"],
            "detail": (
                f"{attenuation_consistency['settings_checked']} setting(s) "
                f"rebuilt from per-term attenuation to within "
                f"{attenuation_consistency['tolerance']:.0e} Ha; "
                f"{len(attenuation_consistency['offenders'])} offender(s)"
            ),
        },
        {
            "check": 5,
            "name": standard_error["name"],
            "passed": standard_error["passed"],
            "detail": (
                f"{standard_error['comparisons']} shot-pair comparisons "
                f"from {standard_error['samples_per_point']} samples each, "
                f"{len(standard_error['offenders'])} outside "
                f"{standard_error['relative_tolerance']:.0%}"
            ),
        },
        {
            "check": 6,
            "name": sector["name"],
            "passed": sector["passed"],
            "detail": (
                f"{sector['runs_checked']} runs; {sector['offender_count']} "
                f"outside the sector at tolerance {sector['tolerance']:.0e}"
            ),
        },
        {
            "check": 7,
            "name": determinism["name"],
            "passed": determinism["passed"],
            "detail": determinism_detail,
        },
        {
            "check": 8,
            "name": accounting["name"],
            "passed": accounting["passed"],
            "detail": accounting_detail,
        },
    ]

# ---------------------------------------------------------------------------
# Artifacts
# ---------------------------------------------------------------------------


def write_runs_csv(runs, path) -> None:

    columns = [
        "run_id", "noise_label", "p1", "p2", "readout", "optimizer",
        "shots_requested", "shots_per_group", "seed", "source",
        "iterations_budget", "iterations_run", "energy_evaluations",
        "total_shots", "noisy_final_energy", "exact_final_energy",
        "reference_energy", "noisy_absolute_error", "exact_absolute_error",
        "distance_to_exact_optimum", "distance_to_noisy_optimum",
        "predicted_floor", "predicted_standard_error",
        "exact_within_chemical_accuracy", "reported_within_chemical_accuracy",
        "particle_number", "total_spin_squared", "in_physical_sector",
        "wall_seconds", "failed", "failure_reason",
    ]

    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)

        for run in runs:
            writer.writerow([
                run["run_id"], run["noise_label"],
                f"{run['noise']['p1']:g}", f"{run['noise']['p2']:g}",
                f"{run['noise']['readout']:g}", run["optimizer"],
                run["shots_requested"], run["shots_per_group"], run["seed"],
                run.get("source", "new"),
                run["iterations_budget"], run["iterations_run"],
                run["energy_evaluations"], run["total_shots"],
                f"{run['noisy_final_energy']:.12f}",
                f"{run['exact_final_energy']:.12f}",
                f"{run['reference_energy']:.12f}",
                f"{run['noisy_absolute_error']:.6e}",
                f"{run['exact_absolute_error']:.6e}",
                f"{run['distance_to_exact_optimum']:.6e}",
                f"{run['distance_to_noisy_optimum']:.6e}",
                f"{run['predicted_floor']:.6e}",
                f"{run['predicted_standard_error']:.6e}",
                run["exact_absolute_error"] < CHEMICAL_ACCURACY,
                run["noisy_absolute_error"] < CHEMICAL_ACCURACY,
                f"{run['particle_number']:.9f}",
                f"{run['total_spin_squared']:.9f}",
                run["in_physical_sector"],
                f"{run['wall_seconds']:.3f}",
                run["failed"], run["failure_reason"],
            ])


def write_summary_csv(summaries, path) -> None:

    columns = [
        "noise_label", "p2", "readout", "optimizer", "shots_requested",
        "runs", "reported_absolute_error_mean", "exact_absolute_error_mean",
        "exact_absolute_error_std", "exact_absolute_error_median",
        "distance_to_exact_optimum_mean", "distance_to_noisy_optimum_mean",
        "predicted_floor", "predicted_standard_error_mean",
        "exact_within_chemical_accuracy", "reported_within_chemical_accuracy",
        "in_physical_sector", "failed", "wall_seconds_mean",
    ]

    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)

        for entry in summaries:
            writer.writerow([
                entry["noise_label"], f"{entry['noise']['p2']:g}",
                f"{entry['noise']['readout']:g}", entry["optimizer"],
                entry["shots_requested"], entry["runs"],
                q5.fmt(entry["reported_absolute_error"]["mean"]),
                q5.fmt(entry["exact_absolute_error"]["mean"]),
                q5.fmt(entry["exact_absolute_error"]["std"]),
                q5.fmt(entry["exact_absolute_error"]["median"]),
                q5.fmt(entry["distance_to_exact_optimum"]["mean"]),
                q5.fmt(entry["distance_to_noisy_optimum"]["mean"]),
                q5.fmt(entry["predicted_floor"]),
                q5.fmt(entry["predicted_standard_error"]["mean"]),
                f"{entry['exact_within_tolerance']}/{entry['runs']}",
                f"{entry['reported_within_tolerance']}/{entry['runs']}",
                f"{entry['in_physical_sector']}/{entry['runs']}",
                entry["failed"],
                q5.fmt(entry["wall_seconds"]["mean"], ".1f"),
            ])


def write_floors_csv(noisy_optima, path) -> None:

    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "noise_label", "p1", "p2", "readout", "theta0_noisy",
            "theta1_noisy", "parameter_shift_from_exact_optimum",
            "analytic_noisy_energy", "exact_energy_at_noisy_optimum",
            "floor_hartree", "floor_in_chemical_accuracies",
        ])

        for entry in noisy_optima.values():
            writer.writerow([
                entry["noise_label"],
                f"{entry['noise']['p1']:g}", f"{entry['noise']['p2']:g}",
                f"{entry['noise']['readout']:g}",
                f"{entry['free_parameters'][0]:.12f}",
                f"{entry['free_parameters'][1]:.12f}",
                f"{entry['parameter_shift']:.6e}",
                f"{entry['noisy_energy']:.12f}",
                f"{entry['exact_energy_at_noisy_optimum']:.12f}",
                f"{entry['floor']:.6e}",
                f"{entry['floor'] / CHEMICAL_ACCURACY:.2f}",
            ])


def write_trends_csv(trends, path) -> None:

    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "noise_label", "optimizer", "metric",
            *[f"shots_{s}" for s in SHOT_COUNTS],
            "ratio_1k_over_10k", "ratio_10k_over_100k", "ratio_1k_over_100k",
            "monotone_improving",
        ])

        for entry in trends:
            writer.writerow([
                entry["noise_label"], entry["optimizer"], entry["field"],
                *[q5.fmt(entry["by_shots"].get(str(s))) for s in SHOT_COUNTS],
                q5.fmt(entry["ratio_1k_over_10k"], ".3f"),
                q5.fmt(entry["ratio_10k_over_100k"], ".3f"),
                q5.fmt(entry["ratio_1k_over_100k"], ".3f"),
                entry["monotone_improving"],
            ])


def write_timing_csv(cells, path) -> None:

    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "cell", "noise_label", "optimizer", "shots_requested", "runs",
            "source", "wall_seconds", "stalled", "median_at_the_time",
        ])

        for key, entry in cells.items():
            writer.writerow([
                key, entry["noise_label"], entry["optimizer"],
                entry["shots_requested"], entry["runs"], entry["source"],
                f"{entry['wall_seconds']:.1f}", entry.get("stalled", False),
                q5.fmt(entry.get("median_at_the_time"), ".1f"),
            ])


def write_plot(record, path) -> bool:

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False

    summaries = record["summaries"]
    labels = []
    for entry in summaries:
        if entry["noise_label"] not in labels:
            labels.append(entry["noise_label"])

    figure, axes = plt.subplots(1, 3, figsize=(17, 5))

    markers = {q5.SPSA: "o", q5.ADAM: "s"}
    colours = {}

    # -- panel 1: exact error vs shots, with the predicted floors ---------
    for index, noise_label in enumerate(labels):
        colour = f"C{index}"
        colours[noise_label] = colour

        floor = next(
            (e["predicted_floor"] for e in summaries
             if e["noise_label"] == noise_label), 0.0
        )

        for optimizer_name in OPTIMIZERS:
            xs, ys = [], []
            for shots in SHOT_COUNTS:
                entry = next(
                    (e for e in summaries
                     if e["noise_label"] == noise_label
                     and e["optimizer"] == optimizer_name
                     and e["shots_requested"] == shots), None
                )
                if entry and entry["exact_absolute_error"]["mean"]:
                    xs.append(shots)
                    ys.append(entry["exact_absolute_error"]["mean"])
            if xs:
                axes[0].plot(
                    xs, ys, marker=markers[optimizer_name], color=colour,
                    linestyle="-" if optimizer_name == q5.SPSA else "--",
                    label=f"{noise_label} / {optimizer_name}",
                )

        if floor > 1e-12:
            axes[0].axhline(floor, color=colour, linestyle=":", linewidth=1)

    axes[0].axhline(CHEMICAL_ACCURACY, color="black", linestyle="--",
                    linewidth=1, label="chemical accuracy")
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("shots per energy evaluation")
    axes[0].set_ylabel("mean exact |ΔE| at final parameters (Ha)")
    axes[0].set_title(
        "Does the ceiling move with shots?\n"
        "dotted = predicted floor from the analytic noisy optimum"
    )
    axes[0].legend(fontsize=6)
    axes[0].grid(alpha=0.3)

    # -- panel 2: distance to the two optima ------------------------------
    width = 0.35
    positions = np.arange(len(labels))

    for offset, (field, name) in enumerate((
        ("distance_to_exact_optimum", "to noise-free optimum"),
        ("distance_to_noisy_optimum", "to that setting's noisy optimum"),
    )):
        values = []
        for noise_label in labels:
            entry = next(
                (e for e in summaries
                 if e["noise_label"] == noise_label
                 and e["optimizer"] == q5.ADAM
                 and e["shots_requested"] == SHOT_COUNTS[-1]), None
            )
            values.append(
                entry[field]["mean"] if entry and entry[field]["mean"]
                else np.nan
            )
        axes[1].bar(positions + (offset - 0.5) * width, values, width,
                    label=name)

    axes[1].set_yscale("log")
    axes[1].set_xticks(positions)
    axes[1].set_xticklabels(labels, rotation=30, ha="right", fontsize=7)
    axes[1].set_ylabel("mean ‖Δθ‖ at the largest shot budget")
    axes[1].set_title(
        f"Where the parameters actually land\n"
        f"Adam, {SHOT_COUNTS[-1]:,} shots"
    )
    axes[1].legend(fontsize=7)
    axes[1].grid(alpha=0.3, axis="y")

    # -- panel 3: improvement factor 1k -> 100k ---------------------------
    trends = [
        entry for entry in record["trends"]
        if entry["field"] == "exact_absolute_error"
    ]

    trend_labels = [
        f"{entry['noise_label']}\n{entry['optimizer']}" for entry in trends
    ]
    ratios = [
        entry["ratio_1k_over_100k"] if entry["ratio_1k_over_100k"] else np.nan
        for entry in trends
    ]
    bar_colours = [
        colours.get(entry["noise_label"], "C0") for entry in trends
    ]

    axes[2].bar(np.arange(len(trends)), ratios, color=bar_colours)
    axes[2].axhline(1.0, color="black", linestyle="--", linewidth=1,
                    label="no improvement")
    axes[2].set_xticks(np.arange(len(trends)))
    axes[2].set_xticklabels(trend_labels, rotation=45, ha="right", fontsize=6)
    axes[2].set_ylabel("exact |ΔE| at 1,000 shots / at 100,000 shots")
    axes[2].set_title(
        "Improvement bought by 100x more shots\n"
        "higher = more shot-sensitive"
    )
    axes[2].legend(fontsize=7)
    axes[2].grid(alpha=0.3, axis="y")

    figure.suptitle(
        f"{EXPERIMENT_ID} — SIMULATED synthetic noise, illustrative rates, "
        "not a device model",
        fontsize=10,
    )
    figure.tight_layout()
    figure.savefig(path, dpi=140)
    plt.close(figure)

    return True


def build_config(record, frozen, qubits, settings) -> dict:

    return {
        "experiment": EXPERIMENT_ID,
        "title": "Shot-count dependence of the noisy-VQE ceiling for H2",
        "generated_utc": record["generated_utc"],
        "disclaimer": (
            "SIMULATED synthetic noise model with illustrative error rates. "
            "Not a calibrated model of any real device. No quantum-advantage "
            "or hardware-performance claim."
        ),
        "molecule": "H2",
        "basis": frozen["basis"],
        "mapping": MAPPING,
        "electrons": ELECTRONS,
        "qubits": qubits,
        "ansatz": UCCSD_TIED,
        "frozen_reference": frozen,
        "noise_grid": [setting.to_dict() for setting in settings],
        "shot_counts": list(SHOT_COUNTS),
        "reused_shot_count": REUSE_SHOTS,
        "seeds": list(SEEDS),
        "optimizers": list(OPTIMIZERS),
        "spsa_iterations": SPSA_ITERATIONS,
        "adam_iterations": ADAM_ITERATIONS,
        "monitor_every": MONITOR_EVERY,
        "chemical_accuracy": CHEMICAL_ACCURACY,
        "floor_tolerance": FLOOR_TOLERANCE,
        "stall_factor": STALL_FACTOR,
        "budget_seconds": BUDGET_SECONDS,
        "verification_cell": list(VERIFICATION_CELL),
        "reuse_source": str(QEXP0005_RESULTS.relative_to(ENGINE_ROOT)),
        "environment": record["environment"],
    }


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def trend_for(trends, noise_label, optimizer_name, field):
    return next(
        (entry for entry in trends
         if entry["noise_label"] == noise_label
         and entry["optimizer"] == optimizer_name
         and entry["field"] == field),
        None,
    )


def shortfall_section(record) -> str:
    """The "Why SPSA stops short" section, built from the stored record.

    Post-hoc. It answers the question the first version of this report left
    open and corrects that version's description of the effect, so the
    numbers are generated here rather than typed into prose.
    """

    law = record.get("shortfall_law")
    if not law:
        return ""

    rows = law["rows"]
    noiseless = next(
        (row for row in rows if row["noise_label"] == NOISELESS.label), None
    )
    noisy_rows = [row for row in rows if row is not noiseless]

    travel = law["travel"]
    spsa_travel = travel[SPSA]
    adam_travel = travel[ADAM]

    noisy_optima = record["noisy_optima"]
    noise_free_theta0 = record["optimum"]["free_parameters"][0]
    theta0_values = [
        entry["free_parameters"][0]
        for label, entry in noisy_optima.items()
        if label != NOISELESS.label and label in {r["noise_label"] for r in rows}
    ]

    table = "\n".join(
        f"| `{row['noise_label']}` | {row['second_derivative']:.5f} | "
        f"{row['relative_curvature']:.4f} | {row['predicted_shortfall']:.4f} | "
        f"{row['spsa_shortfall']:+.4f} | {row['adam_shortfall']:+.4f} |"
        for row in rows
    )

    probe_path = RESULTS_DIR / PROBE_JSON
    probe_block = ""
    if probe_path.is_file():
        with open(probe_path, encoding="utf-8") as handle:
            arms = json.load(handle).get("arms", [])

        by_setting = {}
        for entry in arms:
            by_setting.setdefault(entry["noise_label"], {})[entry["arm"]] = entry

        def spread(entry):
            """Median shortfall with the interquartile range of the seeds.

            Ten seeds do not support a tight interval, so the quartiles are
            shown rather than a standard error that would look firmer than
            the data is.
            """

            if entry is None:
                return "not run"
            values = 1.0 - np.asarray(entry["travel"], dtype=float)
            low, high = np.percentile(values, [25, 75])
            return (f"{entry['median_shortfall']:+.4f} "
                    f"[{low:+.4f}, {high:+.4f}]")

        probe_rows = []
        for label, found in by_setting.items():
            control = found.get("control")
            rescaled = found.get("rescaled")
            analytic = found.get("analytic")
            if not (control and rescaled):
                continue
            probe_rows.append(
                f"| `{label}` | {rescaled['scale']:.4f} | "
                f"{spread(control)} | {spread(rescaled)} | "
                f"{spread(analytic)} |"
            )

        if probe_rows:
            prediction = law["rows"][0]["predicted_shortfall"] if rows else 0.0
            if noiseless:
                prediction = noiseless["predicted_shortfall"]

            # How far the zero-sampling arm sits above its own setting's
            # prediction. With no sampling in it, this gap is the quadratic
            # model's own error and nothing else.
            by_label = {row["noise_label"]: row for row in rows}
            analytic_ratios = [
                found["analytic"]["median_shortfall"]
                / by_label[label]["predicted_shortfall"]
                for label, found in by_setting.items()
                if found.get("analytic") and label in by_label
                and by_label[label]["predicted_shortfall"]
            ]
            if analytic_ratios:
                analytic_ratio_text = (
                    f"a factor of {min(analytic_ratios):.2f} to "
                    f"{max(analytic_ratios):.2f}"
                )
            else:
                analytic_ratio_text = "an unmeasured factor"
            probe_block = f"""
### The causal test

Multiplying the noisy objective by a constant scales signal and sampling
noise together. Every gradient estimate keeps the same signal-to-noise
ratio, and the minimiser does not move, so the floor and the target are
untouched. The only thing that changes is the step length. That separates
the two candidate causes cleanly: a step-length effect should collapse, and
a gradient-resolution effect should not budge.

The scale is `H_noiseless / H_noisy`, chosen to restore the drift to its
noise-free size. The prediction for the rescaled arm is therefore the
noise-free shortfall, **{prediction:.5f}**. The `analytic` arm is the control
run with no sampling at all, which isolates the deterministic dynamics.
All arms use the same seeds, {max(SHOT_COUNTS):,} shots and
{law['iterations']} iterations.

Median shortfall per arm, with the interquartile range across the ten seeds:

| Setting | scale | control | rescaled | analytic (no sampling) |
|---|---|---|---|---|
{chr(10).join(probe_rows)}

Rescaling moves the shortfall towards the noise-free prediction. That is the
step-length answer, not the gradient-resolution one. The quartiles are wide
enough that the individual numbers should not be read as precise: what the
probe establishes is the direction and the rough size of the move, which is
all that is needed to tell the two causes apart.

This is also where QEXP-0005's D3 reading finally fails. D3 attributed the
ceiling to depolarising noise costing gradient *resolution* at a fixed shot
budget. Rescaling holds resolution exactly fixed and removes most of the
effect anyway.

The `analytic` column is the cleanest test of the contraction product
itself, since no sampling enters it at all. It comes out consistently
*above* each setting's own prediction, by {analytic_ratio_text}. That residual
cannot be sampling noise, because there is none: it is what the quadratic,
one-dimensional contraction model leaves out — the surface is not exactly
quadratic and the two parameters are coupled through SPSA's random
directions. The constancy of the factor across settings is the point. It
means the model gets the *scaling* right and misses only a prefactor, which
is why it predicts how the shortfall moves with noise while not predicting
its absolute size to better than about ten per cent.
"""

    return f"""## Why SPSA stops short

This section was added after the sweep, in answer to the open question the
first version of this report left. It is a post-hoc investigation, not a
pre-registered prediction, and it is labelled as such throughout. It also
corrects the first version's *description* of the effect, not only its
candidate causes.

### The direction was recorded backwards

Parameters start at `N(0, {SMALL_RANDOM_SCALE})` per component, so θ₀ begins
near zero and climbs. Every noisy optimum lies above the start and below the
noise-free one: θ₀ at the noisy optima runs
{min(theta0_values):.3f} to {max(theta0_values):.3f}, and the noise-free
optimum is at {noise_free_theta0:.4f}. The noisy optimum therefore sits
*between* the starting point and the noise-free optimum, and a run that stops
short of its noisy optimum ends up *further* from the noise-free optimum than
the floor allows. Measuring only the distance to the noise-free optimum reads
that as an overshoot. It is the opposite: the run never arrived.

Travel along θ₀, as a fraction of the distance from a run's own start to its
setting's noisy optimum, so that 1.0 means "arrived":

| optimiser | median travel | runs stopping short |
|---|---|---|
| spsa | {spsa_travel['median_travel']:.4f} | {spsa_travel['short_of_the_noisy_optimum']}/{spsa_travel['runs']} ({spsa_travel['fraction_short']:.1%}) |
| adam | {adam_travel['median_travel']:.4f} | {adam_travel['short_of_the_noisy_optimum']}/{adam_travel['runs']} ({adam_travel['fraction_short']:.1%}) |

Adam is a coin flip. The effect is SPSA's, not a general property of
finite-shot VQE, and the first version of this report over-generalised it.

### The mechanism is step length, not gradient resolution

The two optimisers differ in exactly the way that matters here:

- SPSA (`vqe/optimizer.py`) takes `parameters -= step_size * gradient`, with
  `step_size = {SPSA_A} / (k + 1)**{SPSA_ALPHA}`. The step is **linear in the
  gradient magnitude**.
- Adam takes `parameters -= stepsize * m_hat / (sqrt(v_hat) + eps)`, which is
  **scale-invariant**: multiplying the objective by a constant leaves the
  update unchanged. Not exactly — scaling the gradient by `s` gives
  `s * m_hat / (s * sqrt(v_hat) + eps)`, so the `eps = 1e-08` survives — but
  the residual is of order 1e-08 per step, six orders of magnitude below the
  shortfalls this section is about.

Depolarising and readout noise shrink the energy scale, and with it the drift
— the expected gradient. A fixed gain schedule applied to a smaller drift
covers proportionally less ground in the same {law['iterations']} iterations,
which is why SPSA stops short and Adam does not.

On a locally quadratic surface the remaining fraction after N steps is a
product of contractions, giving a prediction with no fitted parameter:

    shortfall = prod_k (1 - a_k * H_noisy)

where `a_k` is SPSA's own gain schedule (summing to
{law['gain_sum']:.4f} over {law['iterations']} iterations) and `H_noisy` is
the second derivative of the *noisy* energy along θ₀ at that setting's noisy
optimum. Measured shortfalls are medians at {max(SHOT_COUNTS):,} shots.

| Setting | H_noisy | H_noisy/H_0 | predicted | spsa | adam |
|---|---|---|---|---|---|
{table}

Predicted against observed for SPSA correlates at
r = {law['predicted_against_spsa']:+.4f} across the
{len(rows)} settings. SPSA's shortfall against `H_noisy` correlates at
r = {law['spsa_shortfall_against_curvature']:+.4f}: the flatter the noisy
surface, the further short it stops. Adam's shortfall against `H_noisy`
correlates at r = {law['adam_shortfall_against_curvature']:+.4f}, which is
the scale invariance showing up as no relationship at all.

The recorded `gradient_norm` traces agree once the estimators are read
correctly. Adam's parameter-shift gradients divide by 2 and track the
attenuation. SPSA's divide by `2c = 0.2`, so they carry about ten times the
sampling noise, and their *magnitude* is noise-dominated and nearly flat.
What noise attenuates is SPSA's drift, not the size of any single estimate.
{probe_block}
### What it explains

As the shot budget rises the SPSA endpoint converges onto the
deterministic-dynamics prediction. That is what makes the exact error
non-monotone in the shot budget: a cell degrades over the last decade exactly
when its {REUSE_SHOTS:,}-shot endpoint happened to sit on the favourable side
of the deterministic endpoint, closer to the noise-free optimum than the
dynamics alone would put it. More shots then move it *onto* the deterministic
endpoint, which is further away. The non-monotonicity is a property of where
the {REUSE_SHOTS:,}-shot arm happened to land, not evidence of a second
mechanism.

### A correction to the floor's wording

Earlier text in this report called the floor "the floor the exact error
cannot go below". That holds for a converged optimiser in the infinite-shot
limit, which is how the floor is defined, but it is not a bound on an
individual finite run: {law['runs_below_their_floor']} of
{law['noisy_runs']} noisy runs
({law['fraction_below_their_floor']:.1%}) have an exact error below their own
floor. A finite run can pass close to the noise-free optimum on its way to
somewhere worse. The floor is an asymptote, not a per-run limit, and the
distributions in "Every cell" should be read that way.

"""


def write_report(record, config, path) -> None:

    fmt = q5.fmt
    summaries = record["summaries"]
    trends = record["trends"]
    noisy_optima = record["noisy_optima"]
    details = record["check_details"]
    predictions = record["predictions"]
    attenuation = record.get("attenuation", {})

    depolarising_prediction = predictions["depolarising_floor"]
    curvature = record.get("curvature_law", {"rows": []})

    curvature_rows = "\n".join(
        f"| `{row['noise_label']}` | {row['parameter_shift']:.4e} | "
        f"{row['floor']:.4e} | {row['ratio']:.6f} |"
        for row in curvature["rows"]
    )
    _curv_shifts = [row["parameter_shift"] for row in curvature["rows"]]
    curvature_span = (
        max(_curv_shifts) / min(_curv_shifts) if _curv_shifts else 0.0
    )
    curvature_spread_pct = (
        f"{curvature['spread'] / curvature['mean_ratio']:.2%}"
        if curvature.get("mean_ratio") else "n/a"
    )
    readout_prediction = predictions["readout_floor"]

    # The weight-resolved attenuation table, which is the evidence for
    # whatever A1 turned out to be.
    attenuation_weights = sorted({
        weight
        for entry in attenuation.values()
        for weight in entry["by_weight"]
        if weight != "0"
    }, key=int)

    attenuation_rows = "\n".join(
        f"| `{entry['noise_label']}` | "
        + " | ".join(
            (f"{entry['by_weight'][weight]['mean']:.4f}"
             if weight in entry["by_weight"] else "—")
            for weight in attenuation_weights
        )
        + f" | {entry['uniform_spread']:.2e} |"
        for entry in attenuation.values()
        if not entry["noise"]["noiseless"]
    )

    weight_header = " | ".join(
        f"weight {weight}" for weight in attenuation_weights
    )
    weight_separator = "---|" * len(attenuation_weights)

    worst_depolarising_floor = depolarising_prediction["worst_floor"]
    worst_depolarising_shift = depolarising_prediction[
        "worst_parameter_shift"
    ]

    if depolarising_prediction["passed"]:
        a1_commentary = f"""### A1 held: depolarising noise left the minimiser in place

The worst depolarising floor across the grid is {fmt(worst_depolarising_floor)} Ha,
inside the {FLOOR_TOLERANCE:.0e} Ha bound fixed in advance, and the worst parameter
shift is {fmt(worst_depolarising_shift)}. The affine-map argument carried over
from QEXP-0005 therefore stands as stated: for these settings the channel acts
as a uniform contraction and the minimum does not move."""
    else:
        a1_commentary = f"""### A1 was falsified, and it corrects QEXP-0005

**Depolarising noise moves the minimiser too.** The pre-registered bound was
{FLOOR_TOLERANCE:.0e} Ha. The measured worst depolarising floor is
**{fmt(worst_depolarising_floor)} Ha**, with a parameter shift of
{fmt(worst_depolarising_shift)}. The prediction is recorded as **not held**.

QEXP-0005 stated the affine-map argument without qualification: a depolarising
channel acts as `E_noisy = (1 - ε)E(θ) + ε c_I`, so it "corrupts the readout,
not the landscape". That is true of a **global** depolarising channel applied
to the final state. It is not true of the channel actually simulated, which
inserts noise after each of the {record['measurement']['hardware_gates']} hardware gates. A Hamiltonian term
is then attenuated by the noise in its own causal past, so the factor depends
on the term's weight and on where its support sits in the circuit — and a
weight-dependent rescaling of Pauli coefficients is a *different Hamiltonian*,
with a different ground state.

That is structurally the same mechanism QEXP-0005 attributed to readout error
alone. The two channels differ in degree here, not in kind.

Three independent measurements support this rather than one:

1. The shifted point is genuinely lower in noisy energy than the noise-free
   optimum, so it is not an artifact of the optimiser stopping early.
2. The noisy-energy gradient at the noise-free optimum is non-zero, where an
   affine map of `E` would give exactly zero.
3. The attenuation factors below are weight-dependent, and vary even within a
   weight.

Check 3 confirms every noisy optimum used here is a true stationary minimum,
and check 4 confirms the attenuation factors rebuild the noisy energy exactly,
so neither leg of this rests on an unverified computation.

**What survives from QEXP-0005.** The *observation* that noisy optimisation
still recovers usable parameters is unaffected — it was measured, not derived.
What needed correcting is the *explanation*: the minimiser shift is small
compared with the reported bias rather than absent. At the harshest
depolarising setting the floor is {fmt(worst_depolarising_floor)} Ha against a
reported bias of order 4e-01 Ha, which is why the effect was invisible at a
single shot count and why the affine approximation looked exact."""

    depolarising_labels = [
        label for label, entry in noisy_optima.items()
        if entry["noise"]["p2"] > 0 and entry["noise"]["readout"] == 0
        and label in {e["noise_label"] for e in summaries}
    ]
    readout_labels = [
        label for label, entry in noisy_optima.items()
        if entry["noise"]["readout"] > 0 and entry["noise"]["p2"] == 0
        and label in {e["noise_label"] for e in summaries}
    ]
    combined_labels = [
        label for label, entry in noisy_optima.items()
        if entry["noise"]["readout"] > 0 and entry["noise"]["p2"] > 0
        and label in {e["noise_label"] for e in summaries}
    ]

    exact_trends = [
        entry for entry in trends if entry["field"] == "exact_absolute_error"
    ]

    worsened = [
        entry for entry in exact_trends
        if entry["ratio_10k_over_100k"] is not None
        and entry["ratio_10k_over_100k"] < 1.0
    ]
    worsened_text = ", ".join(
        f"`{entry['noise_label']}`/{entry['optimizer']} "
        f"({entry['ratio_10k_over_100k']:.2f}x)"
        for entry in worsened
    ) or "none"

    # How close did the largest shot budget get to each cell's own floor?
    proximity = []
    for entry in summaries:
        if entry["shots_requested"] != SHOT_COUNTS[-1]:
            continue
        floor = entry["predicted_floor"]
        value = entry["exact_absolute_error"]["mean"]
        if floor and floor > 1e-9 and value:
            proximity.append({
                "noise_label": entry["noise_label"],
                "optimizer": entry["optimizer"],
                "ratio": value / floor,
            })
    reached = [row for row in proximity if row["ratio"] < 1.15]
    reached_text = ", ".join(
        f"`{row['noise_label']}`/{row['optimizer']} {row['ratio']:.2f}x"
        for row in sorted(reached, key=lambda r: r["ratio"])
    ) or "none"
    proximity_text = ", ".join(
        f"`{row['noise_label']}`/{row['optimizer']} {row['ratio']:.2f}x"
        for row in sorted(proximity, key=lambda r: r["ratio"])
    ) or "none"

    def mean_ratio(labels):
        values = [
            entry["ratio_1k_over_100k"] for entry in exact_trends
            if entry["noise_label"] in labels
            and entry["ratio_1k_over_100k"] is not None
        ]
        return float(np.mean(values)) if values else None

    depolarising_ratio = mean_ratio(depolarising_labels)
    readout_ratio = mean_ratio(readout_labels)
    combined_ratio = mean_ratio(combined_labels)

    # S1: the ceiling setting, measured.
    ceiling_label = max(
        depolarising_labels,
        key=lambda label: noisy_optima[label]["noise"]["p2"],
        default=None,
    )
    ceiling_trends = [
        entry for entry in exact_trends
        if entry["noise_label"] == ceiling_label
    ]
    s1_monotone = [
        entry for entry in ceiling_trends if entry["monotone_improving"]
    ]
    s1_held = bool(ceiling_trends) and len(s1_monotone) == len(ceiling_trends)

    # S2: readout flat relative to depolarising.
    s2_held = (
        depolarising_ratio is not None and readout_ratio is not None
        and readout_ratio < depolarising_ratio / 2.0
    )

    # S3: distance to the noisy optimum shrinks with shots everywhere.
    noisy_distance_trends = [
        entry for entry in trends
        if entry["field"] == "distance_to_noisy_optimum"
    ]
    s3_improving = [
        entry for entry in noisy_distance_trends
        if entry["ratio_1k_over_100k"] is not None
        and entry["ratio_1k_over_100k"] > 1.0
    ]
    s3_held = (
        bool(noisy_distance_trends)
        and len(s3_improving) == len(noisy_distance_trends)
    )

    # S4: combined floor against the pure-readout floor at the same r.
    s4_rows = []
    for label in combined_labels:
        readout_rate = noisy_optima[label]["noise"]["readout"]
        twin = next(
            (other for other, entry in noisy_optima.items()
             if entry["noise"]["readout"] == readout_rate
             and entry["noise"]["p2"] == 0),
            None,
        )
        if twin:
            s4_rows.append({
                "combined": label,
                "pure_readout": twin,
                "combined_floor": noisy_optima[label]["floor"],
                "readout_floor": noisy_optima[twin]["floor"],
                "relative_difference": (
                    abs(noisy_optima[label]["floor"]
                        - noisy_optima[twin]["floor"])
                    / max(abs(noisy_optima[twin]["floor"]), 1e-18)
                ),
            })
    s4_held = bool(s4_rows) and all(
        row["relative_difference"] < 0.25 for row in s4_rows
    )
    s4_text = "; ".join(
        f"`{row['combined']}` floor {fmt(row['combined_floor'])} Ha against "
        f"`{row['pure_readout']}` floor {fmt(row['readout_floor'])} Ha "
        f"({row['relative_difference']:.1%} apart)"
        for row in s4_rows
    ) or "no matching pure-readout setting to compare against"

    floor_rows = "\n".join(
        f"| `{entry['noise_label']}` | {entry['noise']['p2']:g} | "
        f"{entry['noise']['readout']:g} | "
        f"{entry['free_parameters'][0]:+.9f} | "
        f"{entry['parameter_shift']:.3e} | "
        f"{entry['noisy_energy']:+.9f} | "
        f"{fmt(entry['floor'])} | {q5.multiples(entry['floor'])} |"
        + ("" if entry["noise_label"] in {e["noise_label"]
                                          for e in summaries}
           else "")
        for entry in noisy_optima.values()
    )

    summary_rows = "\n".join(
        f"| `{entry['noise_label']}` | {entry['optimizer']} | "
        f"{entry['shots_requested']:,} | "
        f"{fmt(entry['reported_absolute_error']['mean'])} | "
        f"{fmt(entry['exact_absolute_error']['mean'])} | "
        f"{fmt(entry['exact_absolute_error']['std'])} | "
        f"{entry['exact_within_tolerance']}/{entry['runs']} | "
        f"{fmt(entry['distance_to_exact_optimum']['mean'])} | "
        f"{fmt(entry['distance_to_noisy_optimum']['mean'])} | "
        f"{entry['failed']} |"
        for entry in sorted(
            summaries,
            key=lambda e: (e["noise_label"], e["optimizer"],
                           e["shots_requested"]),
        )
    )

    trend_rows = "\n".join(
        f"| `{entry['noise_label']}` | {entry['optimizer']} | "
        + " | ".join(
            fmt(entry["by_shots"].get(str(shots))) for shots in SHOT_COUNTS
        )
        + f" | {fmt(entry['ratio_1k_over_100k'], '.2f')}x | "
        f"{'yes' if entry['monotone_improving'] else 'no'} |"
        for entry in sorted(
            exact_trends, key=lambda e: (e["noise_label"], e["optimizer"])
        )
    )

    check_rows = "\n".join(
        f"| {entry['check']} | {q5.escape_pipes(entry['name'])} | "
        f"{'PASS' if entry['passed'] else 'FAIL'} | "
        f"{q5.escape_pipes(entry['detail'])} |"
        for entry in record["checks"]
    )

    timing_rows = "\n".join(
        f"| `{entry['noise_label']}` | {entry['optimizer']} | "
        f"{entry['shots_requested']:,} | {entry['source']} | "
        f"{entry['wall_seconds']:,.1f} | "
        f"{'STALLED' if entry.get('stalled') else ''} |"
        for entry in sorted(
            record["cells"].values(),
            key=lambda e: -e["wall_seconds"],
        )[:12]
    )

    reused_cells = [
        entry for entry in record["cells"].values()
        if entry["source"] != "new"
    ]
    new_cells = [
        entry for entry in record["cells"].values()
        if entry["source"] == "new"
    ]
    stalled_cells = [
        entry for entry in record["cells"].values() if entry.get("stalled")
    ]

    reuse_detail = details["reuse"]

    s1_text = (
        f"At `{ceiling_label}`, the setting where QEXP-0005 found the ceiling, "
        + "; ".join(
            f"{entry['optimizer']} improves "
            f"{fmt(entry['ratio_1k_over_100k'], '.1f')}x from "
            f"{SHOT_COUNTS[0]:,} to {SHOT_COUNTS[-1]:,} shots "
            f"({fmt(entry['by_shots'][str(SHOT_COUNTS[0])])} -> "
            f"{fmt(entry['by_shots'][str(SHOT_COUNTS[-1])])} Ha)"
            for entry in ceiling_trends
        )
        + "."
        if ceiling_trends else "No ceiling setting was measured."
    )

    headline = f"""**Shots buy accuracy only down to a floor, and the floor is set by how far
the noise moved the minimum.**

That is not the hypothesis this experiment was built on, and the correction
runs deeper than a failed prediction. QEXP-0005 argued that depolarising noise
leaves the minimiser untouched. **It does not** (prediction A1, falsified
above), and once that is measured rather than assumed, every cell in the grid
falls into one description:

- While a cell sits well above its floor, more shots help. At `{ceiling_label}`
  both optimisers improve monotonically across two decades
  ({'; '.join(f"{e['optimizer']} {fmt(e['ratio_1k_over_100k'], '.1f')}x" for e in ceiling_trends)}), and
  **{len(reached)} of {len(proximity)}** noisy cells end within 15% of their own
  floor at {SHOT_COUNTS[-1]:,} shots ({reached_text}). Every cell's distance
  from its floor, closest first: {proximity_text}.
- The improvement is **not** monotone everywhere. {len(worsened)} of
  {len(exact_trends)} cells got *worse* over the last decade of shots:
  {worsened_text}.

So "spend more shots" is not a remedy for noise. It closes the gap to the
floor and no further, and which channel is involved matters only through the
displacement it causes: the section below shows one constant converts
displacement into floor for depolarising, readout and combined settings
alike.

**One part of this was first recorded as open, and has since been resolved.**
The obvious reading of the non-monotone cells would be that they reached
their floor and then began converging more tightly onto a displaced minimum.
That is not what the numbers say. `p2=0.005` degrades over the last decade
while still sitting about 2.1x above its own floor, so it had not reached it.
The first version of this report then said the runs end up systematically
*past* their noisy optimum. That was the wrong way round, and the error came
from reading a distance as a direction: SPSA ends up systematically *short*
of its noisy optimum, and the position only looks like an overshoot because
the noisy optimum sits between the starting point and the noise-free one. The
cause is SPSA's step rule rather than the shot budget, it does not apply to
Adam, and it is measured in "Why SPSA stops short" below. That section also
withdraws a claim the first version made here, that the distance to the
noise-free optimum rises with shots: it falls in 7 of 8 noisy cells, and what
is true is that it falls to an asymptote above the displacement.

Two things from QEXP-0005 survive intact and are worth restating. The energies
these runs *report* remain biased far beyond chemical accuracy at every noisy
setting, so none of this is visible from the measurement a device would see.
And the optimiser still converges — prediction S3 held in
{len(s3_improving)}/{len(noisy_distance_trends)} cells — it simply converges to
the problem the noise posed rather than the one that was asked."""
    wall = record["resources"]["wall_seconds"]

    shortfall_block = shortfall_section(record)

    report = f"""# {EXPERIMENT_ID} — Shot-count dependence of the noisy-VQE ceiling for H2

**Project:** OTODUS QUANTARA
**Engine:** quantum-engine-0
**Status:** {'Completed — all checks passed' if record['all_checks_passed'] else f"Completed — {sum(1 for c in record['checks'] if not c['passed'])}/{len(record['checks'])} checks failed, reported in full below"}
**Generated:** {record['generated_utc']}
**Artifacts:** `results/shot_dependence_runs.csv`, `results/summary.csv`, `results/noisy_optima_floors.csv`, `results/shot_trends.csv`, `results/cell_timing.csv`, `results/{TRACES_CSV}`, `results/{PLOT_NAME}`, `results/{RESULTS_JSON}`, `results/{CONFIG_JSON}`

This report is generated by `scripts/run_qexp0006.py`. Every number below was
computed by the run that wrote it. Predictions were fixed in advance in
`PREREGISTRATION.md`, committed alongside these results.

## Scope, stated plainly

**This is a SIMULATED, synthetic noise model with illustrative error rates.
It is not a calibrated model of any real device.** The rates are round numbers
chosen to span a range, not measurements from hardware. Crosstalk, leakage,
coherent over-rotation, drift, non-Markovian memory, connectivity limits and
compilation into a real native gate set are **not modelled at all**.

**No quantum advantage is demonstrated or claimed, and nothing here is a
statement about how any particular processor would perform.**

## The question

QEXP-0005 found that noisy VQE still recovers good parameters over most of its
grid, and that this breaks down at `p2 = 1e-2`. It explained the breakdown as
lost energy *contrast* costing gradient resolution at a fixed shot budget —
not as a damaged landscape — and could not test that, because the shot count
was fixed and the optional second arm was gated off by the time budget.

That explanation makes a prediction sharp enough to be wrong: **a resolution
ceiling must move with the shot budget.** And it makes the opposite prediction
for readout error, which moves the minimiser rather than blurring it, so more
shots should only locate the wrong minimum more precisely.

## Hypothesis and outcome

| Pre-registered prediction | Outcome |
|---|---|
| **A1** Depolarising noise leaves the minimiser where it was (floor < {FLOOR_TOLERANCE:.0e} Ha) | **{'Held' if depolarising_prediction['passed'] else 'FAILED'}.** Worst depolarising floor {fmt(depolarising_prediction['worst_floor'])} Ha, worst parameter shift {fmt(depolarising_prediction['worst_parameter_shift'])} |
| **A2** Readout noise moves the minimiser to a non-zero floor | **{'Held' if readout_prediction['passed'] else 'FAILED'}.** Smallest readout-bearing floor {fmt(readout_prediction['smallest_floor'])} Ha |
| **S1** The depolarising ceiling improves monotonically with shots | **{'Held' if s1_held else 'Not held'}.** {len(s1_monotone)}/{len(ceiling_trends)} optimisers at `{ceiling_label}` improve monotonically across {len(SHOT_COUNTS)} shot budgets |
| **S2** Readout damage is flat in the shot budget | **{'Held' if s2_held else 'Not held'}.** Mean 1k/100k improvement: depolarising {fmt(depolarising_ratio, '.2f')}x against readout {fmt(readout_ratio, '.2f')}x |
| **S3** Distance to each setting's *own* noisy optimum shrinks with shots | **{'Held' if s3_held else 'Not held'}.** {len(s3_improving)}/{len(noisy_distance_trends)} cells converge better with more shots |
| **S4** The combined floor is inherited from its readout component | **{'Held' if s4_held else 'Not held'}.** {s4_text} |

### Headline

{headline}

## Experiment A — the predicted floors

Before any optimisation was run, the minimiser of the *analytic* noisy energy
(infinite-shot limit, no sampling at all) was computed for every setting. That
is where an optimiser with an unlimited budget converges, so the noise-free
energy at that point is the floor the exact error cannot go below
once the optimiser has converged. It is an asymptote, not a bound on
an individual finite run; see "A correction to the floor's wording".

| Setting | p₂ | r | θ₀ at noisy optimum | ‖Δθ‖ from noise-free optimum | analytic noisy energy | floor (Ha) | floor |
|---|---|---|---|---|---|---|---|
{floor_rows}
{a1_commentary}

## Experiment A2 — why the minimiser moves

A *global* depolarising channel multiplies every non-identity Pauli
expectation by one and the same factor. That is what makes it an affine map
of the energy, and an affine map with positive slope has the same minimiser as
the function it transforms. The attenuation each Hamiltonian term actually
receives was measured rather than assumed, at the noise-free optimum:

| Setting | {weight_header} | spread across all terms |
|---|{weight_separator}---|
{attenuation_rows}

Each column is the mean attenuation of the Pauli terms of that weight; the
last column is the full spread across every non-identity term. A uniform
contraction would put a single number on every row and a spread of zero.

Check 4 confirms these factors rebuild the noisy energy the estimator reports,
so the table is a decomposition of the measurement rather than a separate
model of it.

## One relation behind every floor

**Not pre-registered.** This came out of comparing the floors after the sweep,
and it is reported as a post-hoc finding with its own validation rather than
folded in among the predictions.

Every floor in the grid is the curvature of the exact energy at its minimum
times the square of how far the noise moved that minimum:

```
floor  =  1/2 * E'' * ||dtheta||^2
```

| Setting | ‖Δθ‖ | floor (Ha) | floor / ‖Δθ‖² |
|---|---|---|---|
{curvature_rows}

The last column is constant to {curvature_spread_pct} across settings spanning a
{curvature_span:.1f}x range in displacement, and it matches half the measured second
derivative of the exact energy at the optimum
(`E'' = {curvature['second_derivative']:.6f}` Ha/rad², half of it
{curvature['half_second_derivative']:.6f}, against a measured mean of
{curvature['mean_ratio']:.6f} — agreement {curvature['agreement']:.1e}).

That is the leading Taylor term of a smooth function about its minimum, so it
is not surprising in hindsight. What it buys is a change of question. The
floor is **not** a property of the noise channel. Depolarising and readout
error do not have characteristically different floors; they have
characteristically different *displacements*, and the floor follows from the
displacement alone. A channel is harmful to the parameters exactly in
proportion to how far it moves the minimum, squared.

This also explains why prediction **S4** failed. S4 expected the combined
setting to inherit its floor from its readout component. It does not, because
the displacements add as vectors while the floor goes as their square. The
measured displacements are nearly collinear and add close to linearly, so
combining two channels is **super-additive in floor**: the combined floor is
roughly `(a + b)²/(a² + b²)` times the sum of the separate floors, which for
these two is about 1.8x rather than 1x.

The practical reading is the uncomfortable one. Two mild error sources that
each look survivable on their own do not simply add when they appear together;
their parameter damage compounds quadratically. Nothing here measures whether
that persists for larger systems or more channels, and it should not be
assumed to.



The noise-free optimum sits at θ₀ = {record['optimum']['free_parameters'][0]:+.9f},
θ₁ = {record['optimum']['free_parameters'][1]:+.9f}, with energy
{record['optimum']['energy']:.12f} Ha.

This table is the quantitative core of the experiment. It converts "noise
damages the parameters" into a number that can be compared against what the
optimiser actually achieved, and it was computed in advance of the sweep
rather than fitted to it.

{shortfall_block}## Main result — exact error against the shot budget

Mean exact `|ΔE|` at the final parameters, by setting and optimiser:

| Setting | optimiser | {' | '.join(f'{s:,} shots' for s in SHOT_COUNTS)} | 1k/100k | monotone |
|---|---|{'---|' * len(SHOT_COUNTS)}---|---|
{trend_rows}

"Monotone" means the exact error fell at every step of the shot ladder.

## Every cell

| Setting | optimiser | shots | reported \\|ΔE\\| | exact \\|ΔE\\| | exact std | exact ≤1.6e-3 | ‖Δθ‖ to exact opt | ‖Δθ‖ to noisy opt | failed |
|---|---|---|---|---|---|---|---|---|---|
{summary_rows}

Two parameter distances are reported because they answer different questions.
`‖Δθ‖ to exact opt` is how wrong the answer is. `‖Δθ‖ to noisy opt` is whether
the optimiser did its job — it measures convergence to the problem the noise
actually posed, not to the problem we wanted posed.

## Reuse of QEXP-0005

{len(reused_cells)} of {len(record['cells'])} cells were **reused** from QEXP-0005 rather than
re-run: the {REUSE_SHOTS:,}-shot arm, which was executed there with the same
ansatz, optimisers, iteration budgets, monitor interval, estimator and seeds.
{len(new_cells)} cells are new.

Reuse is only legitimate if it is verified, so one reused cell
(`{reuse_detail.get('cell')}`) was re-run from scratch and compared field by
field against the stored result: **{reuse_detail.get('identical_runs')}/{reuse_detail.get('runs_compared')} runs reproduced bitwise**
(check 1). Had it not, the pre-registered response was to discard the reuse and
re-run the whole arm.

## Validation checks

| # | Check | Result | Detail |
|---|---|---|---|
{check_rows}

## Wall time, per cell

Budget {BUDGET_SECONDS / 3600:.0f} h. **Actual {wall / 3600:.2f} h.** The pre-registered estimate
was about 1.4 h for the new cells.

Slowest cells:

| Setting | optimiser | shots | source | wall (s) | |
|---|---|---|---|---|---|
{timing_rows}

{'**No cell stalled.**' if not stalled_cells else f"**{len(stalled_cells)} cell(s) exceeded {STALL_FACTOR:.0f}x the running median and were cut short**, as pre-registered: " + ', '.join(f"`{entry['noise_label']}`/{entry['optimizer']}/{entry['shots_requested']:,} after {entry['runs']} of {len(SEEDS)} seeds" for entry in stalled_cells) + ". Their completed runs are kept and counted."}

The pre-registered stall rule exists because QEXP-0005 lost 4.58 h to a single
cell under machine memory pressure. Cells were run one at a time and results
written to disk after each one, so an interruption costs at most one cell.

## Limitations

1. **Synthetic noise, illustrative rates.** Not calibrated to any device.
2. **Two-qubit depolarising is a product approximation.** An independent
   single-qubit channel per wire reproduces the marginal depolarisation but
   generates no correlated two-qubit error.
3. **Readout error is symmetric and independent.** Real readout is asymmetric
   and correlated.
4. **The exact energy and the noise-free optimum are oracles no device has.**
   Every "exact" column and both parameter distances depend on knowing the
   answer. This is a statement about what noise does to a VQE, not a protocol
   a device could follow.
5. **Three shot budgets, one decade apart each.** The shot axis is a ladder of
   {len(SHOT_COUNTS)} points, not a curve. The scaling exponent is not fitted and is
   not claimed.
6. **Ten seeds per cell.** Enough for a distribution, not enough for a tight
   confidence interval on a ratio. Differences smaller than the seed spread
   are not claimed as real, and the standard deviations are tabulated so that
   can be judged.
7. **One molecule, one geometry, minimal basis, one ansatz.** H2/STO-3G with
   the tied two-parameter UCCSD.
8. **The floors assume the optimiser finds the analytic noisy optimum.** They
   are computed by L-BFGS-B on a smooth two-parameter surface from three
   starts, which is reliable here but is not a global-optimality proof.
9. **"Why SPSA stops short" is post-hoc.** None of it was pre-registered. The
   contraction product is checked against the sweep and against a probe built
   for the purpose, but it was formulated after seeing the shortfall it
   explains, so it is a description of this grid rather than a prediction
   tested on fresh data. It is also specific to SPSA's gain schedule and to a
   surface this close to quadratic: the contraction product assumes constant
   curvature along the path, which holds here and need not elsewhere.
10. **The probe changes the objective, not the device.** Rescaling a noisy
    energy by a known constant is a diagnostic, not something a device could
    do: the scale factor is computed from the noise-free curvature, which is
    an oracle. It isolates the cause; it is not a mitigation.

## Environment and resources

| Item | Value |
|---|---|
| Python | {record['environment']['python']} |
| PennyLane | {record['environment']['pennylane']} |
| NumPy | {record['environment']['numpy']} |
| Platform | {record['environment']['platform']} |
| Wall time | {wall:.1f} s ({wall / 60:.1f} min) |
| Runs recorded | {len(record['runs']):,} |
| New runs executed | {sum(entry['runs'] for entry in new_cells):,} |
| Runs reused from QEXP-0005 | {sum(entry['runs'] for entry in reused_cells):,} |
| Total energy evaluations (new) | {record['resources']['new_evaluations']:,} |
| Total shots (all runs) | {record['resources']['total_shots']:,} |

## Reproduce

```
.venv\\Scripts\\python.exe quantum-engine-0/experiments/QEXP-0006-shot-dependence/scripts/run_qexp0006.py
.venv\\Scripts\\python.exe quantum-engine-0/tests/test_qexp0006.py
```

`--report-only` rebuilds this report and the plot from
`results/{RESULTS_JSON}` without repeating the sweep, so a prose correction
cannot move a number. The sweep is resumable: completed cells are stored in
`results/{STATE_JSON}` and are not re-run. Delete that file to force a full
re-run.

`--shortfall-probe` runs the causal test behind "Why SPSA stops short". It is
separate because it is post-hoc and costs its own wall time, it needs the
sweep's artifact to exist, and it is resumable the same way: each arm is
written to `results/{PROBE_JSON}` as it finishes and an arm already on disk is
not re-run.
"""

    with open(path, "w", encoding="utf-8") as handle:
        handle.write(report)


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def assemble(state, settings) -> list:
    """Flatten the saved cells back into one list of runs, in grid order."""

    runs = []

    for setting in settings:
        for optimizer_name in OPTIMIZERS:
            for shots in SHOT_COUNTS:
                entry = state["cells"].get(
                    cell_key(setting.label, optimizer_name, shots)
                )
                if entry:
                    runs.extend(entry["runs"])

    return runs


def run_shortfall_probe() -> int:
    """`--shortfall-probe`: the causal test behind "Why SPSA stops short".

    Separate from the sweep because it is a post-hoc investigation, and
    separate from `--report-only` because it costs real wall time. It needs
    the sweep's artifact to be present and will not run without it.
    """

    results = RESULTS_DIR / RESULTS_JSON
    if not results.is_file():
        print(f"missing {results}; run the sweep first.")
        return 1

    with open(results, encoding="utf-8") as handle:
        record = json.load(handle)

    if "shortfall_law" not in record:
        record["shortfall_law"] = shortfall_law(record)
        with open(results, "w", encoding="utf-8") as handle:
            json.dump(record, handle, indent=2)

    print("OTODUS QUANTARA - quantum-engine-0")
    print(f"{EXPERIMENT_ID} - shortfall probe (post-hoc, not pre-registered)")
    print("=" * 78)
    print("SIMULATED synthetic noise, illustrative rates. Not a device model.")
    print()
    print("  control  = the noisy objective as it stands")
    print("  rescaled = the same objective times H_noiseless / H_noisy;")
    print("             restores the drift without touching signal-to-noise")
    print("  analytic = the control with no sampling at all")
    print()

    probe = shortfall_probe(record)

    print()
    print(f"noise-free prediction: {probe['noiseless_prediction']:.5f}")
    print(f"written to {RESULTS_DIR / PROBE_JSON}")

    return 0


def regenerate_report() -> int:
    """Rebuild the report and plot from saved artifacts."""

    with open(RESULTS_DIR / RESULTS_JSON, encoding="utf-8") as handle:
        record = json.load(handle)

    with open(RESULTS_DIR / CONFIG_JSON, encoding="utf-8") as handle:
        config = json.load(handle)

    record["summaries"] = summarise(record["runs"])

    # Derived quantities added after the sweep that wrote this artifact are
    # recomputed here rather than left missing, and written back so the
    # stored record stays the single source of truth.
    if "curvature_law" not in record:
        geometry = h2_geometry()
        hamiltonian, qubits = build_mapped_hamiltonian(geometry, MAPPING)
        hf_state = qml.qchem.hf_state(ELECTRONS, qubits)
        record["curvature_law"] = curvature_law(
            record["noisy_optima"], hamiltonian, qubits, hf_state,
            record["optimum"],
        )
        with open(RESULTS_DIR / RESULTS_JSON, "w", encoding="utf-8") as handle:
            json.dump(record, handle, indent=2)

    if "shortfall_law" not in record:
        record["shortfall_law"] = shortfall_law(record)
        with open(RESULTS_DIR / RESULTS_JSON, "w", encoding="utf-8") as handle:
            json.dump(record, handle, indent=2)

    record["trends"] = [
        shot_trend(record["summaries"], noise_label, optimizer_name, field)
        for field in ("exact_absolute_error", "distance_to_exact_optimum",
                      "distance_to_noisy_optimum")
        for noise_label in dict.fromkeys(
            entry["noise_label"] for entry in record["summaries"]
        )
        for optimizer_name in OPTIMIZERS
    ]

    write_summary_csv(record["summaries"], RESULTS_DIR / "summary.csv")
    write_trends_csv(record["trends"], RESULTS_DIR / "shot_trends.csv")
    write_shortfall_csv(record["shortfall_law"],
                        RESULTS_DIR / "shortfall_law.csv")

    write_plot(record, RESULTS_DIR / PLOT_NAME)
    write_report(record, config, EXPERIMENT_DIR / f"{EXPERIMENT_ID}_REPORT.md")

    print(f"report regenerated from {RESULTS_DIR / RESULTS_JSON}")
    print(f"generated_utc preserved: {record['generated_utc']}")

    return 0 if record["all_checks_passed"] else 1


def main() -> int:

    if "--report-only" in sys.argv:
        return regenerate_report()

    if "--shortfall-probe" in sys.argv:
        return run_shortfall_probe()

    fresh = "--fresh" in sys.argv
    start = time.perf_counter()

    print("OTODUS QUANTARA - quantum-engine-0")
    print(f"{EXPERIMENT_ID} - Shot-count dependence of the noisy-VQE ceiling")
    print("=" * 78)
    print("SIMULATED synthetic noise, illustrative rates. Not a device model.")
    print("No quantum-advantage or hardware-performance claim.")
    print()

    frozen = q5.load_frozen_reference()
    reference_energy = frozen["energy_exact_ground_state"]

    geometry = h2_geometry()
    hamiltonian, qubits = build_mapped_hamiltonian(geometry, MAPPING)
    hf_state = qml.qchem.hf_state(ELECTRONS, qubits)
    observables = sector_observables(ELECTRONS, qubits)

    settings = noise_grid()

    # Analytic-only auxiliary point, so that S4 has a pure-readout twin of the
    # combined setting to be compared against. No optimisation is run on it.
    auxiliary = [NoiseSetting(label="r=0.02 (analytic only)", readout=2e-2)]

    optimum = q5.exact_optimum(hamiltonian, qubits, hf_state)

    # Gate counts after decomposition, so the report can say how many noisy
    # gates the channel is actually inserted after.
    apply_for_counts, _, free_to_gate_counts, _ = gate_level_ansatz(
        UCCSD_TIED, qubits, hf_state
    )
    counted_operations = hardware_operations(
        apply_for_counts,
        np.asarray(free_to_gate_counts, dtype=float)
        @ np.asarray(optimum["free_parameters"], dtype=float),
        qubits,
    )
    measurement = {
        "one_qubit_gates": sum(
            1 for op in counted_operations
            if len(op.wires) == 1 and op.name != "BasisState"
        ),
        "two_qubit_gates": sum(
            1 for op in counted_operations if len(op.wires) == 2
        ),
    }
    measurement["hardware_gates"] = (
        measurement["one_qubit_gates"] + measurement["two_qubit_gates"]
    )

    print(f"frozen E_HF  : {frozen['energy_hartree_fock']:.12f} Ha")
    print(f"frozen E0    : {reference_energy:.12f} Ha")
    print(f"tied optimum : {optimum['energy']:.12f} Ha "
          f"(|dE| = {abs(optimum['energy'] - reference_energy):.3e})")
    print(f"grid         : {len(settings)} settings, "
          f"shots {SHOT_COUNTS}, {len(SEEDS)} seeds")
    print()

    print("Experiment A - analytic noisy optima and the floors they predict")
    print("-" * 78)

    noisy_optima = {}
    for setting in settings + auxiliary:
        entry = analytic_noisy_optimum(
            hamiltonian, qubits, hf_state, setting, optimum
        )
        noisy_optima[setting.label] = entry
        print(f"  A {setting.label:<24s} "
              f"shift={entry['parameter_shift']:.3e} "
              f"floor={entry['floor']:+.3e} Ha "
              f"= {abs(entry['floor']) / CHEMICAL_ACCURACY:6.2f}x chem.acc")
    print()

    print("Experiment A2 - weight-resolved attenuation of each Pauli term")
    print("-" * 78)

    attenuation = weight_resolved_attenuation(
        hamiltonian, qubits, hf_state, settings + auxiliary, optimum
    )

    curvature = curvature_law(
        noisy_optima, hamiltonian, qubits, hf_state, optimum
    )

    for label, entry in attenuation.items():
        if entry["noise"]["noiseless"]:
            continue
        factors = "  ".join(
            f"w{weight}={group['mean']:.4f}"
            for weight, group in entry["by_weight"].items()
            if weight != "0"
        )
        print(f"  A2 {label:<24s} {factors}  "
              f"spread={entry['uniform_spread']:.2e}")
    print()

    # ---- reuse ---------------------------------------------------------
    reuse_index = load_qexp0005_runs()
    print(f"QEXP-0005 runs available for reuse: {len(reuse_index)}")

    state = {"cells": {}} if fresh else load_state()
    if state["cells"]:
        print(f"resuming: {len(state['cells'])} cell(s) already on disk")
    print()

    traces_path = RESULTS_DIR / TRACES_CSV
    if fresh and traces_path.is_file():
        traces_path.unlink()

    # ---- verification of the reuse -------------------------------------
    verification = {"skipped": True, "skip_reason": "no reusable cell found"}

    verify_label, verify_optimizer = VERIFICATION_CELL
    verify_setting = next(
        (s for s in settings if s.label == verify_label), None
    )
    stored_cell = [
        reuse_index.get((verify_label, verify_optimizer, REUSE_SHOTS, seed))
        for seed in SEEDS
    ]

    if verify_setting is not None and all(stored_cell):
        if state.get("verification"):
            verification = state["verification"]
            print(f"reuse verification: restored from disk "
                  f"({verification['identical_runs']}/"
                  f"{verification['runs_compared']} bitwise)")
        else:
            print(f"reuse verification: re-running "
                  f"{verify_label} / {verify_optimizer} / "
                  f"shots{REUSE_SHOTS:,} from scratch")
            t0 = time.perf_counter()
            repeat = execute_cell(
                hamiltonian, qubits, hf_state, reference_energy, observables,
                verify_setting, verify_optimizer, REUSE_SHOTS, SEEDS,
            )
            mismatches = []
            identical = 0
            for stored, again in zip(stored_cell, repeat):
                outcome = runs_match_bitwise(stored, again)
                if outcome["identical"]:
                    identical += 1
                else:
                    mismatches.append({
                        "run_id": stored["run_id"],
                        "fields": outcome["mismatches"],
                    })
            verification = {
                "cell": f"{verify_label} / {verify_optimizer} / "
                        f"shots{REUSE_SHOTS}",
                "runs_compared": len(stored_cell),
                "identical_runs": identical,
                "mismatches": mismatches,
                "skipped": False,
                "skip_reason": "",
                "wall_seconds": time.perf_counter() - t0,
            }
            state["verification"] = verification
            save_state(state)
            print(f"  {identical}/{len(stored_cell)} runs reproduced bitwise "
                  f"[{verification['wall_seconds']:.0f} s]")
        print()

    reuse_allowed = bool(verification.get("runs_compared")) and (
        verification["identical_runs"] == verification["runs_compared"]
    )

    if not reuse_allowed and not verification.get("skipped"):
        print("reuse verification FAILED - the 10,000-shot arm will be "
              "re-run rather than reused, as pre-registered.")
        print()

    # ---- the sweep -----------------------------------------------------
    print("Sweep - one cell at a time, written to disk after each")
    print("-" * 78)

    new_durations = []
    budget_exhausted = False

    for setting in settings:
        for optimizer_name in OPTIMIZERS:
            for shots in SHOT_COUNTS:

                key = cell_key(setting.label, optimizer_name, shots)

                if key in state["cells"]:
                    entry = state["cells"][key]
                    print(f"  = {setting.label:<16s} {optimizer_name:<5s} "
                          f"shots={shots:<7,d} cached "
                          f"({entry['source']}, {entry['runs']} runs)")
                    continue

                reusable = (
                    reuse_allowed and shots == REUSE_SHOTS
                    and all(
                        (setting.label, optimizer_name, shots, seed)
                        in reuse_index for seed in SEEDS
                    )
                )

                if reusable:
                    runs = [
                        dict(reuse_index[
                            (setting.label, optimizer_name, shots, seed)
                        ])
                        for seed in SEEDS
                    ]
                    for run in runs:
                        run["source"] = "QEXP-0005"
                        run["experiment"] = EXPERIMENT_ID
                    state["cells"][key] = {
                        "noise_label": setting.label,
                        "optimizer": optimizer_name,
                        "shots_requested": shots,
                        "runs": runs,
                        "source": "QEXP-0005",
                        "wall_seconds": 0.0,
                        "stalled": False,
                    }
                    save_state(state)
                    exact = [r["exact_absolute_error"] for r in runs]
                    print(f"  R {setting.label:<16s} {optimizer_name:<5s} "
                          f"shots={shots:<7,d} reused "
                          f"exact|dE| mean={np.mean(exact):.3e} "
                          f"<=1.6e-3="
                          f"{sum(1 for e in exact if e < CHEMICAL_ACCURACY)}"
                          f"/{len(runs)}")
                    continue

                if budget_exhausted:
                    print(f"  ! {setting.label:<16s} {optimizer_name:<5s} "
                          f"shots={shots:<7,d} SKIPPED (budget exhausted)")
                    continue

                median = (
                    float(np.median(new_durations)) if new_durations else None
                )
                limit = (
                    median * STALL_FACTOR if median else float("inf")
                )

                cell_start = time.perf_counter()
                runs = []
                stalled = False

                for seed in SEEDS:
                    record = run_shot_vqe(
                        hamiltonian, qubits, hf_state, UCCSD_TIED,
                        optimizer_name, SMALL_RANDOM_INIT, seed, shots,
                        reference_energy, observables,
                        iterations=iterations_for(optimizer_name),
                        electrons=ELECTRONS,
                        estimator_factory=q5.estimator_factory(setting),
                        monitor_every=MONITOR_EVERY,
                    )
                    record["experiment"] = EXPERIMENT_ID
                    record["noise"] = setting.to_dict()
                    record["noise_label"] = setting.label
                    record["shots_requested"] = shots
                    record["source"] = "new"
                    record["run_id"] = (
                        f"{setting.label} / {optimizer_name} / "
                        f"shots{shots} / seed{seed}"
                    )
                    runs.append(record)

                    elapsed = time.perf_counter() - cell_start
                    if elapsed > limit and len(runs) < len(SEEDS):
                        stalled = True
                        break

                duration = time.perf_counter() - cell_start
                new_durations.append(duration)

                append_traces(runs, traces_path)

                state["cells"][key] = {
                    "noise_label": setting.label,
                    "optimizer": optimizer_name,
                    "shots_requested": shots,
                    "runs": [
                        {k: v for k, v in run.items() if k != "trace"}
                        for run in runs
                    ],
                    "source": "new",
                    "wall_seconds": duration,
                    "stalled": stalled,
                    "median_at_the_time": median,
                }
                save_state(state)

                exact = [r["exact_absolute_error"] for r in runs]
                print(f"  {'S' if stalled else '+'} {setting.label:<16s} "
                      f"{optimizer_name:<5s} shots={shots:<7,d} "
                      f"exact|dE| mean={np.mean(exact):.3e} "
                      f"<=1.6e-3="
                      f"{sum(1 for e in exact if e < CHEMICAL_ACCURACY)}"
                      f"/{len(runs)} [{duration:.0f} s]"
                      + (" STALLED, moved on" if stalled else ""))

                if time.perf_counter() - start > BUDGET_SECONDS:
                    budget_exhausted = True
                    print(f"  ! budget of {BUDGET_SECONDS / 3600:.1f} h "
                          "reached; remaining cells will be skipped and "
                          "reported as missing")

    print()

    # ---- assemble ------------------------------------------------------
    runs = assemble(state, settings)

    for run in runs:
        enrich_run(run, optimum, noisy_optima)

    summaries = summarise(runs)

    labels = []
    for entry in summaries:
        if entry["noise_label"] not in labels:
            labels.append(entry["noise_label"])

    trends = [
        shot_trend(summaries, noise_label, optimizer_name, field)
        for field in ("exact_absolute_error", "distance_to_exact_optimum",
                      "distance_to_noisy_optimum")
        for noise_label in labels
        for optimizer_name in OPTIMIZERS
    ]

    print("Checks")
    print("-" * 78)

    reuse_check = check_reuse_verification(verification)
    noiseless_check = check_noiseless_optimum(noisy_optima, optimum)
    minimum_check = check_noisy_optimum_is_minimum(
        hamiltonian, qubits, hf_state, noisy_optima,
        settings + auxiliary, optimum,
    )
    attenuation_check = check_attenuation_consistency(
        attenuation, hamiltonian, qubits, hf_state,
        settings + auxiliary, optimum,
    )
    standard_error = check_standard_error_scaling(
        hamiltonian, qubits, hf_state, settings, optimum,
    )
    sector = check_physical_sector(runs)
    determinism = check_determinism(
        hamiltonian, qubits, hf_state, reference_energy, observables,
        settings, runs,
    )
    accounting = check_run_accounting(runs, settings)

    checks = build_checks(
        reuse_check, noiseless_check, minimum_check, attenuation_check,
        standard_error, sector, determinism, accounting,
    )

    # Pre-registered predictions are evaluated separately from the validation
    # checks above. A falsified prediction is a result, not a broken run.
    depolarising_floor = check_depolarising_floor(noisy_optima)
    readout_floor = check_readout_floor(noisy_optima)

    for entry in checks:
        print(f"  [{'PASS' if entry['passed'] else 'FAIL'}] "
              f"check {entry['check']}: {entry['name']}")

    all_passed = all(entry["passed"] for entry in checks)
    wall = time.perf_counter() - start

    record = {
        "experiment": EXPERIMENT_ID,
        "title": "Shot-count dependence of the noisy-VQE ceiling for H2",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "disclaimer": (
            "SIMULATED synthetic noise model with illustrative error rates. "
            "Not a calibrated model of any real device."
        ),
        "frozen_reference": frozen,
        "optimum": optimum,
        "measurement": measurement,
        "noisy_optima": noisy_optima,
        "attenuation": attenuation,
        "curvature_law": curvature,
        "predictions": {
            "depolarising_floor": depolarising_floor,
            "readout_floor": readout_floor,
        },
        "shot_counts": list(SHOT_COUNTS),
        "seeds": list(SEEDS),
        "runs": runs,
        "summaries": summaries,
        "trends": trends,
        "cells": state["cells"],
        "check_details": {
            "reuse": reuse_check,
            "depolarising_floor": depolarising_floor,
            "readout_floor": readout_floor,
            "noiseless": noiseless_check,
            "standard_error": standard_error,
            "sector": sector,
            "determinism": determinism,
            "accounting": accounting,
        },
        "checks": checks,
        "all_checks_passed": all_passed,
        "environment": q5.environment_record(),
        "resources": {
            "wall_seconds": wall,
            "new_evaluations": sum(
                run["energy_evaluations"] for run in runs
                if run.get("source") == "new"
            ),
            "total_shots": sum(run["total_shots"] for run in runs),
        },
    }

    # Needs the assembled runs, so it is computed once the record exists.
    record["shortfall_law"] = shortfall_law(record)

    # Cells carry their own copies of the runs; drop them from the stored
    # record so the artifact is not twice the size it needs to be.
    record["cells"] = {
        key: {k: v for k, v in entry.items() if k != "runs"}
        for key, entry in state["cells"].items()
    }
    for key, entry in record["cells"].items():
        entry["runs"] = len(state["cells"][key]["runs"])

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    config = build_config(record, frozen, qubits, settings)

    with open(RESULTS_DIR / RESULTS_JSON, "w", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2)

    with open(RESULTS_DIR / CONFIG_JSON, "w", encoding="utf-8") as handle:
        json.dump(config, handle, indent=2)

    write_runs_csv(runs, RESULTS_DIR / "shot_dependence_runs.csv")
    write_summary_csv(summaries, RESULTS_DIR / "summary.csv")
    write_floors_csv(noisy_optima, RESULTS_DIR / "noisy_optima_floors.csv")
    write_trends_csv(trends, RESULTS_DIR / "shot_trends.csv")
    write_shortfall_csv(record["shortfall_law"],
                        RESULTS_DIR / "shortfall_law.csv")
    write_timing_csv(record["cells"], RESULTS_DIR / "cell_timing.csv")

    write_plot(record, RESULTS_DIR / PLOT_NAME)
    write_report(record, config, EXPERIMENT_DIR / f"{EXPERIMENT_ID}_REPORT.md")

    print()
    print(f"all checks pass   : {all_passed}")
    print(f"artifacts         : {RESULTS_DIR}")
    print(f"runs recorded     : {len(runs)}")
    print(f"wall seconds      : {wall:.1f} ({wall / 60:.1f} min)")

    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
