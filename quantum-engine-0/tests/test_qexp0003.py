"""Tests for QEXP-0003 - statevector VQE for H2.

OTODUS QUANTARA - quantum-engine-0

pytest is not installed in this environment, so these are plain `test_*`
functions with bare asserts plus a `__main__` runner. They remain valid pytest
tests if pytest is installed later.

These tests exercise the VQE modules directly and then verify the committed
artifact. They are deliberately cheap: the expensive 80-run sweep lives in the
experiment script, not here.

Run directly:

    .venv\\Scripts\\python.exe quantum-engine-0/tests/test_qexp0003.py
"""

from pathlib import Path
import json
import sys

import numpy as np
import pennylane as qml

from pennylane import numpy as pnp


ENGINE_ROOT = Path(__file__).resolve().parents[1]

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
    hardware_efficient_parameter_count,
    initial_parameters,
    make_ansatz,
    uccsd_style_parameter_count,
)

from circuit_builder import (  # noqa: E402
    build_counting_energy_node,
    build_energy_node,
    build_state_node,
)

from circuit_metrics import circuit_metrics  # noqa: E402

from statevector_simulator import (  # noqa: E402
    device_description,
    statevector_device,
)

from energy_estimation import (  # noqa: E402
    analyse_state,
    check_variational_bound,
    sector_observables,
)

from convergence import ConvergenceTracker, classify_run  # noqa: E402

from optimizer import OPTIMIZER_NAMES, run_optimizer  # noqa: E402

from vqe_solver import run_vqe  # noqa: E402


RESULTS_DIR = (
    ENGINE_ROOT / "experiments" / "QEXP-0003-statevector-vqe" / "results"
)

FROZEN_REFERENCE_PATH = (
    ENGINE_ROOT / "experiments" / "QEXP-0001-h2-reference"
    / "results" / "reference_energies.json"
)

ELECTRONS = 2


# ---------------------------------------------------------------------------
# Shared fixtures, built once
# ---------------------------------------------------------------------------


def frozen_reference() -> dict:
    with open(FROZEN_REFERENCE_PATH, encoding="utf-8") as handle:
        return json.load(handle)["reference"]


REFERENCE = frozen_reference()

E_EXACT = REFERENCE["energy_exact_dense_numpy"]
E_HF = REFERENCE["energy_hartree_fock"]

HAMILTONIAN, QUBITS = build_mapped_hamiltonian(h2_geometry(), "jordan_wigner")

HF_STATE = qml.qchem.hf_state(ELECTRONS, QUBITS)

OBSERVABLES = sector_observables(ELECTRONS, QUBITS)


# ---------------------------------------------------------------------------
# Simulator
# ---------------------------------------------------------------------------


def test_device_is_exact():
    device = statevector_device(QUBITS)
    description = device_description(device)

    assert description["shots"] is None, "simulator must be shot-free"
    assert description["exact"] is True
    assert description["wires"] == QUBITS


def test_device_name_is_a_statevector_simulator():
    description = device_description(statevector_device(QUBITS))

    assert description["name"] in (
        "lightning.qubit", "default.qubit",
    ), description["name"]


# ---------------------------------------------------------------------------
# Ansatz construction
# ---------------------------------------------------------------------------


def test_uccsd_parameter_count_is_three():
    assert uccsd_style_parameter_count() == 3


def test_hardware_efficient_parameter_count_scales_with_depth():
    for depth in (1, 2, 3):
        assert hardware_efficient_parameter_count(QUBITS, depth) == (
            QUBITS * depth
        )


def test_zero_parameters_reproduce_the_hartree_fock_energy():
    """A UCCSD-style circuit at theta = 0 is the HF state, by construction."""

    apply_ansatz, count, _ = make_ansatz(UCCSD_STYLE, QUBITS, HF_STATE)

    energy = build_energy_node(
        HAMILTONIAN, apply_ansatz, statevector_device(QUBITS)
    )

    value = float(energy(pnp.array(np.zeros(count), requires_grad=False)))

    assert abs(value - E_HF) < 1e-10, (value, E_HF)


def test_initial_parameters_are_deterministic_and_bounded():
    zero = initial_parameters(ZERO_INIT, 3, 0)
    assert np.allclose(np.array(zero, dtype=float), 0.0)

    first = np.array(initial_parameters(SMALL_RANDOM_INIT, 3, 42), dtype=float)
    second = np.array(
        initial_parameters(SMALL_RANDOM_INIT, 3, 42), dtype=float
    )

    assert np.array_equal(first, second), "same seed must give same start"

    other = np.array(initial_parameters(SMALL_RANDOM_INIT, 3, 7), dtype=float)
    assert not np.array_equal(first, other), "different seeds must differ"

    uniform = np.array(
        initial_parameters(UNIFORM_RANDOM_INIT, 8, 42), dtype=float
    )
    assert np.all(np.abs(uniform) <= np.pi + 1e-12)


def test_state_norm_is_one():
    apply_ansatz, count, _ = make_ansatz(
        HARDWARE_EFFICIENT, QUBITS, HF_STATE, depth=2
    )

    state_node = build_state_node(apply_ansatz, statevector_device(QUBITS))

    state = np.asarray(
        state_node(initial_parameters(UNIFORM_RANDOM_INIT, count, 42))
    ).reshape(-1)

    assert abs(np.linalg.norm(state) - 1.0) < 1e-12


# ---------------------------------------------------------------------------
# Circuit accounting
# ---------------------------------------------------------------------------


def test_evaluation_counter_counts_every_call():
    apply_ansatz, count, _ = make_ansatz(UCCSD_STYLE, QUBITS, HF_STATE)

    energy, counter = build_counting_energy_node(
        HAMILTONIAN, apply_ansatz, statevector_device(QUBITS)
    )

    assert counter[0] == 0

    for _ in range(4):
        energy(pnp.array(np.zeros(count), requires_grad=False))

    assert counter[0] == 4


def test_hardware_efficient_is_deeper_than_uccsd():
    device = statevector_device(QUBITS)

    uccsd_apply, uccsd_count, _ = make_ansatz(UCCSD_STYLE, QUBITS, HF_STATE)

    uccsd = circuit_metrics(
        build_state_node(uccsd_apply, device),
        pnp.array(np.zeros(uccsd_count), requires_grad=True),
        uccsd_count,
    )

    previous_depth = 0

    for depth in (1, 2, 3):

        apply_ansatz, count, _ = make_ansatz(
            HARDWARE_EFFICIENT, QUBITS, HF_STATE, depth=depth
        )

        metrics = circuit_metrics(
            build_state_node(apply_ansatz, device),
            pnp.array(np.zeros(count), requires_grad=True),
            count,
        )

        assert metrics["depth"] > uccsd["depth"], (depth, metrics["depth"])
        assert metrics["depth"] > previous_depth
        assert metrics["two_qubit_gates"] == 3 * depth

        previous_depth = metrics["depth"]

    assert uccsd["two_qubit_gates"] == 0, (
        "UCCSD-style uses excitation gates, not raw CNOTs, pre-transpilation"
    )


# ---------------------------------------------------------------------------
# Convergence bookkeeping
# ---------------------------------------------------------------------------


def test_tracker_stops_on_small_energy_change():
    tracker = ConvergenceTracker(energy_tolerance=1e-8, max_iterations=100)

    assert tracker.record(-1.0) is False
    assert tracker.record(-1.1) is False
    assert tracker.record(-1.1) is True
    assert tracker.converged is True
    assert tracker.iterations == 3


def test_tracker_stops_on_max_iterations():
    tracker = ConvergenceTracker(energy_tolerance=1e-30, max_iterations=4)

    stopped = [tracker.record(-1.0 - 0.1 * index) for index in range(4)]

    assert stopped[-1] is True
    assert tracker.converged is False
    assert "max_iterations" in tracker.stop_reason


def test_classify_run_labels():
    assert classify_run(E_EXACT, E_EXACT)["quality"] == "exact"
    assert classify_run(E_EXACT + 1e-5, E_EXACT)["quality"] == (
        "chemical_accuracy"
    )
    assert classify_run(E_EXACT + 1.0, E_EXACT)["quality"] == "stalled"


# ---------------------------------------------------------------------------
# Physics guards
# ---------------------------------------------------------------------------


def test_hartree_fock_state_has_two_electrons_and_is_a_singlet():
    vector = np.zeros(2 ** QUBITS, dtype=complex)

    index = int("".join(str(int(bit)) for bit in HF_STATE), 2)
    vector[index] = 1.0

    analysis = analyse_state(vector, OBSERVABLES, electrons=ELECTRONS)

    assert analysis["particle_number_error"] < 1e-10
    assert abs(analysis["total_spin_squared"]) < 1e-10
    assert analysis["in_physical_sector"] is True


def test_variational_bound_flags_an_impossible_energy():
    below = check_variational_bound(E_EXACT - 1e-6, E_EXACT)
    assert below["violates_variational_bound"] is True

    at = check_variational_bound(E_EXACT, E_EXACT)
    assert at["violates_variational_bound"] is False

    above = check_variational_bound(E_HF, E_EXACT)
    assert above["violates_variational_bound"] is False


# ---------------------------------------------------------------------------
# End-to-end VQE
# ---------------------------------------------------------------------------


def test_uccsd_lbfgsb_recovers_the_frozen_ground_state():
    record = run_vqe(
        HAMILTONIAN, QUBITS, HF_STATE, UCCSD_STYLE, "l-bfgs-b",
        SMALL_RANDOM_INIT, 42, E_EXACT, OBSERVABLES,
    )

    assert record["failed"] is False
    assert record["absolute_error"] < 1e-8, record["absolute_error"]
    assert record["violates_variational_bound"] is False
    assert record["particle_number_error"] < 1e-9
    assert abs(record["total_spin_squared"]) < 1e-9
    assert record["circuit_evaluations"] > 0


def test_vqe_is_deterministic_for_a_fixed_seed():
    energies = [
        run_vqe(
            HAMILTONIAN, QUBITS, HF_STATE, UCCSD_STYLE, "l-bfgs-b",
            SMALL_RANDOM_INIT, 42, E_EXACT, OBSERVABLES,
        )["final_energy"]
        for _ in range(2)
    ]

    assert energies[0] == energies[1], energies


def test_vqe_follows_a_corrupted_hamiltonian():
    """The negative control, in miniature.

    If this passes while the Hamiltonian is wrong, the pipeline is reporting a
    remembered number rather than solving the operator it was given.
    """

    corrupted = corrupt_coefficient(HAMILTONIAN, 0, 1e-3)

    corrupted_exact = float(
        np.linalg.eigvalsh(dense_matrix(corrupted, QUBITS))[0]
    )

    assert abs(corrupted_exact - E_EXACT) > 1e-8, (
        "corruption must move the ground state, or the control proves nothing"
    )

    record = run_vqe(
        corrupted, QUBITS, HF_STATE, UCCSD_STYLE, "l-bfgs-b",
        SMALL_RANDOM_INIT, 42, corrupted_exact, OBSERVABLES,
    )

    assert abs(record["final_energy"] - corrupted_exact) < 1e-8
    assert abs(record["final_energy"] - E_EXACT) > 1e-6


def test_parameter_shift_matches_autodiff():
    apply_ansatz, count, _ = make_ansatz(UCCSD_STYLE, QUBITS, HF_STATE)

    energy = build_energy_node(
        HAMILTONIAN, apply_ansatz, statevector_device(QUBITS)
    )

    point = pnp.array([0.3, -0.17, 0.42][:count], requires_grad=True)

    shift = np.array(
        qml.gradients.param_shift(energy)(point), dtype=float
    ).reshape(-1)

    auto = np.array(qml.grad(energy)(point), dtype=float).reshape(-1)

    assert np.max(np.abs(shift - auto)) < 1e-10


def test_optimizer_names_are_the_two_tested():
    assert set(OPTIMIZER_NAMES) == {"adam", "l-bfgs-b"}


def test_unknown_optimizer_raises():
    tracker = ConvergenceTracker(1e-8, 10)

    try:
        run_optimizer("nelder-mead", lambda p: 0.0, np.zeros(1), tracker)
    except ValueError:
        return

    raise AssertionError("unknown optimiser name must raise ValueError")


# ---------------------------------------------------------------------------
# Committed artifact
# ---------------------------------------------------------------------------


def load_results() -> dict:
    path = RESULTS_DIR / "vqe_results.json"

    assert path.exists(), f"missing artifact {path}; run the experiment first"

    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def test_artifact_uses_the_frozen_reference_without_recomputing_it():
    record = load_results()

    assert record["experiment"] == "QEXP-0003"
    assert record["frozen_reference"]["energy_exact_ground_state"] == E_EXACT
    assert record["frozen_reference"]["energy_hartree_fock"] == E_HF

    with open(
        RESULTS_DIR / "experiment_config.json", encoding="utf-8"
    ) as handle:
        config = json.load(handle)

    assert config["frozen_reference_recomputed"] is False
    assert config["shots"] is None
    assert config["exact_statevector"] is True
    assert config["shot_noise"] is False
    assert config["quantum_hardware_used"] is False
    assert config["quantum_advantage_claimed"] is False


def test_artifact_records_every_run_including_the_bad_ones():
    record = load_results()

    assert record["total_runs"] == 80, record["total_runs"]

    stalled = [run for run in record["runs"] if run["quality"] == "stalled"]

    assert stalled, (
        "a sweep with no stalled runs would mean the hardware-efficient "
        "ansatz was not actually tested from random starts"
    )

    off_sector = [
        run for run in record["runs"] if not run["in_physical_sector"]
    ]

    assert off_sector, "off-sector runs were observed and must be recorded"


def test_artifact_has_no_variational_violations():
    record = load_results()

    for run in record["runs"]:
        assert run["violates_variational_bound"] is False, run["run_id"]
        assert run["final_energy"] >= E_EXACT - 1e-9, run["run_id"]


def test_uccsd_runs_in_the_artifact_all_reached_chemical_accuracy():
    record = load_results()

    uccsd = [
        run for run in record["runs"]
        if run["configuration"] == "uccsd_style"
    ]

    assert len(uccsd) == 20

    for run in uccsd:
        assert run["reached_chemical_accuracy"] is True, run["run_id"]
        assert run["particle_number_error"] < 1e-9, run["run_id"]


def test_check_one_failure_is_recorded_not_hidden():
    """The specified check 1 fails. The artifact must say so.

    This test exists so that a future change which quietly relaxes the check
    to make the suite green is caught. If check 1 ever genuinely passes, this
    test should be updated deliberately, with the reason recorded.
    """

    record = load_results()

    check = next(entry for entry in record["checks"] if entry["check"] == 1)

    assert check["passed"] is False
    assert record["all_checks_passed"] is False

    sectors = record["check_details"]["sectors"]

    assert sectors["different_sector_count"] > 0
    assert sectors["offenders"]


def test_remaining_checks_passed():
    record = load_results()

    for entry in record["checks"]:
        if entry["check"] == 1:
            continue
        assert entry["passed"] is True, entry


def test_report_exists_and_states_the_limitations():
    path = (
        ENGINE_ROOT / "experiments" / "QEXP-0003-statevector-vqe"
        / "QEXP-0003_REPORT.md"
    )

    assert path.exists()

    text = path.read_text(encoding="utf-8").lower()

    for phrase in (
        "no shot noise, no quantum hardware",
        "quantum advantage",
        "pyscf",
        "single geometry",
    ):
        assert phrase in text, phrase


def main() -> int:

    tests = [
        (name, value) for name, value in sorted(globals().items())
        if name.startswith("test_") and callable(value)
    ]

    print("=" * 70)
    print("QEXP-0003 test suite (plain asserts; pytest not installed)")
    print("=" * 70)

    failures = []

    for name, function in tests:

        try:
            function()
            print(f"  PASS  {name}")
        except Exception as error:  # noqa: BLE001
            failures.append((name, error))
            print(f"  FAIL  {name}: {type(error).__name__}: {error}")

    print("-" * 70)
    print(f"{len(tests) - len(failures)} / {len(tests)} tests passed")

    if failures:
        print("\nFAILURES:")
        for name, error in failures:
            print(f"  {name}: {type(error).__name__}: {error}")
        return 1

    print("\nAll tests passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
