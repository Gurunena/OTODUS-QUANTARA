"""Tests for QEXP-0004 - finite-shot VQE for H2.

OTODUS QUANTARA - quantum-engine-0

pytest is not installed in this environment, so these are plain `test_*`
functions with bare asserts plus a `__main__` runner. They remain valid pytest
tests if pytest is installed later.

The expensive sweep lives in the experiment script. These tests check the
pieces that could be silently wrong - the measurement decomposition, the
shift rules, spin adaptation, shot accounting and reproducibility - and then
verify the committed artifact.

Run directly:

    .venv\\Scripts\\python.exe quantum-engine-0/tests/test_qexp0004.py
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

from molecular_hamiltonian import build_mapped_hamiltonian  # noqa: E402

from ansatz import (  # noqa: E402
    GATE_FERMIONIC_SINGLE_EXCITATION,
    GATE_SINGLE_EXCITATION,
    SMALL_RANDOM_INIT,
    UCCSD_STYLE,
    UCCSD_TIED,
    UCCSD_TIED_PLAIN,
    gate_level_ansatz,
    gate_shift_rule,
    initial_parameters,
    make_ansatz,
    uccsd_tied_parameter_count,
)

from circuit_builder import build_energy_node, build_state_node  # noqa: E402

from statevector_simulator import statevector_device  # noqa: E402

from shot_simulator import device_description, shot_device  # noqa: E402

from energy_estimation import (  # noqa: E402
    ShotEnergyEstimator,
    analyse_state,
    group_variances,
    predicted_standard_error,
    qwc_groups,
    sector_observables,
    split_identity,
)

from optimizer import (  # noqa: E402
    SHOT_OPTIMIZER_NAMES,
    parameter_shift_gradient,
    run_adam_parameter_shift,
    run_spsa,
)

from shot_vqe import run_shot_vqe  # noqa: E402


RESULTS_DIR = (
    ENGINE_ROOT / "experiments" / "QEXP-0004-finite-shot-vqe" / "results"
)

FROZEN_REFERENCE_PATH = (
    ENGINE_ROOT / "experiments" / "QEXP-0001-h2-reference"
    / "results" / "reference_energies.json"
)

ELECTRONS = 2


with open(FROZEN_REFERENCE_PATH, encoding="utf-8") as _handle:
    REFERENCE = json.load(_handle)["reference"]

E_EXACT = REFERENCE["energy_exact_dense_numpy"]
E_HF = REFERENCE["energy_hartree_fock"]

HAMILTONIAN, QUBITS = build_mapped_hamiltonian(h2_geometry(), "jordan_wigner")

HF_STATE = qml.qchem.hf_state(ELECTRONS, QUBITS)

OBSERVABLES = sector_observables(ELECTRONS, QUBITS)


def exact_estimator(ansatz_name=UCCSD_TIED):
    apply_gate_level, _, _, _ = gate_level_ansatz(
        ansatz_name, QUBITS, HF_STATE
    )
    return ShotEnergyEstimator(
        HAMILTONIAN, apply_gate_level, QUBITS, statevector_device(QUBITS), None
    )


# ---------------------------------------------------------------------------
# Measurement decomposition
# ---------------------------------------------------------------------------


def test_identity_is_split_off_not_measured():
    offset, coefficients, observables = split_identity(HAMILTONIAN)

    all_coefficients, all_observables = HAMILTONIAN.terms()

    assert len(observables) == len(all_observables) - 1
    assert all(len(observable.wires) > 0 for observable in observables), (
        "a wireless identity cannot be given to qml.expval"
    )

    # The decomposition must reconstruct the Hamiltonian exactly.
    total = offset + sum(coefficients)
    assert abs(total - sum(float(c) for c in all_coefficients)) < 1e-12


def test_groups_partition_every_pauli_term_exactly_once():
    _, coefficients, observables = split_identity(HAMILTONIAN)

    grouped_observables, grouped_coefficients = qwc_groups(
        coefficients, observables
    )

    grouped_total = sum(len(group) for group in grouped_observables)

    assert grouped_total == len(observables), (grouped_total, len(observables))

    flat = [
        float(value) for group in grouped_coefficients for value in group
    ]

    assert abs(sum(flat) - sum(coefficients)) < 1e-12


def test_groups_are_qubit_wise_commuting():
    """Every pair inside a group must commute qubit by qubit."""

    _, coefficients, observables = split_identity(HAMILTONIAN)

    grouped_observables, _ = qwc_groups(coefficients, observables)

    wire_map = {wire: wire for wire in range(QUBITS)}

    for group in grouped_observables:

        words = [
            qml.pauli.pauli_word_to_string(observable, wire_map=wire_map)
            for observable in group
        ]

        for first in words:
            for second in words:
                for left, right in zip(first, second):
                    assert left == "I" or right == "I" or left == right, (
                        f"{first} and {second} are not qubit-wise commuting"
                    )


def test_exact_estimator_matches_expval():
    estimator = exact_estimator(UCCSD_TIED)

    apply_gate_level, _, free_to_gate, _ = gate_level_ansatz(
        UCCSD_TIED, QUBITS, HF_STATE
    )

    node = build_energy_node(
        HAMILTONIAN, apply_gate_level, statevector_device(QUBITS)
    )

    for free in ([0.0, 0.0], [0.225, 0.0], [0.5, -0.3]):

        gate_parameters = free_to_gate @ np.array(free, dtype=float)

        grouped = estimator.energy(gate_parameters)
        direct = float(node(pnp.array(gate_parameters, requires_grad=False)))

        assert abs(grouped - direct) < 1e-12, (free, grouped, direct)


def test_zero_parameters_give_the_hartree_fock_energy():
    estimator = exact_estimator(UCCSD_TIED)

    energy = estimator.energy(np.zeros(3))

    assert abs(energy - E_HF) < 1e-10, (energy, E_HF)


# ---------------------------------------------------------------------------
# Shot accounting
# ---------------------------------------------------------------------------


def test_shot_accounting_is_exact():
    apply_gate_level, _, _, _ = gate_level_ansatz(
        UCCSD_TIED, QUBITS, HF_STATE
    )

    estimator = ShotEnergyEstimator(
        HAMILTONIAN, apply_gate_level, QUBITS,
        shot_device(QUBITS, seed=1), 200,
    )

    assert estimator.total_shots == 0
    assert estimator.evaluations == 0
    assert estimator.shots_per_evaluation == 200 * estimator.groups

    estimator.energies([np.zeros(3)] * 4)

    assert estimator.evaluations == 4
    assert estimator.total_shots == 4 * 200 * estimator.groups


def test_exact_estimator_charges_no_shots():
    estimator = exact_estimator(UCCSD_TIED)

    estimator.energies([np.zeros(3)] * 3)

    assert estimator.shots_per_evaluation is None
    assert estimator.total_shots == 0
    assert estimator.evaluations == 3


def test_shot_device_is_seeded_and_reproducible():
    description = device_description(shot_device(QUBITS, seed=1), 200, 5)

    assert description["name"] == "lightning.qubit"
    assert description["shots_per_energy_evaluation"] == 1000
    assert description["hardware_noise_model"] is None

    apply_gate_level, _, _, _ = gate_level_ansatz(
        UCCSD_TIED, QUBITS, HF_STATE
    )

    point = np.array([0.2, 0.1, 0.1])

    energies = []

    for _ in range(2):
        estimator = ShotEnergyEstimator(
            HAMILTONIAN, apply_gate_level, QUBITS,
            shot_device(QUBITS, seed=99), 500,
        )
        energies.append(estimator.energy(point))

    assert energies[0] == energies[1], energies


def test_different_seeds_give_different_samples():
    apply_gate_level, _, _, _ = gate_level_ansatz(
        UCCSD_TIED, QUBITS, HF_STATE
    )

    point = np.array([0.2, 0.1, 0.1])

    energies = []

    for seed in (1, 2):
        estimator = ShotEnergyEstimator(
            HAMILTONIAN, apply_gate_level, QUBITS,
            shot_device(QUBITS, seed=seed), 500,
        )
        energies.append(estimator.energy(point))

    assert energies[0] != energies[1], (
        "two different seeds returning the same sample mean would mean the "
        "seed is not reaching the sampler"
    )


def test_predicted_standard_error_falls_as_one_over_sqrt_shots():
    estimator = exact_estimator(UCCSD_TIED)

    apply_gate_level, _, free_to_gate, _ = gate_level_ansatz(
        UCCSD_TIED, QUBITS, HF_STATE
    )

    state = np.asarray(build_state_node(
        apply_gate_level, statevector_device(QUBITS)
    )(pnp.array(free_to_gate @ np.array([0.225, 0.0]),
               requires_grad=False))).reshape(-1)

    variances = group_variances(
        estimator.grouped_observables, estimator.grouped_coefficients,
        state, QUBITS,
    )

    assert all(variance >= -1e-12 for variance in variances), variances

    first = predicted_standard_error(variances, 200)
    second = predicted_standard_error(variances, 20_000)

    assert first > second > 0

    # 100x the shots must be 10x less error, to numerical precision.
    assert abs(first / second - 10.0) < 1e-9, first / second

    assert predicted_standard_error(variances, None) == 0.0


# ---------------------------------------------------------------------------
# Spin adaptation - the QEXP-0004 fix
# ---------------------------------------------------------------------------


def spin_squared_at(ansatz_name, free_parameters):
    apply_gate_level, _, free_to_gate, _ = gate_level_ansatz(
        ansatz_name, QUBITS, HF_STATE
    )

    state = np.asarray(build_state_node(
        apply_gate_level, statevector_device(QUBITS)
    )(pnp.array(
        free_to_gate @ np.asarray(free_parameters, dtype=float),
        requires_grad=False,
    ))).reshape(-1)

    return analyse_state(state, OBSERVABLES, electrons=ELECTRONS)


def test_tied_ansatz_is_spin_pure_everywhere():
    """The point of the fix: <S^2> = 0 at every parameter value, not just
    at the optimum."""

    for double in (0.0, 0.1, 0.225, 0.4, 0.7, -0.5):
        for single in (0.0, 0.1, 0.3, 0.7, -0.4):

            analysis = spin_squared_at(UCCSD_TIED, [double, single])

            assert abs(analysis["total_spin_squared"]) < 1e-12, (
                double, single, analysis["total_spin_squared"]
            )
            assert analysis["particle_number_error"] < 1e-12
            assert abs(analysis["total_spin_z"]) < 1e-12


def test_tying_alone_does_not_give_spin_purity():
    """Tying the amplitudes without the parity string is not a fix.

    This is the QEXP-0004 finding that corrects QEXP-0003's stated mechanism.
    `SingleExcitation` is a bare Givens rotation and is the Jordan-Wigner
    image of a fermionic excitation only for adjacent wires.
    """

    analysis = spin_squared_at(UCCSD_TIED_PLAIN, [0.225, 0.3])

    assert abs(analysis["total_spin_squared"]) > 1e-3, (
        "if this ever becomes spin-pure, the parity-string finding in "
        "QEXP-0004 needs revisiting, not this assertion relaxing"
    )

    # Electron number is still conserved: the defect is purely in spin.
    assert analysis["particle_number_error"] < 1e-12


def test_untied_ansatz_contaminates_spin_at_unequal_amplitudes():
    analysis = spin_squared_at(UCCSD_STYLE, [0.225, 0.3, 0.24])

    assert abs(analysis["total_spin_squared"]) > 1e-3
    assert analysis["particle_number_error"] < 1e-12


def test_tied_ansatz_uses_the_fermionic_gate():
    _, gate_kinds, free_to_gate, label = gate_level_ansatz(
        UCCSD_TIED, QUBITS, HF_STATE
    )

    assert gate_kinds.count(GATE_FERMIONIC_SINGLE_EXCITATION) == 2
    assert free_to_gate.shape == (3, 2)
    assert "singlet" in label.lower()

    _, plain_kinds, _, _ = gate_level_ansatz(
        UCCSD_TIED_PLAIN, QUBITS, HF_STATE
    )

    assert plain_kinds.count(GATE_SINGLE_EXCITATION) == 2


def test_tied_parameter_count_is_two():
    assert uccsd_tied_parameter_count() == 2

    _, count, _ = make_ansatz(UCCSD_TIED, QUBITS, HF_STATE)
    assert count == 2

    _, _, free_to_gate, _ = gate_level_ansatz(UCCSD_TIED, QUBITS, HF_STATE)
    assert free_to_gate.shape[1] == 2
    assert free_to_gate.shape[0] == 3, "two parameters still drive three gates"


def test_gate_level_and_free_level_circuits_agree():
    """The two parameterisations of the same ansatz must build one circuit.

    `make_ansatz` takes free parameters and `gate_level_ansatz` takes gate
    parameters, and they are written separately so the gradient can shift one
    gate at a time. Nothing but this test stops them drifting apart.
    """

    for ansatz_name in (UCCSD_TIED, UCCSD_TIED_PLAIN, UCCSD_STYLE):

        apply_free, count, _ = make_ansatz(ansatz_name, QUBITS, HF_STATE)

        apply_gate, _, free_to_gate, _ = gate_level_ansatz(
            ansatz_name, QUBITS, HF_STATE
        )

        free_node = build_state_node(apply_free, statevector_device(QUBITS))
        gate_node = build_state_node(apply_gate, statevector_device(QUBITS))

        free = np.linspace(0.37, -0.21, count)

        from_free = np.asarray(free_node(
            pnp.array(free, requires_grad=False)
        )).reshape(-1)

        from_gate = np.asarray(gate_node(
            pnp.array(free_to_gate @ free, requires_grad=False)
        )).reshape(-1)

        assert np.max(np.abs(from_free - from_gate)) < 1e-12, ansatz_name


def test_tied_map_really_ties_the_singles():
    _, _, free_to_gate, _ = gate_level_ansatz(UCCSD_TIED, QUBITS, HF_STATE)

    gate_parameters = free_to_gate @ np.array([0.3, -0.11])

    assert gate_parameters[0] == 0.3
    assert gate_parameters[1] == gate_parameters[2] == -0.11


# ---------------------------------------------------------------------------
# Gradients
# ---------------------------------------------------------------------------


def test_shift_rules_come_from_pennylane_and_have_four_terms():
    for kind in (GATE_SINGLE_EXCITATION, GATE_FERMIONIC_SINGLE_EXCITATION):
        rule = gate_shift_rule(kind)
        assert rule.shape == (4, 2), (kind, rule.shape)

    ry_rule = gate_shift_rule("RY")
    assert ry_rule.shape == (2, 2)

    try:
        gate_shift_rule("NotAGate")
    except ValueError:
        return

    raise AssertionError("an unregistered gate must raise ValueError")


def test_parameter_shift_gradient_matches_finite_differences():
    """Including through the tie, which a naive implementation gets wrong."""

    for ansatz_name in (UCCSD_TIED, UCCSD_STYLE):

        apply_gate_level, gate_kinds, free_to_gate, _ = gate_level_ansatz(
            ansatz_name, QUBITS, HF_STATE
        )

        rules = [gate_shift_rule(kind) for kind in gate_kinds]

        estimator = ShotEnergyEstimator(
            HAMILTONIAN, apply_gate_level, QUBITS,
            statevector_device(QUBITS), None,
        )

        node = build_energy_node(
            HAMILTONIAN, apply_gate_level, statevector_device(QUBITS)
        )

        free_count = free_to_gate.shape[1]

        point = np.linspace(0.31, -0.17, free_count)

        gradient, points = parameter_shift_gradient(
            estimator, point, free_to_gate, rules
        )

        assert points == 4 * len(gate_kinds)

        def energy(values):
            return float(node(pnp.array(
                free_to_gate @ np.asarray(values, dtype=float),
                requires_grad=False,
            )))

        step = 1e-6

        finite = np.array([
            (energy(point + step * np.eye(free_count)[index])
             - energy(point - step * np.eye(free_count)[index]))
            / (2 * step)
            for index in range(free_count)
        ])

        deviation = float(np.max(np.abs(gradient - finite)))

        assert deviation < 1e-7, (ansatz_name, gradient, finite, deviation)


def test_finite_difference_gradients_are_destroyed_by_shot_noise():
    """Why the L-BFGS-B arm is given an analytic Jacobian, not scipy's default.

    scipy's L-BFGS-B finite-differences the objective with an absolute step of
    about 1.49e-8 when no `jac` is supplied. On a sampled objective the two
    evaluations differ by independent sampling noise of order 1e-2 Ha, which
    the tiny step then divides by: the result is a gradient wrong by many
    orders of magnitude, and usually in the wrong direction.

    This is recorded as a measurement, not an argument. It is the harsher of
    the two L-BFGS-B failure modes, and it is the reason the reported failure
    case uses the parameter-shift Jacobian instead.
    """

    apply_gate_level, gate_kinds, free_to_gate, _ = gate_level_ansatz(
        UCCSD_TIED, QUBITS, HF_STATE
    )

    free_to_gate = np.asarray(free_to_gate, dtype=float)
    free_count = free_to_gate.shape[1]

    noisy = ShotEnergyEstimator(
        HAMILTONIAN, apply_gate_level, QUBITS,
        shot_device(QUBITS, seed=4242), 10_000,
    )

    point = np.array([0.1, -0.05])[:free_count]

    # The estimator must give a *fresh* draw each call. If it did not, the
    # finite difference below would secretly see the exact gradient and this
    # whole failure mode would be an artifact of the seeding scheme.
    repeats = [
        float(noisy.energy(free_to_gate @ point)) for _ in range(5)
    ]

    assert max(repeats) - min(repeats) > 1e-4, repeats

    scipy_step = 1.4901161193847656e-08

    node = build_energy_node(
        HAMILTONIAN, apply_gate_level, statevector_device(QUBITS)
    )

    def exact_energy(values):
        return float(node(pnp.array(
            free_to_gate @ np.asarray(values, dtype=float),
            requires_grad=False,
        )))

    step = 1e-6

    exact_gradient = np.array([
        (exact_energy(point + step * np.eye(free_count)[index])
         - exact_energy(point - step * np.eye(free_count)[index]))
        / (2 * step)
        for index in range(free_count)
    ])

    sampled_gradient = np.array([
        (float(noisy.energy(
            free_to_gate @ (point + scipy_step * np.eye(free_count)[index])))
         - float(noisy.energy(free_to_gate @ point)))
        / scipy_step
        for index in range(free_count)
    ])

    # Not "a bit noisy" - wrong by orders of magnitude.
    ratio = float(
        np.max(np.abs(sampled_gradient)) / np.max(np.abs(exact_gradient))
    )

    assert ratio > 1e3, (sampled_gradient, exact_gradient, ratio)

    # And the parameter-shift Jacobian on the same noisy estimator is not
    # wrecked this way: it stays the same order of magnitude as the truth.
    rules = [gate_shift_rule(kind) for kind in gate_kinds]

    shift_gradient, _ = parameter_shift_gradient(
        noisy, point, free_to_gate, rules
    )

    shift_ratio = float(
        np.max(np.abs(shift_gradient)) / np.max(np.abs(exact_gradient))
    )

    assert 0.1 < shift_ratio < 10.0, (
        shift_gradient, exact_gradient, shift_ratio
    )


def test_gradient_through_the_tie_is_the_sum_of_both_gates():
    """dE/dtheta_shared must pick up BOTH single-excitation gates.

    Shifting the shared free parameter directly would move both gates at
    once, which is not what the shift rule computes. If the chain rule were
    dropped, the tied gradient would equal one gate's contribution and the
    test below would fail.
    """

    apply_gate_level, gate_kinds, free_to_gate, _ = gate_level_ansatz(
        UCCSD_TIED, QUBITS, HF_STATE
    )

    rules = [gate_shift_rule(kind) for kind in gate_kinds]

    estimator = ShotEnergyEstimator(
        HAMILTONIAN, apply_gate_level, QUBITS,
        statevector_device(QUBITS), None,
    )

    point = np.array([0.31, 0.22])

    gradient, _ = parameter_shift_gradient(
        estimator, point, free_to_gate, rules
    )

    # Per-gate gradient at the same gate parameters, untied.
    gate_point = free_to_gate @ point

    identity_map = np.eye(3)

    gate_gradient, _ = parameter_shift_gradient(
        estimator, gate_point, identity_map, rules
    )

    assert abs(gradient[0] - gate_gradient[0]) < 1e-10
    assert abs(gradient[1] - (gate_gradient[1] + gate_gradient[2])) < 1e-10


# ---------------------------------------------------------------------------
# End-to-end
# ---------------------------------------------------------------------------


def test_exact_run_reaches_chemical_accuracy():
    record = run_shot_vqe(
        HAMILTONIAN, QUBITS, HF_STATE, UCCSD_TIED, "adam",
        SMALL_RANDOM_INIT, 42, None, E_EXACT, OBSERVABLES, iterations=60,
    )

    assert record["failed"] is False
    assert record["reached_chemical_accuracy"] is True, (
        record["exact_absolute_error"]
    )
    assert record["total_shots"] == 0
    assert record["in_physical_sector"] is True
    assert abs(record["total_spin_squared"]) < 1e-12


def test_shot_run_is_reproducible_and_accounts_for_its_shots():
    records = [
        run_shot_vqe(
            HAMILTONIAN, QUBITS, HF_STATE, UCCSD_TIED, "spsa",
            SMALL_RANDOM_INIT, 7, 1_000, E_EXACT, OBSERVABLES, iterations=20,
        )
        for _ in range(2)
    ]

    assert records[0]["noisy_final_energy"] == records[1]["noisy_final_energy"]
    assert records[0]["total_shots"] == records[1]["total_shots"]
    assert records[0]["total_shots"] > 0

    # SPSA spends 2 evaluations per iteration plus one final readout.
    assert records[0]["energy_evaluations"] == 2 * 20 + 1

    assert records[0]["total_shots"] == (
        records[0]["energy_evaluations"] * records[0]["shots_per_evaluation"]
    )


def test_shot_run_stays_in_the_physical_sector_with_the_tied_ansatz():
    record = run_shot_vqe(
        HAMILTONIAN, QUBITS, HF_STATE, UCCSD_TIED, "spsa",
        SMALL_RANDOM_INIT, 21, 1_000, E_EXACT, OBSERVABLES, iterations=20,
    )

    assert record["particle_number_error"] < 1e-12
    assert abs(record["total_spin_squared"]) < 1e-12
    assert record["in_physical_sector"] is True


def test_exact_energy_never_falls_below_the_reference():
    """The noisy energy may; the exact energy at those parameters may not."""

    for seed in (42, 7, 21):

        record = run_shot_vqe(
            HAMILTONIAN, QUBITS, HF_STATE, UCCSD_TIED, "adam",
            SMALL_RANDOM_INIT, seed, 1_000, E_EXACT, OBSERVABLES,
            iterations=15,
        )

        assert record["exact_final_energy"] >= E_EXACT - 1e-9, (
            seed, record["exact_final_energy"]
        )
        assert record["exact_violates_variational_bound"] is False


def test_optimizer_names_include_spsa():
    assert set(SHOT_OPTIMIZER_NAMES) == {"adam", "spsa", "l-bfgs-b"}


def test_spsa_costs_two_evaluations_per_iteration():
    apply_gate_level, _, free_to_gate, _ = gate_level_ansatz(
        UCCSD_TIED, QUBITS, HF_STATE
    )

    estimator = ShotEnergyEstimator(
        HAMILTONIAN, apply_gate_level, QUBITS,
        shot_device(QUBITS, seed=3), 100,
    )

    run_spsa(estimator, np.array([0.1, 0.0]), free_to_gate,
             iterations=10, seed=5)

    assert estimator.evaluations == 20, estimator.evaluations


def test_adam_costs_one_gradient_per_iteration():
    apply_gate_level, gate_kinds, free_to_gate, _ = gate_level_ansatz(
        UCCSD_TIED, QUBITS, HF_STATE
    )

    rules = [gate_shift_rule(kind) for kind in gate_kinds]

    estimator = ShotEnergyEstimator(
        HAMILTONIAN, apply_gate_level, QUBITS,
        shot_device(QUBITS, seed=3), 100,
    )

    run_adam_parameter_shift(
        estimator, np.array([0.1, 0.0]), free_to_gate, rules, iterations=5
    )

    # 4 shift terms x 3 gates x 5 iterations, and no cost evaluations.
    assert estimator.evaluations == 4 * 3 * 5, estimator.evaluations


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

    assert record["experiment"] == "QEXP-0004"
    assert record["frozen_reference"]["energy_exact_ground_state"] == E_EXACT
    assert record["frozen_reference"]["energy_hartree_fock"] == E_HF

    with open(
        RESULTS_DIR / "experiment_config.json", encoding="utf-8"
    ) as handle:
        config = json.load(handle)

    assert config["frozen_reference_recomputed"] is False
    assert config["shot_noise"] is True
    assert config["hardware_noise_model"] is None
    assert config["exact_statevector_preparation"] is True
    assert config["quantum_hardware_used"] is False
    assert config["quantum_advantage_claimed"] is False


def test_artifact_records_the_estimator_scaling():
    record = load_results()

    measurements = record["experiment_b"]["measurements"]

    assert len(measurements) >= 3

    shots = [entry["shots_per_evaluation"] for entry in measurements]
    stds = [entry["measured_std"] for entry in measurements]

    assert shots == sorted(shots)

    # Standard deviation must fall as the budget grows.
    assert stds == sorted(stds, reverse=True), stds

    # And it must fall at roughly the square-root rate.
    slope = float(np.polyfit(np.log(shots), np.log(stds), 1)[0])

    assert -0.65 < slope < -0.35, slope


def test_artifact_spin_diagnostic_identifies_the_working_fix():
    record = load_results()

    summary = {
        entry["construction"]: entry
        for entry in record["spin_diagnostic"]["summary"]
    }

    assert summary[UCCSD_TIED]["spin_pure"] is True
    assert summary[UCCSD_TIED_PLAIN]["spin_pure"] is False
    assert summary[UCCSD_STYLE]["spin_pure"] is False

    assert summary[UCCSD_TIED]["max_spin_squared"] < 1e-12
    assert summary[UCCSD_TIED_PLAIN]["max_spin_squared"] > 1e-3


def test_artifact_has_no_variational_violations():
    record = load_results()

    for run in record["runs"] + record["lbfgsb_runs"]:
        assert run["exact_violates_variational_bound"] is False, run["run_id"]


def test_artifact_records_noisy_energies_below_the_reference():
    """These must be present and recorded, not filtered out."""

    record = load_results()

    below = [
        run for run in record["runs"]
        if run["noisy_energy_below_reference"]
    ]

    assert below, (
        "no run ended with a noisy energy below E0, which would be "
        "surprising at these shot counts and suggests the noisy energy is "
        "not being recorded"
    )


def test_artifact_shot_accounting_is_consistent():
    record = load_results()

    for run in record["runs"]:

        if run["shots_per_evaluation"] is None:
            assert run["total_shots"] == 0, run["run_id"]
        else:
            assert run["total_shots"] == (
                run["energy_evaluations"] * run["shots_per_evaluation"]
            ), run["run_id"]


def test_artifact_tied_runs_are_all_in_the_physical_sector():
    record = load_results()

    tied = [run for run in record["runs"] if run["ansatz"] == UCCSD_TIED]

    assert tied

    for run in tied:
        assert run["in_physical_sector"] is True, run["run_id"]
        assert abs(run["total_spin_squared"]) < 1e-10, run["run_id"]


def test_check_four_failure_is_recorded_not_hidden():
    """Check 4 fails because of the untied ansatz. The artifact must say so.

    If a future change makes check 4 pass - for instance by dropping the
    untied variant - this test should be updated deliberately, with the
    reason recorded, rather than quietly relaxed.
    """

    record = load_results()

    check = next(entry for entry in record["checks"] if entry["check"] == 4)

    sectors = record["check_details"]["sectors"]

    assert check["passed"] is False
    assert sectors["by_ansatz"][UCCSD_TIED]["offenders"] == 0
    assert sectors["by_ansatz"][UCCSD_STYLE]["offenders"] > 0


def test_other_checks_passed():
    record = load_results()

    for entry in record["checks"]:
        if entry["check"] == 4:
            continue
        assert entry["passed"] is True, entry


def test_report_and_plot_exist_and_state_the_limitations():
    report = (
        ENGINE_ROOT / "experiments" / "QEXP-0004-finite-shot-vqe"
        / "QEXP-0004_REPORT.md"
    )

    assert report.exists()
    assert (RESULTS_DIR / "noise_vs_cost.png").exists()

    text = report.read_text(encoding="utf-8").lower()

    for phrase in (
        "noiseless-hardware shot-noise simulation",
        "no hardware noise model",
        "quantum advantage",
        "pyscf",
        "exact stopping oracle",
    ):
        assert phrase in text, phrase


def main() -> int:

    tests = [
        (name, value) for name, value in sorted(globals().items())
        if name.startswith("test_") and callable(value)
    ]

    print("=" * 70)
    print("QEXP-0004 test suite (plain asserts; pytest not installed)")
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
