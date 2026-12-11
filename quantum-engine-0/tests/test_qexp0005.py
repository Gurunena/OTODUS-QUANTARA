"""Tests for QEXP-0005 - noisy VQE for H2.

OTODUS QUANTARA - quantum-engine-0

The noise model is SIMULATED and synthetic with illustrative rates; it is not
a calibrated model of any device. These tests check the implementation, not a
device.

Two groups of tests matter most here:

  * the numpy density-matrix path must agree with `default.mixed`, because the
    sweep uses it. Those are the `test_fast_*` tests.
  * readout error must act in the *measurement* basis, and its mitigation must
    be the exact inverse of the channel actually applied. Getting the frame
    wrong would model something else entirely and still look plausible.

Run:
    .venv\\Scripts\\python.exe quantum-engine-0/tests/test_qexp0005.py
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
    SMALL_RANDOM_INIT,
    UCCSD_TIED,
    gate_level_ansatz,
)

from circuit_builder import build_energy_node  # noqa: E402
from statevector_simulator import statevector_device  # noqa: E402

from energy_estimation import sector_observables  # noqa: E402

from noise_models import (  # noqa: E402
    NOISELESS,
    P2_OVER_P1,
    NoiseSetting,
    confusion_matrix,
    density_matrix_health,
    density_matrix_tape,
    fast_density_matrix,
    fold_operations,
    hardware_operations,
    inverse_confusion_matrix,
    mitigate_readout_error,
    mixed_device,
    noisy_operations,
    richardson_extrapolate,
    richardson_weights,
    simulate_density_matrix,
)

from noisy_estimation import NoisyEnergyEstimator  # noqa: E402

from optimizer import ADAM, SPSA  # noqa: E402

from shot_vqe import run_shot_vqe  # noqa: E402


ELECTRONS = 2
CHEMICAL_ACCURACY = 1.6e-3

HAMILTONIAN, QUBITS = build_mapped_hamiltonian(h2_geometry(), "jordan_wigner")
HF_STATE = qml.qchem.hf_state(ELECTRONS, QUBITS)
OBSERVABLES = sector_observables(ELECTRONS, QUBITS)

APPLY_GATE_LEVEL, GATE_KINDS, FREE_TO_GATE, ANSATZ_LABEL = gate_level_ansatz(
    UCCSD_TIED, QUBITS, HF_STATE
)
FREE_TO_GATE = np.asarray(FREE_TO_GATE, dtype=float)

ENERGY_NODE = build_energy_node(
    HAMILTONIAN, APPLY_GATE_LEVEL, statevector_device(QUBITS)
)

POINTS = (
    np.array([0.0, 0.0]),
    np.array([0.2, -0.05]),
    np.array([-0.7, 0.3]),
    np.array([1.1, 0.9]),
)

SETTINGS = (
    NOISELESS,
    NoiseSetting("p2=1e-3", p2=1e-3),
    NoiseSetting("p2=1e-2", p2=1e-2),
    NoiseSetting("r=1e-2", readout=1e-2),
    NoiseSetting("r=5e-2", readout=5e-2),
    NoiseSetting("combined", p2=5e-3, readout=2e-2),
    NoiseSetting("damped", p2=1e-3, damping=5e-3),
)

ARTIFACT = (
    ENGINE_ROOT / "experiments" / "QEXP-0005-noisy-vqe" / "results"
    / "noisy_vqe_results.json"
)


def exact_energy(free_parameters) -> float:
    return float(ENERGY_NODE(pnp.array(
        FREE_TO_GATE @ np.asarray(free_parameters, dtype=float),
        requires_grad=False,
    )))


def gate_parameters(free_parameters):
    return FREE_TO_GATE @ np.asarray(free_parameters, dtype=float)


def load_artifact() -> dict:
    assert ARTIFACT.is_file(), (
        f"{ARTIFACT} is missing. Run run_qexp0005.py before the artifact "
        "tests."
    )
    with open(ARTIFACT, encoding="utf-8") as handle:
        return json.load(handle)


# ---------------------------------------------------------------------------
# Noise setting bookkeeping
# ---------------------------------------------------------------------------


def test_two_qubit_rate_is_ten_times_the_one_qubit_rate():
    setting = NoiseSetting("x", p2=1e-2)

    assert setting.one_qubit_probability == 1e-3
    assert P2_OVER_P1 == 10.0


def test_explicit_p1_overrides_the_ratio():
    setting = NoiseSetting("x", p2=1e-2, p1=4e-3)

    assert setting.one_qubit_probability == 4e-3


def test_noiseless_setting_reports_itself_as_noiseless():
    assert NOISELESS.noiseless
    assert not NoiseSetting("x", p2=1e-9).noiseless
    assert not NoiseSetting("x", readout=1e-9).noiseless
    assert not NoiseSetting("x", damping=1e-9).noiseless


# ---------------------------------------------------------------------------
# Gate decomposition and folding
# ---------------------------------------------------------------------------


def test_noise_is_charged_per_hardware_gate_not_per_ansatz_block():
    """The undecomposed ansatz is 4 blocks; the hardware circuit is 65 gates.

    Charging noise per block would understate the two-qubit error by more
    than an order of magnitude, so the decomposition is load-bearing.
    """

    script = qml.tape.make_qscript(APPLY_GATE_LEVEL)(
        gate_parameters([0.2, -0.05])
    )

    blocks = len(script.operations)
    hardware = hardware_operations(
        APPLY_GATE_LEVEL, gate_parameters([0.2, -0.05]), QUBITS
    )

    two_qubit = sum(1 for op in hardware if len(op.wires) == 2)

    assert blocks < 10, blocks
    assert two_qubit > 20, two_qubit
    assert all(
        len(op.wires) <= 2 or isinstance(op, qml.BasisState)
        for op in hardware
    )


def test_state_preparation_carries_no_gate_noise():
    hardware = hardware_operations(
        APPLY_GATE_LEVEL, gate_parameters([0.2, -0.05]), QUBITS
    )

    setting = NoiseSetting("x", p2=1e-2)
    noisy = noisy_operations(hardware, setting)

    preparations = [
        index for index, op in enumerate(noisy)
        if isinstance(op, qml.BasisState)
    ]

    assert preparations, "expected a BasisState preparation"

    for index in preparations:
        following = noisy[index + 1]
        assert not isinstance(following, qml.DepolarizingChannel), (
            "a channel was inserted immediately after state preparation"
        )


def test_folding_multiplies_the_gate_count_but_not_the_state():
    """Folding is the identity on the noiseless state and triples the gates."""

    hardware = hardware_operations(
        APPLY_GATE_LEVEL, gate_parameters([0.3, -0.2]), QUBITS
    )

    unitaries = sum(
        1 for op in hardware if not isinstance(op, qml.BasisState)
    )

    for scale in (1, 3, 5):

        folded = fold_operations(hardware, scale)
        folded_unitaries = sum(
            1 for op in folded if not isinstance(op, qml.BasisState)
        )

        assert folded_unitaries == scale * unitaries, (scale, folded_unitaries)

        noiseless = simulate_density_matrix(folded, QUBITS)
        reference = simulate_density_matrix(hardware, QUBITS)

        assert np.max(np.abs(noiseless - reference)) < 1e-10, scale


def test_folding_rejects_even_and_non_positive_scale_factors():
    hardware = hardware_operations(
        APPLY_GATE_LEVEL, gate_parameters([0.1, 0.1]), QUBITS
    )

    for bad in (0, 2, 4, -1):
        try:
            fold_operations(hardware, bad)
        except ValueError:
            continue
        raise AssertionError(f"scale factor {bad} should have been rejected")


def test_folding_increases_the_noise_it_is_meant_to_scale():
    setting = NoiseSetting("x", p2=5e-3)

    biases = []

    for scale in (1, 3, 5):
        estimator = NoisyEnergyEstimator(
            HAMILTONIAN, APPLY_GATE_LEVEL, QUBITS, setting, None,
            scale_factor=scale,
        )
        biases.append(
            estimator.energy(gate_parameters([0.11, -0.03]))
        )

    assert biases[0] < biases[1] < biases[2], biases


# ---------------------------------------------------------------------------
# The numpy density-matrix path against default.mixed
# ---------------------------------------------------------------------------


def test_fast_path_agrees_with_default_mixed_on_every_setting():
    """The sweep uses the numpy path, so this is the test that licenses it."""

    device = mixed_device(QUBITS)

    worst = 0.0

    for setting in SETTINGS:
        for scale in (1, 3):
            for point in POINTS[:3]:

                reference = np.asarray(qml.execute(
                    [density_matrix_tape(
                        APPLY_GATE_LEVEL, gate_parameters(point), QUBITS,
                        setting, scale)],
                    device,
                )[0])

                fast = fast_density_matrix(
                    APPLY_GATE_LEVEL, gate_parameters(point), QUBITS,
                    setting, scale,
                )

                worst = max(worst, float(np.max(np.abs(reference - fast))))

    assert worst < 1e-10, worst


def test_fast_path_is_the_more_accurate_of_the_two():
    """Trace is exactly conserved, so trace error measures the drift.

    Recorded because the agreement above is ~1e-12 rather than ~1e-16, and it
    would be easy to read that as this implementation being the sloppy one.
    """

    device = mixed_device(QUBITS)
    setting = NoiseSetting("x", p2=1e-3)
    point = gate_parameters([0.2, -0.05])

    reference = np.asarray(qml.execute(
        [density_matrix_tape(APPLY_GATE_LEVEL, point, QUBITS, setting, 1)],
        device,
    )[0])
    fast = fast_density_matrix(APPLY_GATE_LEVEL, point, QUBITS, setting, 1)

    reference_error = density_matrix_health(reference)["trace_error"]
    fast_error = density_matrix_health(fast)["trace_error"]

    assert fast_error < reference_error, (fast_error, reference_error)
    assert fast_error < 1e-14, fast_error


def test_depolarising_channel_matches_the_textbook_formula():
    """A single channel, where no accumulation can hide a convention error."""

    probability = 0.3

    operations = [
        qml.BasisState(np.array([1, 0, 0, 0]), wires=range(QUBITS)),
        qml.DepolarizingChannel(probability, wires=0),
    ]

    rho = simulate_density_matrix(operations, QUBITS)
    diagonal = np.real(np.diag(rho))

    # |1> -> (1-p)|1><1| + (p/3)(|0><0| + |0><0| + |1><1|)
    assert abs(diagonal[0] - 2.0 * probability / 3.0) < 1e-12, diagonal[0]
    assert abs(diagonal[8] - (1.0 - 2.0 * probability / 3.0)) < 1e-12


def test_density_matrices_stay_physical_under_every_setting():
    for setting in SETTINGS:
        for scale in (1, 3, 5):
            for point in POINTS:

                rho = fast_density_matrix(
                    APPLY_GATE_LEVEL, gate_parameters(point), QUBITS,
                    setting, scale,
                )

                health = density_matrix_health(rho, 1e-10)

                assert health["healthy"], (setting.label, scale, health)


def test_depolarising_drives_the_state_toward_maximally_mixed():
    """At p = 3/4 a single-qubit channel is complete depolarisation."""

    operations = [
        qml.BasisState(np.array([1, 1, 0, 0]), wires=range(QUBITS)),
    ] + [qml.DepolarizingChannel(0.75, wires=wire) for wire in range(QUBITS)]

    rho = simulate_density_matrix(operations, QUBITS)

    assert np.max(np.abs(rho - np.eye(2 ** QUBITS) / 2 ** QUBITS)) < 1e-12


# ---------------------------------------------------------------------------
# Zero noise reproduces QEXP-0003 / QEXP-0004
# ---------------------------------------------------------------------------


def test_zero_noise_reproduces_the_statevector_energy():
    estimator = NoisyEnergyEstimator(
        HAMILTONIAN, APPLY_GATE_LEVEL, QUBITS, NOISELESS, None
    )

    for point in POINTS:
        difference = abs(
            estimator.energy(gate_parameters(point)) - exact_energy(point)
        )
        assert difference < 1e-10, (point, difference)


def test_zero_parameters_give_the_hartree_fock_energy():
    estimator = NoisyEnergyEstimator(
        HAMILTONIAN, APPLY_GATE_LEVEL, QUBITS, NOISELESS, None
    )

    assert abs(
        estimator.energy(gate_parameters([0.0, 0.0]))
        - (-1.1169989968863736)
    ) < 1e-9


def test_analytic_estimator_charges_no_shots():
    estimator = NoisyEnergyEstimator(
        HAMILTONIAN, APPLY_GATE_LEVEL, QUBITS,
        NoiseSetting("x", p2=1e-3), None,
    )

    estimator.energy(gate_parameters([0.2, -0.05]))

    assert estimator.total_shots == 0
    assert estimator.evaluations == 1
    assert estimator.shots_per_evaluation is None


def test_shot_accounting_is_exact():
    estimator = NoisyEnergyEstimator(
        HAMILTONIAN, APPLY_GATE_LEVEL, QUBITS,
        NoiseSetting("x", p2=1e-3), 2000, seed=1,
    )

    for _ in range(4):
        estimator.energy(gate_parameters([0.2, -0.05]))

    assert estimator.groups == 5
    assert estimator.shots_per_evaluation == 10_000
    assert estimator.total_shots == 4 * 10_000
    assert estimator.evaluations == 4


# ---------------------------------------------------------------------------
# Grouping is reused, not redefined
# ---------------------------------------------------------------------------


def test_grouping_matches_qexp0004():
    """Same identity offset, same group count, same group sizes."""

    estimator = NoisyEnergyEstimator(
        HAMILTONIAN, APPLY_GATE_LEVEL, QUBITS, NOISELESS, None
    )

    assert estimator.groups == 5
    assert sorted(
        len(group) for group in estimator.grouped_observables
    ) == [1, 1, 1, 1, 10]
    assert abs(estimator.offset - (-0.09057899474955908)) < 1e-9


def test_group_signs_reproduce_expectations_from_distributions():
    """<P> recovered from the rotated distribution must match qml.expval."""

    estimator = NoisyEnergyEstimator(
        HAMILTONIAN, APPLY_GATE_LEVEL, QUBITS, NOISELESS, None
    )

    rho = estimator.density_matrix(gate_parameters([0.2, -0.05]))
    distributions = estimator.group_distributions(rho)

    device = statevector_device(QUBITS)

    for group, signs, distribution in zip(
        estimator.grouped_observables, estimator._signs, distributions
    ):
        for index, observable in enumerate(group):

            @qml.qnode(device)
            def node(observable=observable):
                APPLY_GATE_LEVEL(gate_parameters([0.2, -0.05]))
                return qml.expval(observable)

            recovered = float(signs[index] @ distribution)

            assert abs(recovered - float(node())) < 1e-10, (
                observable, recovered
            )


# ---------------------------------------------------------------------------
# Readout error and its mitigation
# ---------------------------------------------------------------------------


def test_confusion_matrix_is_a_tensor_product_and_stochastic():
    for readout in (0.0, 0.01, 0.05, 0.3):

        matrix = confusion_matrix(QUBITS, readout)

        assert matrix.shape == (2 ** QUBITS, 2 ** QUBITS)
        assert np.allclose(matrix.sum(axis=0), 1.0)
        assert np.all(matrix >= 0.0)
        assert abs(matrix[0, 0] - (1.0 - readout) ** QUBITS) < 1e-12


def test_confusion_matrix_is_singular_at_one_half():
    try:
        inverse_confusion_matrix(QUBITS, 0.5)
    except ValueError:
        return

    raise AssertionError("r = 0.5 should have been rejected as singular")


def test_readout_error_scales_a_weight_k_pauli_by_one_minus_two_r():
    """The analytic signature of a symmetric independent bit flip.

    This is the test that would catch applying the bit flip in the wrong
    frame: a flip before the measurement-basis rotation does not produce this
    scaling.
    """

    for readout in (0.01, 0.05):

        clean = NoisyEnergyEstimator(
            HAMILTONIAN, APPLY_GATE_LEVEL, QUBITS, NOISELESS, None
        )
        noisy = NoisyEnergyEstimator(
            HAMILTONIAN, APPLY_GATE_LEVEL, QUBITS,
            NoiseSetting("r", readout=readout), None,
        )

        point = gate_parameters([0.2, -0.05])

        rho_clean = clean.density_matrix(point)
        rho_noisy = noisy.density_matrix(point)

        clean_distributions = clean.group_distributions(rho_clean)
        noisy_distributions = noisy.measured_distributions(rho_noisy)

        for group, signs, pure, measured in zip(
            noisy.grouped_observables, noisy._signs,
            clean_distributions, noisy_distributions,
        ):
            for index, observable in enumerate(group):

                weight = len(observable.wires)
                expected = (
                    (1.0 - 2.0 * readout) ** weight
                    * float(signs[index] @ pure)
                )
                actual = float(signs[index] @ measured)

                assert abs(actual - expected) < 1e-10, (
                    readout, observable, actual, expected
                )


def test_readout_mitigation_is_exact_in_the_analytic_limit():
    for readout in (0.01, 0.05, 0.2):

        raw = NoisyEnergyEstimator(
            HAMILTONIAN, APPLY_GATE_LEVEL, QUBITS,
            NoiseSetting("r", readout=readout), None,
        )
        mitigated = NoisyEnergyEstimator(
            HAMILTONIAN, APPLY_GATE_LEVEL, QUBITS,
            NoiseSetting("r", readout=readout), None, mitigate_readout=True,
        )

        for point in POINTS[:3]:

            target = exact_energy(point)

            assert abs(raw.energy(gate_parameters(point)) - target) > 1e-6, (
                "expected a readout bias to be present at all"
            )
            assert abs(
                mitigated.energy(gate_parameters(point)) - target
            ) < 1e-10, (readout, point)


def test_readout_mitigation_does_nothing_for_depolarising_noise():
    setting = NoiseSetting("p", p2=5e-3)

    raw = NoisyEnergyEstimator(
        HAMILTONIAN, APPLY_GATE_LEVEL, QUBITS, setting, None
    ).energy(gate_parameters([0.11, -0.03]))

    mitigated = NoisyEnergyEstimator(
        HAMILTONIAN, APPLY_GATE_LEVEL, QUBITS, setting, None,
        mitigate_readout=True,
    ).energy(gate_parameters([0.11, -0.03]))

    assert abs(raw - mitigated) < 1e-12, (raw, mitigated)


def test_mitigation_can_return_negative_probabilities():
    """A^-1 is not stochastic. The report claims this; the test pins it."""

    distribution = np.zeros(2 ** QUBITS)
    distribution[0] = 1.0

    corrected = mitigate_readout_error(
        distribution, QUBITS, 0.05, renormalise=False
    )

    assert np.min(corrected) < 0.0, corrected


# ---------------------------------------------------------------------------
# Richardson extrapolation
# ---------------------------------------------------------------------------


def test_richardson_weights_sum_to_one():
    for factors in ((1, 3), (1, 3, 5), (1, 2, 3)):
        assert abs(richardson_weights(factors).sum() - 1.0) < 1e-12, factors


def test_richardson_weights_for_one_three_five():
    weights = richardson_weights((1, 3, 5))

    assert np.allclose(weights, [1.875, -1.25, 0.375]), weights


def test_richardson_extrapolation_is_exact_on_a_polynomial():
    """Degree-2 polynomial through 3 points must be recovered exactly at 0."""

    def polynomial(scale):
        return 2.0 - 0.5 * scale + 0.25 * scale ** 2

    factors = (1, 3, 5)
    energies = [polynomial(scale) for scale in factors]

    assert abs(
        richardson_extrapolate(factors, energies) - polynomial(0.0)
    ) < 1e-10


def test_richardson_extrapolation_rejects_mismatched_lengths():
    try:
        richardson_extrapolate((1, 3, 5), (1.0, 2.0))
    except ValueError:
        return

    raise AssertionError("mismatched lengths should have been rejected")


# ---------------------------------------------------------------------------
# The bias itself
# ---------------------------------------------------------------------------


def test_maximally_mixed_energy_equals_the_identity_coefficient():
    """Every non-identity Pauli is traceless, so Tr(H)/2^n = c_I.

    This is the reason the depolarising bias is positive for H2: c_I sits
    above E0, so contraction toward the mixed state raises the energy.
    """

    matrix = qml.matrix(HAMILTONIAN, wire_order=range(QUBITS))
    estimator = NoisyEnergyEstimator(
        HAMILTONIAN, APPLY_GATE_LEVEL, QUBITS, NOISELESS, None
    )

    assert abs(
        np.real(np.trace(matrix)) / 2 ** QUBITS - estimator.offset
    ) < 1e-10

    assert estimator.offset > -1.137306035961688, (
        "c_I must lie above E0 for the bias to be positive"
    )


def test_bias_is_positive_and_grows_with_the_error_rate():
    point = gate_parameters([0.0, 0.0])

    previous = None

    for p2 in (1e-3, 5e-3, 1e-2):

        energy = NoisyEnergyEstimator(
            HAMILTONIAN, APPLY_GATE_LEVEL, QUBITS,
            NoiseSetting("p", p2=p2), None,
        ).energy(point)

        bias = energy - exact_energy([0.0, 0.0])

        assert bias > 0.0, (p2, bias)

        if previous is not None:
            assert bias > previous, (p2, bias, previous)

        previous = bias


def test_readout_bias_is_positive_and_grows_with_r():
    previous = None

    for readout in (1e-2, 5e-2):

        energy = NoisyEnergyEstimator(
            HAMILTONIAN, APPLY_GATE_LEVEL, QUBITS,
            NoiseSetting("r", readout=readout), None,
        ).energy(gate_parameters([0.2, -0.05]))

        bias = energy - exact_energy([0.2, -0.05])

        assert bias > 0.0, (readout, bias)

        if previous is not None:
            assert bias > previous, (readout, bias, previous)

        previous = bias


def test_smallest_grid_rate_already_exceeds_chemical_accuracy():
    """The headline claim: even 1e-3 two-qubit error blows the budget."""

    energy = NoisyEnergyEstimator(
        HAMILTONIAN, APPLY_GATE_LEVEL, QUBITS,
        NoiseSetting("p", p2=1e-3), None,
    ).energy(gate_parameters([0.0, 0.0]))

    bias = energy - exact_energy([0.0, 0.0])

    assert bias > 10 * CHEMICAL_ACCURACY, bias


# ---------------------------------------------------------------------------
# The driver, reused through its hook
# ---------------------------------------------------------------------------


def _factory(setting, shots_per_group_override=None):

    def factory(hamiltonian, apply_ansatz, qubits, shots_per_group, seed):
        return NoisyEnergyEstimator(
            hamiltonian, apply_ansatz, qubits, setting,
            shots_per_group if shots_per_group_override is None
            else shots_per_group_override,
            seed=seed,
        )

    return factory


def test_driver_accepts_a_noisy_estimator_without_being_forked():
    setting = NoiseSetting("p", p2=1e-3)

    record = run_shot_vqe(
        HAMILTONIAN, QUBITS, HF_STATE, UCCSD_TIED, SPSA, SMALL_RANDOM_INIT,
        42, 10_000, -1.137306035961688, OBSERVABLES, iterations=6,
        electrons=ELECTRONS, estimator_factory=_factory(setting),
        monitor_every=2,
    )

    assert not record["failed"], record["failure_reason"]
    assert record["total_shots"] > 0
    assert record["noisy_final_energy"] != record["exact_final_energy"]


def test_driver_records_the_noisy_energy_for_the_cost_curve():
    record = run_shot_vqe(
        HAMILTONIAN, QUBITS, HF_STATE, UCCSD_TIED, SPSA, SMALL_RANDOM_INIT,
        7, 10_000, -1.137306035961688, OBSERVABLES, iterations=6,
        electrons=ELECTRONS,
        estimator_factory=_factory(NoiseSetting("p", p2=1e-3)),
        monitor_every=2,
    )

    monitored = [
        entry for entry in record["trace"]
        if entry["noisy_energy"] is not None
    ]

    assert monitored, "monitor_every should have recorded noisy energies"
    assert record["monitor_every"] == 2


def test_monitor_every_zero_records_no_noisy_energies():
    record = run_shot_vqe(
        HAMILTONIAN, QUBITS, HF_STATE, UCCSD_TIED, SPSA, SMALL_RANDOM_INIT,
        7, 10_000, -1.137306035961688, OBSERVABLES, iterations=4,
        electrons=ELECTRONS,
        estimator_factory=_factory(NoiseSetting("p", p2=1e-3)),
        monitor_every=0,
    )

    assert all(
        entry["noisy_energy"] is None for entry in record["trace"]
    )
    assert record["noisy_crossing_shots"] is None


def test_noisy_run_is_reproducible():
    energies = []

    for _ in range(2):
        record = run_shot_vqe(
            HAMILTONIAN, QUBITS, HF_STATE, UCCSD_TIED, ADAM,
            SMALL_RANDOM_INIT, 21, 10_000, -1.137306035961688, OBSERVABLES,
            iterations=3, electrons=ELECTRONS,
            estimator_factory=_factory(NoiseSetting("c", p2=5e-3,
                                                    readout=2e-2)),
            monitor_every=1,
        )
        energies.append(record["noisy_final_energy"])

    assert energies[0] == energies[1], energies


def test_different_seeds_give_different_samples():
    setting = NoiseSetting("p", p2=1e-3)

    first = NoisyEnergyEstimator(
        HAMILTONIAN, APPLY_GATE_LEVEL, QUBITS, setting, 2000, seed=1
    ).energy(gate_parameters([0.2, -0.05]))

    second = NoisyEnergyEstimator(
        HAMILTONIAN, APPLY_GATE_LEVEL, QUBITS, setting, 2000, seed=2
    ).energy(gate_parameters([0.2, -0.05]))

    assert first != second


def test_tied_ansatz_stays_in_the_physical_sector_under_noise():
    """The exact state at the final parameters is still a 2-electron singlet.

    Noise acts on the measured energy, not on the parameters, so the sector
    check is on the noise-free state the parameters describe.
    """

    record = run_shot_vqe(
        HAMILTONIAN, QUBITS, HF_STATE, UCCSD_TIED, SPSA, SMALL_RANDOM_INIT,
        42, 10_000, -1.137306035961688, OBSERVABLES, iterations=6,
        electrons=ELECTRONS,
        estimator_factory=_factory(NoiseSetting("p", p2=5e-3)),
        monitor_every=3,
    )

    assert abs(record["particle_number"] - 2.0) < 1e-6, record
    assert abs(record["total_spin_squared"]) < 1e-6, record
    assert record["in_physical_sector"]


# ---------------------------------------------------------------------------
# Artifact tests - these need the experiment to have been run
# ---------------------------------------------------------------------------


def test_artifact_uses_the_frozen_reference_without_recomputing_it():
    record = load_artifact()

    assert record["frozen_reference"]["energy_exact_ground_state"] == (
        -1.137306035961688
    )
    assert "QEXP-0001" in record["frozen_reference"]["source"]


def test_artifact_states_the_synthetic_noise_disclaimer():
    record = load_artifact()

    disclaimer = record["disclaimer"].lower()

    assert "simulated" in disclaimer
    assert "not a calibrated model" in disclaimer


def test_artifact_bias_is_positive_at_every_noisy_setting():
    record = load_artifact()

    noisy = [
        row for row in record["experiment_a"]["rows"] if not row["noiseless"]
    ]

    assert noisy, "expected at least one noisy setting"

    for row in noisy:
        assert row["bias_vs_exact_optimum"] > 0.0, row
        assert row["bias_in_chemical_accuracy"] > 1.0, row


def test_artifact_parameters_beat_the_reported_energies():
    """Prediction D3, as recorded by the run."""

    record = load_artifact()

    noisy = [
        entry for entry in record["summaries"]
        if entry["noise_label"] != "noiseless"
        and entry["shots_requested"] == record["primary_shots"]
    ]

    assert noisy

    for entry in noisy:
        reported = entry["reported_absolute_error"]["mean"]
        exact = entry["exact_absolute_error"]["mean"]

        assert exact < reported, (entry["noise_label"], exact, reported)


def test_artifact_records_every_run_including_failures():
    record = load_artifact()

    settings = len(record["noise_grid"])
    optimizers = 2
    shot_arms = 2 if record.get("secondary_shots") else 1
    seeds = len(record["seeds"]) if "seeds" in record else None

    assert len(record["runs"]) > 0

    # Every (setting, optimiser, shot arm) cell must be fully populated.
    assert len(record["runs"]) % (settings * optimizers * shot_arms) == 0, (
        len(record["runs"]), settings, optimizers, shot_arms
    )

    if seeds:
        assert len(record["runs"]) == (
            settings * optimizers * shot_arms * seeds
        ), len(record["runs"])

    for run in record["runs"]:
        assert "failed" in run
        assert "noisy_absolute_error" in run
        assert "exact_absolute_error" in run
        assert run["noise_label"] in [
            setting["label"] for setting in record["noise_grid"]
        ]


def test_artifact_cost_curve_reports_never_crossed_rather_than_dropping_it():
    record = load_artifact()

    noisy_rows = [
        row for row in record["experiment_c"]
        if row["noise_label"] != "noiseless"
    ]

    assert noisy_rows

    for row in noisy_rows:
        assert (
            row["reported_crossed"] + row["reported_never_crossed"]
            == row["runs"]
        ), row


def test_artifact_mitigation_is_exact_for_pure_readout():
    record = load_artifact()

    pure = [
        row for row in record["experiment_d"]["rows"]
        if row["readout"] > 0 and row["p2"] == 0 and row["damping"] == 0
    ]

    assert pure

    for row in pure:
        assert abs(row["readout_mitigated_bias"]) < 1e-10, row
        assert abs(row["raw_bias"]) > 1e-4, row


def test_artifact_cross_validation_check_is_present_and_passing():
    record = load_artifact()

    check = next(
        entry for entry in record["checks"] if entry["check"] == 7
    )

    assert check["passed"], check
    assert record["check_details"]["cross_validation"]["worst_difference"] < (
        1e-10
    )


def test_artifact_check_three_relaxation_is_visible():
    """If the tolerance was used, the strict count must be recorded too."""

    record = load_artifact()

    variational = record["check_details"]["variational"]

    assert "below_reference_strict_count" in variational
    assert "tolerance" in variational

    if variational["below_reference_strict_count"]:
        assert variational["smallest_margin"] > -variational["tolerance"], (
            "a margin beyond the tolerance must fail the check"
        )


def test_artifact_report_and_plot_exist_and_state_the_limitations():
    report = (
        ENGINE_ROOT / "experiments" / "QEXP-0005-noisy-vqe"
        / "QEXP-0005_REPORT.md"
    )
    plot = (
        ENGINE_ROOT / "experiments" / "QEXP-0005-noisy-vqe" / "results"
        / "noise_vs_cost.png"
    )

    assert report.is_file(), report
    assert plot.is_file(), plot

    text = report.read_text(encoding="utf-8").lower()

    assert "simulated" in text
    assert "not a calibrated model of any real device" in text
    assert "no quantum advantage" in text
    assert "limitations" in text


def test_artifact_preregistration_exists_and_names_its_open_predictions():
    path = (
        ENGINE_ROOT / "experiments" / "QEXP-0005-noisy-vqe"
        / "PREREGISTRATION.md"
    )

    assert path.is_file(), path

    text = path.read_text(encoding="utf-8")

    for marker in ("D3", "R2", "M2", "C1", "C2"):
        assert marker in text, marker

    assert "Not yet run" in text


def main() -> int:

    tests = [
        (name, value) for name, value in sorted(globals().items())
        if name.startswith("test_") and callable(value)
    ]

    print("=" * 70)
    print("QEXP-0005 test suite (plain asserts; pytest not installed)")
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
