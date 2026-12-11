"""Energy and sector observables from an exact statevector.

OTODUS QUANTARA - quantum-engine-0

Purpose: an energy alone is not a result. A variational energy is only
meaningful if the state producing it lies in the physical sector, so every
final state is checked for electron number and total spin alongside its
energy.

The failure this guards against is specific: an ansatz that does not conserve
particle number can settle in a different sector. If that sector's ground
state were lower than the physical one, the optimiser would return an energy
below the reference and the run would look like a triumph.

Scope note for H2 / STO-3G specifically: the global ground state of this
Hamiltonian over all 2^4 states *is* the 2-electron singlet, confirmed in
QEXP-0001. A sub-reference energy is therefore impossible for this system
regardless of ansatz, so the variational check is necessary but weak here.
The electron-number check is the one carrying real weight, and it would
matter much more for a system whose global minimum sits in a different sector.

Limitation: everything here requires the full statevector and is exact.
On sampling devices these quantities carry their own statistical error.
"""

import numpy as np
import pennylane as qml

from pennylane import numpy as pnp


def sector_observables(electrons: int, qubits: int) -> dict:
    """Dense matrices for particle number, S_z and S^2."""

    return {
        "particle_number": qml.matrix(
            qml.qchem.particle_number(qubits), wire_order=range(qubits)
        ),
        "total_spin_z": qml.matrix(
            qml.qchem.spinz(qubits), wire_order=range(qubits)
        ),
        "total_spin_squared": qml.matrix(
            qml.qchem.spin2(electrons, qubits), wire_order=range(qubits)
        ),
    }


def expectation(state, matrix) -> float:
    return float(np.real(np.conj(state) @ matrix @ state))


def analyse_state(state, observables: dict, electrons: int = 2) -> dict:
    """Sector occupancy of a final state, plus its norm."""

    state = np.asarray(state).reshape(-1)

    values = {
        name: expectation(state, matrix)
        for name, matrix in observables.items()
    }

    return {
        "state_norm": float(np.linalg.norm(state)),
        **values,
        "particle_number_error": abs(
            values["particle_number"] - electrons
        ),
        "total_spin_squared_error": abs(values["total_spin_squared"]),
        "in_physical_sector": (
            abs(values["particle_number"] - electrons) < 1e-6
            and abs(values["total_spin_squared"]) < 1e-6
        ),
    }


def check_variational_bound(
    energy: float,
    reference_energy: float,
    tolerance: float = 1e-9,
) -> dict:
    """Flag any energy below the exact ground state.

    The variational principle forbids this for a normalised state. A violation
    means a bug, a non-Hermitian operator, or a state that has left the
    physical sector into one with a lower minimum. It is never good news.
    """

    margin = energy - reference_energy

    return {
        "energy": float(energy),
        "reference_energy": float(reference_energy),
        "margin_above_reference": float(margin),
        "violates_variational_bound": bool(margin < -tolerance),
        "tolerance": tolerance,
    }


if __name__ == "__main__":

    import sys
    from pathlib import Path

    ENGINE_ROOT = Path(__file__).resolve().parents[1]

    for folder in ("chemistry", "hamiltonian"):
        sys.path.insert(0, str(ENGINE_ROOT / folder))

    from molecular_geometry import h2_geometry
    from molecular_hamiltonian import build_mapped_hamiltonian, dense_matrix

    hamiltonian, qubits = build_mapped_hamiltonian(
        h2_geometry(), "jordan_wigner"
    )

    matrix = dense_matrix(hamiltonian, qubits)

    eigenvalues, eigenvectors = np.linalg.eigh(matrix)

    observables = sector_observables(2, qubits)

    print("OTODUS QUANTARA - quantum-engine-0")
    print("Energy estimation and sector checks")
    print("=" * 56)

    analysis = analyse_state(eigenvectors[:, 0], observables)

    print("exact ground state:")
    for key, value in analysis.items():
        print(f"  {key:26s} {value}")

    print("\nvariational check on E0 itself:")
    print(" ", check_variational_bound(
        float(eigenvalues[0]), float(eigenvalues[0])
    ))


# ----------------------------------------------------------------------
# Finite-shot energy estimation (QEXP-0004)
# ----------------------------------------------------------------------
#
# An exact expectation value is a matrix element. A shot-based one is a sample
# mean, and it needs three things the exact version does not: a decomposition
# of the Hamiltonian into things a device can actually measure, a rule for
# splitting a shot budget across them, and an honest account of the resulting
# variance.
#
# Measurement grouping
# --------------------
# Two Pauli words that are qubit-wise commuting (QWC) can be read off the same
# measurement samples: on every qubit, either they carry the same Pauli or one
# carries the identity. Grouping the Hamiltonian into QWC sets therefore cuts
# the number of distinct circuit executions per energy evaluation.
#
# It matters that the samples WITHIN a group are shared, because then the
# group's estimator is the sample mean of the single random variable
# O_g = sum_i c_i P_i, whose variance includes the covariances between the
# Paulis. Treating each Pauli as independently measured would predict a
# different (here smaller) variance. The analytic prediction below uses the
# shared-sample model, and QEXP-0004 check 2 tests it against measurement.
#
# Limitations:
#   * The shot budget is split UNIFORMLY across groups. Weighting by each
#     group's variance would reduce the total error at the same budget; it is
#     not done here, so these costs are an upper bound for this grouping.
#   * QWC is the cheapest grouping, not the best. General commuting sets group
#     more tightly but need entangling basis rotations to measure.
#   * The identity term is split off as a constant. It carries the full
#     nuclear-repulsion-plus-core energy, costs no shots and has zero
#     variance, which flatters the shot count relative to a naive scheme that
#     measures it.

IDENTITY_LABEL = "identity_offset"


def split_identity(hamiltonian):
    """Separate the identity term from the measurable Pauli terms.

    Returns `(offset, coefficients, observables)`. PennyLane refuses to take
    an expectation value of a wireless identity, and measuring it would waste
    shots on a constant, so it is carried as a number.
    """

    coefficients, observables = hamiltonian.terms()

    offset = 0.0
    pauli_coefficients = []
    pauli_observables = []

    for coefficient, observable in zip(coefficients, observables):

        if len(observable.wires) == 0:
            offset += float(coefficient)
        else:
            pauli_coefficients.append(float(coefficient))
            pauli_observables.append(observable)

    return offset, pauli_coefficients, pauli_observables


def qwc_groups(coefficients, observables):
    """Partition Pauli terms into qubit-wise commuting groups."""

    grouped_observables, grouped_coefficients = qml.pauli.group_observables(
        observables, coefficients, grouping_type="qwc", method="rlf"
    )

    return grouped_observables, grouped_coefficients


def group_report(grouped_observables, grouped_coefficients, qubits) -> list:
    """Per-group description for the experiment artifact."""

    report = []

    for index, (group, group_coefficients) in enumerate(
        zip(grouped_observables, grouped_coefficients)
    ):

        words = []

        for observable in group:
            try:
                words.append(qml.pauli.pauli_word_to_string(
                    observable, wire_map={wire: wire for wire in range(qubits)}
                ))
            except Exception:  # noqa: BLE001
                words.append(str(observable))

        report.append({
            "group": index,
            "terms": len(group),
            "pauli_words": words,
            "coefficients": [float(value) for value in group_coefficients],
            "absolute_coefficient_sum": float(
                sum(abs(float(value)) for value in group_coefficients)
            ),
        })

    return report


def group_variances(grouped_observables, grouped_coefficients, state, qubits):
    """Exact variance of each group's estimator, under shared samples.

    For group g the measured random variable is O_g = sum_i c_i P_i and its
    single-shot variance is <O_g^2> - <O_g>^2. The standard error of the
    group's mean over n shots is sqrt(that / n).
    """

    state = np.asarray(state).reshape(-1)

    variances = []

    for group, coefficients in zip(grouped_observables, grouped_coefficients):

        matrix = sum(
            float(coefficient) * qml.matrix(observable,
                                            wire_order=range(qubits))
            for coefficient, observable in zip(coefficients, group)
        )

        first = float(np.real(np.conj(state) @ matrix @ state))
        second = float(np.real(np.conj(state) @ (matrix @ matrix) @ state))

        variances.append(second - first ** 2)

    return variances


def predicted_standard_error(variances, shots_per_group) -> float:
    """Analytic standard error of the grouped energy estimator.

    Groups are measured independently, so their variances add:
        Var(E) = sum_g Var(O_g) / n_g
    """

    if shots_per_group is None:
        return 0.0

    return float(np.sqrt(sum(
        variance / shots_per_group for variance in variances
    )))


class ShotEnergyEstimator:
    """Grouped, shot-based energy estimator with full cost accounting.

    Evaluations are batched: every parameter point needed (for a cost value or
    for a whole parameter-shift gradient) is turned into tapes and executed in
    one call. On this hardware that is 3-4x faster than evaluating points one
    at a time, and it does not change any result.

    `shots_per_group=None` makes the estimator exact, which is how QEXP-0004
    check 3 verifies that the shot machinery reduces to QEXP-0003's numbers.
    """

    def __init__(
        self,
        hamiltonian,
        apply_ansatz,
        qubits: int,
        device,
        shots_per_group,
    ):
        self.qubits = qubits
        self.device = device
        self.apply_ansatz = apply_ansatz
        self.shots_per_group = shots_per_group

        self.offset, coefficients, observables = split_identity(hamiltonian)

        self.grouped_observables, self.grouped_coefficients = qwc_groups(
            coefficients, observables
        )

        self.groups = len(self.grouped_observables)

        self.shots_per_evaluation = (
            None if shots_per_group is None
            else shots_per_group * self.groups
        )

        self.evaluations = 0
        self.total_shots = 0

    def _tapes(self, points):

        tapes = []

        for point in points:

            script = qml.tape.make_qscript(self.apply_ansatz)(
                pnp.array(np.asarray(point, dtype=float), requires_grad=False)
            )

            for group in self.grouped_observables:
                tapes.append(qml.tape.QuantumScript(
                    script.operations,
                    [qml.expval(observable) for observable in group],
                    shots=self.shots_per_group,
                ))

        return tapes

    def energies(self, points) -> list:
        """Energies at several gate-parameter points, in one batch."""

        points = [np.asarray(point, dtype=float) for point in points]

        results = qml.execute(self._tapes(points), self.device)

        self.evaluations += len(points)

        if self.shots_per_evaluation is not None:
            self.total_shots += self.shots_per_evaluation * len(points)

        energies = []
        cursor = 0

        for _ in points:

            total = self.offset

            for coefficients in self.grouped_coefficients:

                values = np.array(
                    results[cursor], dtype=float
                ).reshape(-1)

                total += float(np.dot(
                    np.array(coefficients, dtype=float), values
                ))

                cursor += 1

            energies.append(total)

        return energies

    def energy(self, point) -> float:
        return self.energies([point])[0]

    def report(self) -> dict:
        return {
            "identity_offset": self.offset,
            "measurement_groups": self.groups,
            "group_sizes": [
                len(group) for group in self.grouped_observables
            ],
            "shots_per_group": self.shots_per_group,
            "shots_per_energy_evaluation": self.shots_per_evaluation,
            "energy_evaluations": self.evaluations,
            "total_shots": self.total_shots,
        }
