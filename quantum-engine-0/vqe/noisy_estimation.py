"""Energy estimation under a synthetic hardware noise model.

OTODUS QUANTARA - quantum-engine-0

**The noise is SIMULATED and synthetic, with illustrative rates. It is not a
calibrated model of any device, and no hardware-performance or
quantum-advantage claim follows from anything computed here.**

Why this exists alongside `energy_estimation.ShotEnergyEstimator`
----------------------------------------------------------------

QEXP-0004's estimator measures `qml.expval` of each Pauli group on a pure
statevector device. Two things change once there is hardware noise:

  * the state is mixed, so it needs a density-matrix device, and
  * readout error acts on *measured bits*, which means it has to be applied
    after the measurement-basis rotation, not before it. Putting a `BitFlip`
    channel inside the ansatz would apply it in the wrong frame and model
    something else entirely.

So this estimator measures outcome *distributions* rather than expectation
values: for each qubit-wise-commuting group it rotates into the group's
measurement basis, reads the computational-basis distribution, pushes it
through the readout confusion matrix, samples it, and recovers every Pauli
expectation in the group from the sampled bitstring frequencies. That is what
a device does, and it is what makes confusion-matrix inversion expressible.

The grouping itself is *reused*, not reimplemented: `split_identity` and
`qwc_groups` come from `energy_estimation`, so the measurement structure,
the identity handling and the group count are identical to QEXP-0004's.

The one performance decision
----------------------------

The density matrix depends on the parameters, not on which group is being
measured, so one tape per parameter point suffices and all five group
distributions are derived from that single rho. This is algebraically exact.
Measured on this machine it is 8x faster than executing one tape per group,
which is the difference between a two-hour sweep and a fifteen-hour one.
`test_qexp0005.py` checks the derived distributions against per-group
`default.mixed` execution.

Interface compatibility
-----------------------

`energy`, `energies`, `evaluations` and `total_shots` match
`ShotEnergyEstimator`, so `run_spsa`, `run_adam_parameter_shift` and
`parameter_shift_gradient` drive this estimator unchanged.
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

from energy_estimation import qwc_groups, split_identity  # noqa: E402

from noise_models import (  # noqa: E402
    NOISELESS,
    NoiseSetting,
    apply_readout_error,
    density_matrix_tape,
    density_matrix_health,
    mitigate_readout_error,
    mixed_device,
)


def group_rotation(group, qubits: int) -> np.ndarray:
    """The unitary that diagonalises every observable in a QWC group.

    Qubit-wise commutation is exactly the condition that one product of
    single-qubit Cliffords diagonalises all of them at once, so collecting
    the distinct diagonalising gates across the group is well defined.
    """

    seen = set()
    gates = []

    for observable in group:
        for gate in observable.diagonalizing_gates():
            key = (type(gate).__name__, tuple(gate.wires))
            if key not in seen:
                seen.add(key)
                gates.append(gate)

    if not gates:
        return np.eye(2 ** qubits, dtype=complex)

    return np.asarray(qml.matrix(
        qml.tape.QuantumScript(gates, []), wire_order=range(qubits)
    ))


def pauli_signs(group, qubits: int) -> np.ndarray:
    """Signs (+-1) that turn a basis-state distribution into <P>.

    After the group rotation every observable is a product of Z operators on
    its own support, so <P> = sum_b (-1)^(parity of b on supp(P)) p(b).
    Shape is (len(group), 2 ** qubits).
    """

    indices = np.arange(2 ** qubits)

    rows = []

    for observable in group:

        support = [int(wire) for wire in observable.wires]

        parity = np.zeros(2 ** qubits, dtype=int)

        for wire in support:
            # Wire 0 is the most significant bit in PennyLane's ordering.
            bit = (indices >> (qubits - 1 - wire)) & 1
            parity ^= bit

        rows.append(1.0 - 2.0 * parity)

    return np.array(rows, dtype=float)


class NoisyEnergyEstimator:
    """Grouped energy estimation on a noisy density-matrix simulator.

    Parameters
    ----------
    shots_per_group
        `None` makes the estimator analytic: the exact noisy expectation,
        with no sampling error. That is how experiment A separates the
        *systematic* bias from shot noise, and how check 1 recovers
        QEXP-0003/0004 energies at zero noise.
    mitigate_readout
        Invert the readout confusion matrix on each measured distribution.
        Exact in the analytic limit by construction; on sampled data it is
        unbiased but noisier.
    scale_factor
        Gate-folding factor for zero-noise extrapolation. 1 means unfolded.
    """

    def __init__(
        self,
        hamiltonian,
        apply_ansatz,
        qubits: int,
        setting: NoiseSetting = NOISELESS,
        shots_per_group=None,
        device=None,
        seed: int = 0,
        mitigate_readout: bool = False,
        scale_factor: int = 1,
    ):
        self.hamiltonian = hamiltonian
        self.apply_ansatz = apply_ansatz
        self.qubits = qubits
        self.setting = setting
        self.shots_per_group = shots_per_group
        self.device = device if device is not None else mixed_device(qubits)
        self.mitigate_readout = mitigate_readout
        self.scale_factor = scale_factor
        self.seed = seed

        self.offset, coefficients, observables = split_identity(hamiltonian)

        self.grouped_observables, self.grouped_coefficients = qwc_groups(
            coefficients, observables
        )

        self.groups = len(self.grouped_observables)

        self.shots_per_evaluation = (
            None if shots_per_group is None
            else shots_per_group * self.groups
        )

        self._rotations = [
            group_rotation(group, qubits) for group in self.grouped_observables
        ]
        self._signs = [
            pauli_signs(group, qubits) for group in self.grouped_observables
        ]

        self.generator = np.random.default_rng(seed)

        self.evaluations = 0
        self.total_shots = 0
        self.negative_probability_events = 0

    # -- density matrix -----------------------------------------------------

    def density_matrix(self, gate_parameters) -> np.ndarray:
        """The noisy density matrix at one parameter point. One tape."""

        tape = density_matrix_tape(
            self.apply_ansatz, gate_parameters, self.qubits,
            self.setting, self.scale_factor,
        )

        return np.asarray(qml.execute([tape], self.device)[0])

    def health(self, gate_parameters, tolerance: float = 1e-10) -> dict:
        """Hermiticity / trace / positivity of the state at one point."""

        return density_matrix_health(
            self.density_matrix(gate_parameters), tolerance
        )

    # -- distributions ------------------------------------------------------

    def group_distributions(self, rho) -> list:
        """True outcome distribution per group, before readout error."""

        return [
            np.clip(np.real(np.diag(rotation @ rho @ rotation.conj().T)),
                    0.0, None)
            for rotation in self._rotations
        ]

    def measured_distributions(self, rho) -> list:
        """Distributions as read out: readout error, then sampling."""

        measured = []

        for distribution in self.group_distributions(rho):

            noisy = apply_readout_error(
                distribution, self.qubits, self.setting.readout
            )

            total = noisy.sum()

            if total > 0:
                noisy = noisy / total

            if self.shots_per_group is not None:
                counts = self.generator.multinomial(
                    self.shots_per_group, noisy
                )
                noisy = counts / self.shots_per_group

            if self.mitigate_readout and self.setting.readout:
                raw = mitigate_readout_error(
                    noisy, self.qubits, self.setting.readout,
                    renormalise=False,
                )
                if np.min(raw) < 0.0:
                    self.negative_probability_events += 1
                noisy = mitigate_readout_error(
                    noisy, self.qubits, self.setting.readout,
                    renormalise=self.shots_per_group is not None,
                )

            measured.append(noisy)

        return measured

    # -- energies -----------------------------------------------------------

    def energy_from_density_matrix(self, rho) -> float:
        """Energy from an already-computed density matrix."""

        total = self.offset

        distributions = self.measured_distributions(rho)

        for signs, coefficients, distribution in zip(
            self._signs, self.grouped_coefficients, distributions
        ):
            total += float(np.asarray(coefficients) @ (signs @ distribution))

        self.evaluations += 1

        if self.shots_per_evaluation is not None:
            self.total_shots += self.shots_per_evaluation

        return float(total)

    def energy(self, gate_parameters) -> float:
        return self.energy_from_density_matrix(
            self.density_matrix(gate_parameters)
        )

    def energies(self, points) -> list:
        """One energy per parameter point.

        Executed one tape at a time: measured on this machine, batching
        density-matrix tapes through `qml.execute` is marginally *slower*
        than sequential execution, unlike the statevector path in QEXP-0004.
        """

        return [self.energy(point) for point in points]

    # -- reporting ----------------------------------------------------------

    def report(self) -> dict:
        return {
            "device": getattr(self.device, "name", str(self.device)),
            "measurement_groups": self.groups,
            "group_sizes": [
                len(group) for group in self.grouped_observables
            ],
            "identity_offset": self.offset,
            "shots_per_group": self.shots_per_group,
            "shots_per_energy_evaluation": self.shots_per_evaluation,
            "analytic": self.shots_per_group is None,
            "mitigate_readout": self.mitigate_readout,
            "scale_factor": self.scale_factor,
            "evaluations": self.evaluations,
            "total_shots": self.total_shots,
            "negative_probability_events": (
                self.negative_probability_events
            ),
            "noise": self.setting.to_dict(),
        }


if __name__ == "__main__":

    print("OTODUS QUANTARA - quantum-engine-0")
    print("Noisy energy estimation")
    print("=" * 56)
    print("SIMULATED synthetic noise. Not a device model.")
