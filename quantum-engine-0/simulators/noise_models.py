"""Synthetic noise channels for density-matrix simulation.

OTODUS QUANTARA - quantum-engine-0

**This is a SIMULATED, synthetic noise model with illustrative error rates.
It is not a calibrated model of any real device.** The rates are round numbers
chosen to span a range, not measured from hardware. Nothing here supports a
claim about how any particular processor would perform, and no
quantum-advantage claim follows from any result built on it.

What is modelled
----------------

1. **Gate depolarising noise.** After every hardware gate, each wire the gate
   touches receives a single-qubit depolarising channel,

       rho -> (1 - p) rho + (p/3) (X rho X + Y rho Y + Z rho Z)

   with probability `p1` for one-qubit gates and `p2` for two-qubit gates.
   The convention here is p2 = 10 * p1, which is the usual order-of-magnitude
   relationship on superconducting hardware.

   *Limit.* A real two-qubit depolarising channel acts on the joint 4x4
   Hilbert space and has 15 non-identity Kraus terms. Applying an independent
   single-qubit channel to each wire is a product approximation to it: it
   reproduces the marginal depolarisation but generates no correlated
   two-qubit error. PennyLane's `DepolarizingChannel` is single-qubit only,
   and this is the standard substitute.

2. **Readout bit-flip error.** Each qubit's measured bit is flipped with
   probability `r`, independently, *after* the measurement-basis rotation.
   This is a classical channel on outcomes, represented exactly by a
   confusion matrix that is a tensor product of per-qubit 2x2 blocks.

   *Limit.* Real readout error is asymmetric (P(1|0) != P(0|1)) and
   correlated between qubits. This model is symmetric and independent, which
   is why confusion-matrix inversion can undo it exactly here and only
   partially on hardware.

3. **Amplitude damping (optional).** Energy relaxation toward |0>,

       rho -> E0 rho E0^dag + E1 rho E1^dag

   with the usual Kraus pair parametrised by `gamma`. Off by default.

   *Limit.* A fixed per-gate `gamma` is not a T1 time: it does not scale with
   gate duration, and there is no dephasing (T2) partner channel.

Not modelled at all
-------------------

Crosstalk, leakage out of the computational subspace, coherent (systematic)
over- and under-rotation, drift, non-Markovian memory, connectivity limits,
and compilation into any real native gate set. Decoherence does not average
away with more shots, which is the whole point of QEXP-0005, but these
*omitted* error sources would each add bias of their own.
"""

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Optional, Tuple

import numpy as np
import pennylane as qml


MIXED_DEVICE = "default.mixed"

# Two-qubit gate error is taken to be ten times the one-qubit rate.
P2_OVER_P1 = 10.0


@dataclass(frozen=True)
class NoiseSetting:
    """One point on the noise grid.

    `p2` is the two-qubit depolarising probability; `p1` defaults to p2 / 10.
    `readout` is the symmetric bit-flip probability r. `damping` is the
    optional per-gate amplitude-damping gamma.
    """

    label: str
    p2: float = 0.0
    readout: float = 0.0
    damping: float = 0.0
    p1: Optional[float] = None

    @property
    def one_qubit_probability(self) -> float:
        return self.p2 / P2_OVER_P1 if self.p1 is None else self.p1

    @property
    def noiseless(self) -> bool:
        return (
            self.p2 == 0.0
            and self.readout == 0.0
            and self.damping == 0.0
            and self.one_qubit_probability == 0.0
        )

    def to_dict(self) -> dict:
        return {
            "label": self.label,
            "p1": self.one_qubit_probability,
            "p2": self.p2,
            "readout": self.readout,
            "damping": self.damping,
            "noiseless": self.noiseless,
        }


NOISELESS = NoiseSetting(label="noiseless")


# ---------------------------------------------------------------------------
# Hardware gate decomposition
# ---------------------------------------------------------------------------


def hardware_operations(apply_ansatz, gate_parameters, qubits: int) -> list:
    """Decompose the ansatz into one- and two-qubit gates.

    Noise is charged per *hardware* gate, so the circuit has to be flattened
    first. Applying a channel after an undecomposed four-wire
    `DoubleExcitation` would charge one gate's worth of error for what is
    really thirty two-qubit gates, understating the noise by more than an
    order of magnitude.

    State preparation (`BasisState`) is left intact and carries no error: it
    stands for a reset, not a gate.
    """

    script = qml.tape.make_qscript(apply_ansatz)(gate_parameters)

    flat = qml.transforms.decompose(
        script,
        stopping_condition=lambda op: (
            len(op.wires) <= 2 or isinstance(op, qml.BasisState)
        ),
    )[0][0]

    return list(flat.operations)


def fold_operations(operations: list, scale_factor: int) -> list:
    """Local gate folding for zero-noise extrapolation.

    Each unitary G is replaced by G (G^dag G)^((s-1)/2), which is the identity
    mathematically but runs (s) times as many gates and therefore accumulates
    (s) times the gate noise. `scale_factor` must be a positive odd integer.

    State preparation is not folded: inverting a `BasisState` is not defined,
    and reset error is not what is being scaled.

    *Limit.* Folding scales gate noise only. Readout error is applied once per
    circuit regardless of depth, so ZNE cannot extrapolate it away - a point
    experiment D tests rather than assumes.
    """

    if scale_factor < 1 or scale_factor % 2 == 0:
        raise ValueError(
            f"scale_factor must be a positive odd integer, got {scale_factor}."
        )

    folded = []

    for op in operations:

        folded.append(op)

        if isinstance(op, qml.BasisState) or scale_factor == 1:
            continue

        for _ in range((scale_factor - 1) // 2):
            folded.append(qml.adjoint(op))
            folded.append(op)

    return folded


def noisy_operations(operations: list, setting: NoiseSetting) -> list:
    """Insert the gate-noise channels after each hardware gate."""

    if setting.noiseless:
        return list(operations)

    p1 = setting.one_qubit_probability
    out = []

    for op in operations:

        out.append(op)

        if isinstance(op, qml.BasisState):
            continue

        probability = p1 if len(op.wires) == 1 else setting.p2

        for wire in op.wires:

            if probability:
                out.append(qml.DepolarizingChannel(probability, wires=wire))

            if setting.damping:
                out.append(qml.AmplitudeDamping(setting.damping, wires=wire))

    return out


def density_matrix_tape(
    apply_ansatz,
    gate_parameters,
    qubits: int,
    setting: NoiseSetting,
    scale_factor: int = 1,
):
    """One tape returning the full noisy density matrix.

    The density matrix depends on the parameters and the noise, not on which
    Pauli group is being measured, so one tape per parameter point is enough:
    every measurement group's outcome distribution is derived from it
    afterwards. That is exact, not an approximation, and it is the difference
    between a two-hour sweep and a fifteen-hour one.
    """

    operations = fold_operations(
        hardware_operations(apply_ansatz, gate_parameters, qubits),
        scale_factor,
    )

    return qml.tape.QuantumScript(
        noisy_operations(operations, setting),
        [qml.density_matrix(wires=range(qubits))],
        shots=None,
    )


def mixed_device(qubits: int, name: str = MIXED_DEVICE):
    """The density-matrix device. Shots are never attached to it.

    Sampling happens in `vqe/noisy_estimation.py` from the derived outcome
    distributions, with its own seeded generator, so that a run is
    reproducible independently of device-internal RNG state.
    """

    return qml.device(name, wires=qubits)


# ---------------------------------------------------------------------------
# Readout error and its mitigation
# ---------------------------------------------------------------------------


@lru_cache(maxsize=32)
def confusion_matrix(qubits: int, readout: float) -> np.ndarray:
    """The 2^n x 2^n readout confusion matrix A, with A[measured, true].

    Per qubit the block is [[1-r, r], [r, 1-r]]; independent qubits make the
    full matrix their Kronecker product. Built explicitly rather than applied
    as a formula so that experiment D's mitigation is literally a matrix
    inversion.
    """

    single = np.array(
        [[1.0 - readout, readout], [readout, 1.0 - readout]], dtype=float
    )

    full = np.array([[1.0]])

    for _ in range(qubits):
        full = np.kron(full, single)

    return full


@lru_cache(maxsize=32)
def inverse_confusion_matrix(qubits: int, readout: float) -> np.ndarray:
    """A^-1, used to undo readout error on a measured distribution.

    Singular at r = 0.5, where a measurement carries no information at all.
    """

    if abs(readout - 0.5) < 1e-12:
        raise ValueError(
            "Readout error of 0.5 destroys all information; A is singular."
        )

    return np.linalg.inv(confusion_matrix(qubits, readout))


def apply_readout_error(distribution: np.ndarray, qubits: int,
                        readout: float) -> np.ndarray:
    """Push a true outcome distribution through the readout channel."""

    if not readout:
        return np.asarray(distribution, dtype=float)

    return confusion_matrix(qubits, readout) @ np.asarray(
        distribution, dtype=float
    )


def mitigate_readout_error(distribution: np.ndarray, qubits: int,
                           readout: float,
                           renormalise: bool = True) -> np.ndarray:
    """Undo readout error by inverting the confusion matrix.

    Exact in the infinite-shot limit, because the channel is exactly the
    linear map being inverted. On sampled data it is unbiased but amplifies
    variance, and it can return negative "probabilities" - A^-1 is not a
    stochastic matrix. `renormalise` clips and rescales so the result is a
    distribution again, which reintroduces a small bias; the unclipped vector
    is what the exactness check uses.
    """

    if not readout:
        return np.asarray(distribution, dtype=float)

    corrected = inverse_confusion_matrix(qubits, readout) @ np.asarray(
        distribution, dtype=float
    )

    if not renormalise:
        return corrected

    clipped = np.clip(corrected, 0.0, None)
    total = clipped.sum()

    return clipped / total if total > 0 else corrected


# ---------------------------------------------------------------------------
# Zero-noise extrapolation
# ---------------------------------------------------------------------------


def richardson_extrapolate(scale_factors, energies) -> float:
    """Extrapolate to zero noise by exact polynomial interpolation at 0.

    With k scale factors this fits the unique degree-(k-1) polynomial through
    them and evaluates it at s = 0. For scale factors (1, 3, 5) that is
    Richardson extrapolation with weights (1.875, -1.25, 0.375).

    *Limit.* It assumes the energy is polynomial in the noise scale. For large
    error rates the dependence saturates toward the maximally mixed value
    instead, and the extrapolation then overshoots - which experiment D
    measures rather than asserts.
    """

    scale_factors = np.asarray(scale_factors, dtype=float)
    energies = np.asarray(energies, dtype=float)

    if scale_factors.size != energies.size:
        raise ValueError("scale_factors and energies must be the same length.")

    weights = np.array([
        np.prod([
            -other / (factor - other)
            for index, other in enumerate(scale_factors)
            if index != position
        ])
        for position, factor in enumerate(scale_factors)
    ])

    return float(weights @ energies)


def richardson_weights(scale_factors) -> np.ndarray:
    """The extrapolation weights, exposed so the report can quote them."""

    scale_factors = np.asarray(scale_factors, dtype=float)

    return np.array([
        np.prod([
            -other / (factor - other)
            for index, other in enumerate(scale_factors)
            if index != position
        ])
        for position, factor in enumerate(scale_factors)
    ])


# ---------------------------------------------------------------------------
# Density-matrix sanity checks
# ---------------------------------------------------------------------------


def density_matrix_health(rho, tolerance: float = 1e-10) -> dict:
    """Hermiticity, unit trace and positivity of a density matrix.

    Check 2 of QEXP-0005. A channel that is not trace-preserving, or an
    implementation error in the folding, shows up here before it reaches an
    energy.
    """

    rho = np.asarray(rho)

    trace = complex(np.trace(rho))
    hermiticity = float(np.max(np.abs(rho - rho.conj().T)))
    eigenvalues = np.linalg.eigvalsh((rho + rho.conj().T) / 2)

    return {
        "trace_real": float(trace.real),
        "trace_imaginary": float(trace.imag),
        "trace_error": float(abs(trace - 1.0)),
        "hermiticity_error": hermiticity,
        "minimum_eigenvalue": float(np.min(eigenvalues)),
        "trace_preserving": bool(abs(trace - 1.0) < tolerance),
        "hermitian": bool(hermiticity < tolerance),
        "positive_semidefinite": bool(np.min(eigenvalues) > -tolerance),
        "healthy": bool(
            abs(trace - 1.0) < tolerance
            and hermiticity < tolerance
            and np.min(eigenvalues) > -tolerance
        ),
    }


def describe(setting: NoiseSetting, qubits: int) -> dict:
    """JSON-serialisable description for the experiment artifacts."""

    return {
        **setting.to_dict(),
        "device": MIXED_DEVICE,
        "qubits": qubits,
        "two_qubit_depolarising": "single-qubit channel on each wire",
        "readout_model": "symmetric independent bit flip",
        "calibrated_to_hardware": False,
        "synthetic": True,
    }


if __name__ == "__main__":

    print("OTODUS QUANTARA - quantum-engine-0")
    print("Synthetic noise models")
    print("=" * 56)
    print("SIMULATED noise with illustrative rates. Not a device model.")
    print()

    for readout in (0.0, 0.01, 0.05):
        matrix = confusion_matrix(2, readout)
        print(f"r = {readout}: confusion matrix diagonal "
              f"{np.round(np.diag(matrix), 5)}")

    print()
    print("Richardson weights for scale factors (1, 3, 5): "
          f"{np.round(richardson_weights((1, 3, 5)), 6)}")


# ---------------------------------------------------------------------------
# Fast density-matrix evolution
# ---------------------------------------------------------------------------
#
# `default.mixed` is the reference implementation and every check and test in
# QEXP-0005 is validated against it. It is also, measured on this machine,
# about 300 ms per energy evaluation for a 65-gate circuit, almost all of it
# PennyLane's per-operation Python overhead rather than arithmetic on a 16x16
# matrix. At that rate the briefed sweep is roughly 12.6 hours.
#
# The functions below apply exactly the same channel algebra directly in
# numpy. Nothing about the model changes: the gates are the same decomposed
# hardware gates, the channels are the same Kraus maps, and the agreement
# with `default.mixed` is checked to ~1e-15 on every noise setting used, both
# as a recorded experiment check and as a test. The only difference is speed.


_PAULI_X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
_PAULI_Y = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=complex)
_PAULI_Z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)


def _apply_kraus(rho, kraus, wires, qubits: int):
    """Sum_k K_k rho K_k^dag, with each K_k acting on `wires`."""

    out = np.zeros_like(rho)

    for operator in kraus:
        out += _apply_operator(rho, operator, wires, qubits, conjugate=False)

    return out


def _apply_operator(rho, operator, wires, qubits: int, conjugate=False):
    """U rho U^dag for one operator acting on `wires`.

    rho is held as a (2,) * (2 * qubits) tensor: the first `qubits` indices
    are row indices, the last `qubits` are column indices. An operator acts
    on the row indices directly and on the column indices conjugated.
    """

    count = len(wires)
    tensor = operator.reshape((2,) * (2 * count))

    row_axes = list(wires)
    out = np.tensordot(tensor, rho, axes=(list(range(count, 2 * count)),
                                          row_axes))
    out = np.moveaxis(out, list(range(count)), row_axes)

    column_axes = [qubits + wire for wire in wires]
    out = np.tensordot(out, tensor.conj(),
                       axes=(column_axes, list(range(count, 2 * count))))
    out = np.moveaxis(out, list(range(-count, 0)), column_axes)

    return out


def simulate_density_matrix(operations: list, qubits: int) -> np.ndarray:
    """Evolve |0...0> through `operations` and return the density matrix.

    Handles the operation set that `noisy_operations` can produce: a
    `BasisState` preparation, arbitrary one- and two-qubit unitaries (and
    their adjoints, from gate folding), `DepolarizingChannel` and
    `AmplitudeDamping`.
    """

    shape = (2,) * (2 * qubits)

    rho = np.zeros((2 ** qubits, 2 ** qubits), dtype=complex)
    rho[0, 0] = 1.0
    rho = rho.reshape(shape)

    for operation in operations:

        wires = [int(wire) for wire in operation.wires]

        if isinstance(operation, qml.BasisState):

            index = 0
            for bit in np.asarray(operation.parameters[0], dtype=int).ravel():
                index = (index << 1) | int(bit)

            rho = np.zeros((2 ** qubits, 2 ** qubits), dtype=complex)
            rho[index, index] = 1.0
            rho = rho.reshape(shape)
            continue

        if isinstance(operation, qml.DepolarizingChannel):

            probability = float(operation.parameters[0])
            wire = wires[0]

            kept = (1.0 - probability) * rho
            scatter = probability / 3.0

            for pauli in (_PAULI_X, _PAULI_Y, _PAULI_Z):
                kept = kept + scatter * _apply_operator(
                    rho, pauli, [wire], qubits
                )

            rho = kept
            continue

        if isinstance(operation, qml.AmplitudeDamping):

            gamma = float(operation.parameters[0])
            keep = np.array([[1.0, 0.0], [0.0, np.sqrt(1.0 - gamma)]],
                            dtype=complex)
            decay = np.array([[0.0, np.sqrt(gamma)], [0.0, 0.0]],
                             dtype=complex)

            rho = _apply_kraus(rho, (keep, decay), wires, qubits)
            continue

        matrix = np.asarray(qml.matrix(operation, wire_order=wires),
                            dtype=complex)

        rho = _apply_operator(rho, matrix, wires, qubits)

    return rho.reshape((2 ** qubits, 2 ** qubits))


def fast_density_matrix(
    apply_ansatz,
    gate_parameters,
    qubits: int,
    setting: NoiseSetting,
    scale_factor: int = 1,
) -> np.ndarray:
    """The same state `density_matrix_tape` produces, computed in numpy."""

    operations = fold_operations(
        hardware_operations(apply_ansatz, gate_parameters, qubits),
        scale_factor,
    )

    return simulate_density_matrix(
        noisy_operations(operations, setting), qubits
    )
