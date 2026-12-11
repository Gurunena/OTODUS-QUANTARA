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
