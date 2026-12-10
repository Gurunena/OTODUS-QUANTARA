"""Reference electronic-structure energies for small molecules.

OTODUS QUANTARA - quantum-engine-0

Provides the three numbers every later VQE experiment is judged against:

    E_HF    Hartree-Fock, the correlation-free single-determinant energy
    E0      exact diagonalisation of the qubit Hamiltonian
    E_corr  E0 - E_HF

In a minimal basis with few electrons, exact diagonalisation of the qubit
Hamiltonian *is* full configuration interaction over that basis -- they are the
same number, not two approximations of it.

KNOWN LIMITATION, recorded deliberately: both E_HF and E0 are produced by
PennyLane's own differentiable Hartree-Fock pipeline (method="dhf"). They are
internally consistent but NOT cross-validated against an independent code such
as PySCF, which is not installed in this environment. Agreement between the
numpy and scipy diagonalisations below is a linear-algebra check, not an
independent electronic-structure check.
"""

import numpy as np
import pennylane as qml

from scipy.sparse.linalg import eigsh

from molecular_geometry import MolecularGeometry, h2_geometry


DEFAULT_BASIS = "sto-3g"

# PennyLane's own differentiable HF solver: requires no external backend.
DEFAULT_METHOD = "dhf"

# Chemical accuracy, in Hartree.
CHEMICAL_ACCURACY = 1.6e-3


def build_hamiltonian(
    geometry: MolecularGeometry,
    basis: str = DEFAULT_BASIS,
    method: str = DEFAULT_METHOD,
    mapping: str = "jordan_wigner",
):
    """Build the qubit Hamiltonian for a geometry declared in Angstrom.

    The unit guard fires before anything is computed.
    """

    coordinates_bohr = geometry.to_bohr()

    hamiltonian, qubits = qml.qchem.molecular_hamiltonian(
        list(geometry.symbols),
        coordinates_bohr,
        charge=geometry.charge,
        mult=geometry.multiplicity,
        basis=basis,
        method=method,
        mapping=mapping,
    )

    return hamiltonian, qubits


def hartree_fock_energy(
    geometry: MolecularGeometry,
    basis: str = DEFAULT_BASIS,
) -> float:
    """Hartree-Fock energy from the same differentiable-HF pipeline."""

    coordinates_bohr = geometry.to_bohr()

    molecule = qml.qchem.Molecule(
        list(geometry.symbols),
        coordinates_bohr,
        charge=geometry.charge,
        mult=geometry.multiplicity,
        basis_name=basis,
    )

    return float(qml.qchem.hf_energy(molecule)())


def exact_ground_state_dense(hamiltonian, qubits):
    """Dense Hermitian diagonalisation with numpy.

    Returns (eigenvalues, ground_state_vector). Memory cost is
    2**qubits squared complex128, so this is for small systems only:
    0.25 GB at 12 qubits, 4.0 GB at 14.
    """

    matrix = qml.matrix(hamiltonian, wire_order=range(qubits))

    eigenvalues, eigenvectors = np.linalg.eigh(matrix)

    return eigenvalues, eigenvectors[:, 0]


def exact_ground_state_sparse(hamiltonian, qubits) -> float:
    """Lowest eigenvalue via scipy sparse Lanczos.

    An independent linear-algebra path to the same number: different
    representation (CSR rather than dense) and different algorithm (implicitly
    restarted Lanczos rather than LAPACK). Agreement rules out a mistake in
    either route.
    """

    sparse_matrix = hamiltonian.sparse_matrix(wire_order=range(qubits))

    eigenvalues = eigsh(
        sparse_matrix.astype(np.complex128),
        k=1,
        which="SA",
        return_eigenvectors=False,
    )

    return float(np.real(eigenvalues[0]))


def ground_state_sectors(ground_state, qubits, electrons):
    """Particle number, S_z and S^2 expectation values of a state vector.

    A variational energy is only meaningful if the state sits in the right
    sector. A circuit that leaks particle number can return an energy below
    the true ground state, which looks like success and is a bug.
    """

    observables = {
        "particle_number": qml.qchem.particle_number(qubits),
        "total_spin_z": qml.qchem.spinz(qubits),
        "total_spin_squared": qml.qchem.spin2(electrons, qubits),
    }

    results = {}

    for name, observable in observables.items():

        matrix = qml.matrix(observable, wire_order=range(qubits))

        value = float(
            np.real(ground_state.conj() @ matrix @ ground_state)
        )

        results[name] = value

    return results


def compute_reference(
    geometry: MolecularGeometry,
    basis: str = DEFAULT_BASIS,
    method: str = DEFAULT_METHOD,
) -> dict:
    """Full reference calculation for one geometry.

    Returns a JSON-serialisable record of every quantity QEXP-0001 validates.
    """

    geometry.require_angstrom()

    hamiltonian, qubits = build_hamiltonian(
        geometry, basis=basis, method=method
    )

    coefficients, operators = hamiltonian.terms()

    energy_hf = hartree_fock_energy(geometry, basis=basis)

    eigenvalues, ground_state = exact_ground_state_dense(hamiltonian, qubits)

    energy_dense = float(eigenvalues[0])
    energy_sparse = exact_ground_state_sparse(hamiltonian, qubits)

    electrons = geometry.n_electrons

    sectors = ground_state_sectors(ground_state, qubits, electrons)

    hartree_fock_occupation = qml.qchem.hf_state(electrons, qubits)

    return {
        "geometry": geometry.as_record(),
        "basis": basis,
        "method": method,
        "mapping": "jordan_wigner",
        "qubits": int(qubits),
        "hamiltonian_terms": int(len(coefficients)),
        "hf_reference_state": [int(bit) for bit in hartree_fock_occupation],
        "energy_hartree_fock": energy_hf,
        "energy_exact_dense_numpy": energy_dense,
        "energy_exact_sparse_scipy": energy_sparse,
        "dense_sparse_difference": abs(energy_dense - energy_sparse),
        "correlation_energy": energy_dense - energy_hf,
        "first_excitation_gap": float(eigenvalues[1] - eigenvalues[0]),
        "lowest_eigenvalues": [float(value) for value in eigenvalues[:4]],
        "sectors": sectors,
    }


def demonstrate_unit_trap_energy(
    value: float = 0.735,
    basis: str = DEFAULT_BASIS,
) -> float:
    """Compute the WRONG energy the unit guard prevents.

    Calls PennyLane directly, bypassing `MolecularGeometry`, passing the
    Angstrom number as if it were already Bohr. Exists only so the report and
    the test can quote the magnitude of the error being guarded against.
    Never use this in a real calculation.
    """

    coordinates = np.array(
        [[0.0, 0.0, 0.0], [0.0, 0.0, float(value)]],
        dtype=np.float64,
    )

    hamiltonian, qubits = qml.qchem.molecular_hamiltonian(
        ["H", "H"],
        coordinates,
        charge=0,
        mult=1,
        basis=basis,
        method=DEFAULT_METHOD,
    )

    matrix = qml.matrix(hamiltonian, wire_order=range(qubits))

    return float(np.linalg.eigvalsh(matrix)[0])


if __name__ == "__main__":

    reference = compute_reference(h2_geometry())

    print("OTODUS QUANTARA - quantum-engine-0")
    print("Exact reference energies")
    print("=" * 50)

    print("qubits            :", reference["qubits"])
    print("Hamiltonian terms :", reference["hamiltonian_terms"])
    print("HF reference state:", reference["hf_reference_state"])
    print()
    print("E_HF   = %+.10f Ha" % reference["energy_hartree_fock"])
    print("E0     = %+.10f Ha" % reference["energy_exact_dense_numpy"])
    print("E_corr = %+.10f Ha" % reference["correlation_energy"])
    print()
    print("sectors:", reference["sectors"])
