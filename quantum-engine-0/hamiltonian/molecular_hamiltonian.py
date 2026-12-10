"""Molecular qubit Hamiltonians under a chosen fermion-to-qubit mapping.

OTODUS QUANTARA - quantum-engine-0

Thin layer over `chemistry/exact_reference.py` that adds mapping choice and
structural reporting. The geometry still arrives as a `MolecularGeometry` with
an enforced Angstrom unit, so the Bohr/Angstrom trap documented in QEXP-0001
remains closed on this path too.

Limitation: the integrals come from PennyLane's differentiable Hartree-Fock
(`method="dhf"`). Every Hamiltonian built here therefore shares one
electronic-structure implementation. Agreement between mappings validates the
mapping layer, not the integrals underneath it.
"""

from pathlib import Path
import sys

import numpy as np
import pennylane as qml

ENGINE_ROOT = Path(__file__).resolve().parents[1]

if str(ENGINE_ROOT / "chemistry") not in sys.path:
    sys.path.insert(0, str(ENGINE_ROOT / "chemistry"))

from molecular_geometry import MolecularGeometry  # noqa: E402

from qubit_mapping import (  # noqa: E402
    MAPPINGS,
    operator_fingerprint,
)


DEFAULT_BASIS = "sto-3g"
DEFAULT_METHOD = "dhf"


def build_mapped_hamiltonian(
    geometry: MolecularGeometry,
    mapping: str,
    basis: str = DEFAULT_BASIS,
    method: str = DEFAULT_METHOD,
):
    """Build the qubit Hamiltonian for a geometry under one mapping.

    Returns `(hamiltonian, qubits)`. The unit guard fires before any integral
    is computed.
    """

    if mapping not in MAPPINGS:
        raise ValueError(f"Unknown mapping {mapping!r}.")

    coordinates_bohr = geometry.to_bohr()

    hamiltonian, qubits = qml.qchem.molecular_hamiltonian(
        list(geometry.symbols),
        coordinates_bohr,
        charge=geometry.charge,
        mult=geometry.multiplicity,
        basis=basis,
        method=method,
        mapping=MAPPINGS[mapping]["hamiltonian_key"],
    )

    return hamiltonian, qubits


def hamiltonian_record(
    geometry: MolecularGeometry,
    mapping: str,
    basis: str = DEFAULT_BASIS,
    method: str = DEFAULT_METHOD,
) -> dict:
    """Hamiltonian plus its structural fingerprint, as a JSON-ready record."""

    hamiltonian, qubits = build_mapped_hamiltonian(
        geometry, mapping, basis=basis, method=method
    )

    record = operator_fingerprint(hamiltonian, qubits)

    record["mapping"] = mapping
    record["mapping_display"] = MAPPINGS[mapping]["display"]
    record["basis"] = basis
    record["method"] = method

    return hamiltonian, qubits, record


def dense_matrix(hamiltonian, qubits):
    """Dense matrix on an explicit wire order.

    Memory is 2**qubits squared complex128: 4 KB at 4 qubits, 0.25 GB at 12,
    4.0 GB at 14. Use the sparse path beyond ~10 qubits.
    """

    return qml.matrix(hamiltonian, wire_order=range(qubits))


def sparse_matrix(hamiltonian, qubits):
    """CSR sparse matrix on an explicit wire order.

    Note for anyone profiling this: PennyLane 0.45.1's `sparse_matrix()`
    reserves a constant ~1 GiB block regardless of system size (measured
    identical at 1, 2, 4 and 8 qubits in QEXP-0001). The reservation is not
    resident, so `tracemalloc` peaks from this call are misleading; use RSS.
    """

    return hamiltonian.sparse_matrix(wire_order=range(qubits)).astype(
        np.complex128
    )


def corrupt_coefficient(hamiltonian, index: int, delta: float):
    """Return a copy of a Hamiltonian with one coefficient shifted.

    Used only as a negative control: a validation suite that cannot detect a
    deliberately corrupted operator is not actually validating anything.
    """

    coefficients, operators = hamiltonian.terms()

    if not 0 <= index < len(coefficients):
        raise IndexError(
            f"Coefficient index {index} out of range for "
            f"{len(coefficients)} terms."
        )

    perturbed = [float(np.real(value)) for value in coefficients]
    perturbed[index] += delta

    return qml.Hamiltonian(perturbed, list(operators))


if __name__ == "__main__":

    from molecular_geometry import h2_geometry

    print("OTODUS QUANTARA - quantum-engine-0")
    print("Mapped molecular Hamiltonians")
    print("=" * 62)

    geometry = h2_geometry()

    for mapping in MAPPINGS:

        _, _, record = hamiltonian_record(geometry, mapping)

        print(
            f"{record['mapping_display']:16s} "
            f"qubits={record['qubits']} "
            f"terms={record['term_count']:3d} "
            f"max_weight={record['max_pauli_weight']} "
            f"mean_weight={record['mean_pauli_weight']:.2f}"
        )
