"""Fermion-to-qubit mappings and their structural fingerprints.

OTODUS QUANTARA - quantum-engine-0

Three mappings are supported. All three represent the same fermionic algebra,
so every physical observable must agree between them. What differs is the
*structure* of the resulting qubit operator: which Pauli strings appear, how
long they are, and what the Hartree-Fock state looks like as a bitstring.

Jordan-Wigner
-------------
Occupation of spin-orbital p is stored directly in qubit p:

    a+_p -> (X_p - i Y_p)/2  tensor  Z_0 ... Z_{p-1}

The trailing Z string enforces fermionic antisymmetry by tracking the parity of
all lower-indexed orbitals.

Purpose: the most interpretable mapping. Occupation is local, so the HF state
is literally the occupation bitstring and operators read like chemistry.
Limitation: the parity string makes Pauli weight grow as O(n) in the orbital
index, so operator weight scales poorly for large systems.

Parity
------
Qubit p stores the *cumulative* parity of orbitals 0..p rather than the
occupation of orbital p. Occupation becomes non-local while parity becomes
local -- the opposite trade from Jordan-Wigner.

Purpose: because total parity and spin parity are stored in known qubits, two
qubits become redundant and can be removed exactly. This is the natural route
to qubit reduction.
Limitation: occupation is no longer readable off a single qubit, and Pauli
weight is still O(n) in the worst case.

Bravyi-Kitaev
-------------
A binary-tree partial-sum structure stores a mixture of occupation and parity,
balancing the two so that both are accessible in O(log n) qubits.

Purpose: asymptotically the best Pauli weight of the three, O(log n) rather
than O(n), which matters for large molecules.
Limitation: the least interpretable. The HF state is not an obvious bitstring,
and the asymptotic advantage is invisible at small n -- for H2 on 4 qubits it
is measurably *worse* than Jordan-Wigner by mean Pauli weight, as QEXP-0002
records. Asymptotic arguments should not be quoted at this scale.

Scope note: nothing in this module says anything about quantum hardware or
quantum advantage. These are classical representations of a classical matrix.
"""

import numpy as np
import pennylane as qml


# Mapping name -> (molecular_hamiltonian key, hf_state basis key)
MAPPINGS = {
    "jordan_wigner": {
        "hamiltonian_key": "jordan_wigner",
        "hf_basis": "occupation_number",
        "display": "Jordan-Wigner",
    },
    "parity": {
        "hamiltonian_key": "parity",
        "hf_basis": "parity",
        "display": "Parity",
    },
    "bravyi_kitaev": {
        "hamiltonian_key": "bravyi_kitaev",
        "hf_basis": "bravyi_kitaev",
        "display": "Bravyi-Kitaev",
    },
}

MAPPING_NAMES = tuple(MAPPINGS)


def _check_mapping(mapping: str):
    if mapping not in MAPPINGS:
        raise ValueError(
            f"Unknown mapping {mapping!r}; expected one of {MAPPING_NAMES}."
        )


def map_fermionic_operator(fermionic_operator, mapping: str, qubits: int):
    """Transform a fermionic operator into a qubit operator.

    The same fermionic input through three different mappings must give three
    qubit operators with identical spectra. That is the invariance being
    tested.
    """

    _check_mapping(mapping)

    if mapping == "jordan_wigner":
        return qml.jordan_wigner(fermionic_operator)

    if mapping == "parity":
        return qml.parity_transform(fermionic_operator, qubits)

    return qml.bravyi_kitaev(fermionic_operator, qubits)


def hf_bitstring(mapping: str, electrons: int, spin_orbitals: int):
    """Hartree-Fock reference state as a bitstring in the mapping's basis.

    The fermionic HF determinant is the same state in every case; only its
    qubit encoding changes. For H2 with 2 electrons in 4 spin-orbitals:

        Jordan-Wigner  [1, 1, 0, 0]   occupation of each spin-orbital
        Parity         [1, 0, 0, 0]   cumulative parity
        Bravyi-Kitaev  [1, 0, 0, 0]   tree partial sums

    Using the wrong bitstring for a mapping prepares a different physical
    state, which is a silent error of exactly the kind this engine guards
    against.
    """

    _check_mapping(mapping)

    bits = qml.qchem.hf_state(
        electrons,
        spin_orbitals,
        basis=MAPPINGS[mapping]["hf_basis"],
    )

    return [int(bit) for bit in bits]


def basis_state_vector(bitstring):
    """Dense statevector for a computational-basis bitstring."""

    qubits = len(bitstring)

    index = int("".join(str(int(bit)) for bit in bitstring), 2)

    vector = np.zeros(2 ** qubits, dtype=complex)
    vector[index] = 1.0

    return vector


# ----------------------------------------------------------------------
# Structural fingerprints
# ----------------------------------------------------------------------

def pauli_words(operator, qubits: int):
    """Render each term of a qubit operator as a Pauli word such as 'XZXI'.

    Identity factors become 'I'. Used to compare operator structure between
    mappings, which is the part that is *expected* to differ.
    """

    _, operators = operator.terms()

    words = []

    for term in operators:

        factors = (
            term.operands if hasattr(term, "operands") else [term]
        )

        word = ["I"] * qubits

        for factor in factors:

            if factor.name == "Identity":
                continue

            # PauliX -> 'X', PauliY -> 'Y', PauliZ -> 'Z'
            word[factor.wires[0]] = factor.name[-1]

        words.append("".join(word))

    return words


def pauli_weight(word: str) -> int:
    """Number of non-identity factors in a Pauli word."""

    return sum(1 for character in word if character != "I")


def operator_fingerprint(operator, qubits: int) -> dict:
    """Structural summary of a qubit operator.

    Everything here may legitimately differ between mappings. Energies may not.
    """

    coefficients, _ = operator.terms()

    words = pauli_words(operator, qubits)
    weights = [pauli_weight(word) for word in words]

    weight_histogram = {}

    for weight in weights:
        weight_histogram[weight] = weight_histogram.get(weight, 0) + 1

    return {
        "qubits": int(qubits),
        "term_count": len(words),
        "max_pauli_weight": int(max(weights)),
        "mean_pauli_weight": float(np.mean(weights)),
        "weight_histogram": {
            str(key): value for key, value in sorted(weight_histogram.items())
        },
        "pauli_words": sorted(words),
        "coefficients": [float(np.real(value)) for value in coefficients],
    }


if __name__ == "__main__":

    print("OTODUS QUANTARA - quantum-engine-0")
    print("Fermion-to-qubit mappings")
    print("=" * 50)

    for name in MAPPING_NAMES:
        print(
            f"{MAPPINGS[name]['display']:16s} HF bitstring "
            f"{hf_bitstring(name, 2, 4)}"
        )
