"""Second-quantised fermionic operators, before any qubit mapping.

OTODUS QUANTARA - quantum-engine-0

An electronic Hamiltonian is naturally written in terms of fermionic creation
and annihilation operators on spin-orbitals:

    H = sum_pq h_pq a+_p a_q + 1/2 sum_pqrs h_pqrs a+_p a+_q a_r a_s

These obey the anticommutation relations

    {a_p, a+_q} = delta_pq,    {a_p, a_q} = 0,    {a+_p, a+_q} = 0

which encode the Pauli exclusion principle and the antisymmetry of the
many-electron wavefunction. Qubit operators, by contrast, *commute* on
different wires. A fermion-to-qubit mapping is the bookkeeping that bridges
the two algebras, and the whole point of QEXP-0002 is that the physics must not
depend on which bookkeeping you choose.

This module builds the fermionic operators that are later mapped. Keeping them
separate from the mapping step is what makes the invariance test meaningful:
one fermionic operator, three qubit representations.

Limitation: these operators are defined over a fixed set of spin-orbitals in a
fixed basis. They carry no information about the basis set itself, so nothing
here reduces basis-set error.
"""

import pennylane as qml


def number_operator(spin_orbitals: int):
    """Total electron-number operator, N = sum_p a+_p a_p.

    Returns a PennyLane `FermiSentence`. Its expectation value counts
    electrons, and it is the observable used to confirm that a state sits in
    the correct particle-number sector.

    This matters because a qubit state that leaks out of the physical sector
    can carry an energy *below* the true ground state, which looks like a
    better answer and is in fact a defect.
    """

    if spin_orbitals < 1:
        raise ValueError("spin_orbitals must be at least 1.")

    sentence = qml.FermiC(0) * qml.FermiA(0)

    for orbital in range(1, spin_orbitals):
        sentence = sentence + qml.FermiC(orbital) * qml.FermiA(orbital)

    return sentence


def spin_z_operator(spin_orbitals: int):
    """Total S_z = 1/2 sum_p (-1)^p a+_p a_p, for an alternating spin layout.

    PennyLane's `qml.qchem` orders spin-orbitals as alternating spin-up and
    spin-down. Even indices are one spin species, odd the other, so S_z is a
    signed number operator.

    Provided for completeness and used only as a secondary diagnostic;
    QEXP-0001 already validated the singlet character of the ground state via
    `qml.qchem.spin2`, which handles the ordering convention itself.
    """

    if spin_orbitals < 1:
        raise ValueError("spin_orbitals must be at least 1.")

    sentence = 0.5 * (qml.FermiC(0) * qml.FermiA(0))

    for orbital in range(1, spin_orbitals):

        sign = 0.5 if orbital % 2 == 0 else -0.5

        sentence = sentence + sign * (
            qml.FermiC(orbital) * qml.FermiA(orbital)
        )

    return sentence


def occupation_bitstring(electrons: int, spin_orbitals: int):
    """Hartree-Fock occupation vector in the occupation-number basis.

    The lowest `electrons` spin-orbitals are filled. This is the fermionic
    statement; each mapping renders it as a different qubit bitstring, which is
    exactly what `qubit_mapping.hf_bitstring` returns.
    """

    if electrons > spin_orbitals:
        raise ValueError(
            f"{electrons} electrons cannot occupy {spin_orbitals} "
            f"spin-orbitals."
        )

    return [1] * electrons + [0] * (spin_orbitals - electrons)


if __name__ == "__main__":

    print("OTODUS QUANTARA - quantum-engine-0")
    print("Fermionic operators")
    print("=" * 50)

    operator = number_operator(4)

    # The FermiSentence repr contains non-ASCII characters (a-dagger as
    # 'a⁺'), which raise UnicodeEncodeError on a cp1252 Windows console.
    # Print an ASCII-safe summary instead of the raw repr.
    print("\nNumber operator over 4 spin-orbitals:")
    print("  type        :", type(operator).__name__)
    print("  term count  :", len(operator))
    print("  ascii form  : N = sum_p a+_p a_p  for p in 0..3")

    print("\nHF occupation (2 electrons, 4 spin-orbitals):")
    print(" ", occupation_bitstring(2, 4))
