"""Validation primitives for qubit operators.

OTODUS QUANTARA - quantum-engine-0

These are the checks that decide whether a Hamiltonian is trustworthy before
any energy computed from it is believed:

  * Hermiticity -- a Hamiltonian with complex coefficients or H != H+ has no
    real spectrum and no physical meaning.
  * Spectrum agreement -- two representations of the same operator must have
    the same eigenvalues, not merely the same ground state.
  * Sector occupancy -- an energy is only meaningful if the state carries the
    right electron count.
  * Solver agreement -- dense LAPACK and sparse Lanczos must concur, which
    rules out a mistake in either linear-algebra path.

Limitation: every function here is a check on *internal consistency*. None of
them can detect an error in the underlying integrals, because they never see a
second electronic-structure implementation. A validated mapping layer sitting
on wrong integrals would pass all of these.
"""

import numpy as np

from scipy.sparse.linalg import eigsh


DEFAULT_HERMITICITY_TOLERANCE = 1e-12
DEFAULT_ENERGY_TOLERANCE = 1e-9


def coefficient_imaginary_parts(hamiltonian):
    """Largest imaginary part across all coefficients."""

    coefficients, _ = hamiltonian.terms()

    return float(
        max(abs(np.imag(complex(value))) for value in coefficients)
    )


def check_hermiticity(
    matrix,
    tolerance: float = DEFAULT_HERMITICITY_TOLERANCE,
) -> dict:
    """Compare a matrix with its own adjoint."""

    adjoint = matrix.conj().T

    deviation = float(np.max(np.abs(matrix - adjoint)))

    return {
        "max_adjoint_deviation": deviation,
        "tolerance": tolerance,
        "is_hermitian": deviation < tolerance,
    }


def dense_spectrum(matrix):
    """Full eigenvalue list, ascending, from LAPACK."""

    return np.linalg.eigvalsh(matrix)


def sparse_ground_energy(sparse) -> float:
    """Lowest eigenvalue via implicitly restarted Lanczos."""

    values = eigsh(sparse, k=1, which="SA", return_eigenvectors=False)

    return float(np.real(values[0]))


def ground_state_vector(matrix):
    """Eigenvector for the lowest eigenvalue."""

    _, vectors = np.linalg.eigh(matrix)

    return vectors[:, 0]


def expectation(state, matrix) -> float:
    """Real part of <state|matrix|state> for a normalised state."""

    return float(np.real(state.conj() @ matrix @ state))


def compare_spectra(
    reference_spectrum,
    candidate_spectrum,
    tolerance: float = DEFAULT_ENERGY_TOLERANCE,
) -> dict:
    """Element-wise comparison of two sorted eigenvalue lists.

    Comparing the *whole* spectrum rather than only the ground state is a
    considerably stronger test: two operators can share a ground-state energy
    by coincidence, but not an entire spectrum.
    """

    reference = np.sort(np.asarray(reference_spectrum, dtype=float))
    candidate = np.sort(np.asarray(candidate_spectrum, dtype=float))

    if reference.shape != candidate.shape:
        return {
            "comparable": False,
            "reason": (
                f"spectrum sizes differ: {reference.shape} vs "
                f"{candidate.shape}"
            ),
            "max_absolute_difference": None,
            "tolerance": tolerance,
            "agrees": False,
        }

    difference = float(np.max(np.abs(reference - candidate)))

    return {
        "comparable": True,
        "reason": "",
        "max_absolute_difference": difference,
        "tolerance": tolerance,
        "agrees": difference < tolerance,
    }


def compare_energy(
    value: float,
    frozen_reference: float,
    tolerance: float = DEFAULT_ENERGY_TOLERANCE,
) -> dict:
    """Compare one energy with a frozen reference value."""

    error = abs(float(value) - float(frozen_reference))

    return {
        "value": float(value),
        "frozen_reference": float(frozen_reference),
        "absolute_error": error,
        "tolerance": tolerance,
        "agrees": error < tolerance,
    }


if __name__ == "__main__":

    print("OTODUS QUANTARA - quantum-engine-0")
    print("Operator validation primitives")
    print("=" * 50)

    matrix = np.array([[1.0, 2.0], [2.0, 3.0]], dtype=complex)

    print("hermiticity on a real symmetric matrix:")
    print(" ", check_hermiticity(matrix))

    print("\nspectrum self-comparison:")
    spectrum = dense_spectrum(matrix)
    print(" ", compare_spectra(spectrum, spectrum))
