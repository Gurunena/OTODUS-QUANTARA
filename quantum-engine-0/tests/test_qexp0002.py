"""Tests for QEXP-0002 — mapping and tapering invariance.

OTODUS QUANTARA - quantum-engine-0

pytest is not installed in this environment, so these are plain `test_*`
functions with bare asserts plus a `__main__` runner. They remain valid pytest
tests if pytest is installed later.

Run directly:

    .venv\\Scripts\\python.exe quantum-engine-0/tests/test_qexp0002.py
"""

from pathlib import Path
import json
import sys

import numpy as np
import pennylane as qml


ENGINE_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ENGINE_ROOT / "chemistry"))
sys.path.insert(0, str(ENGINE_ROOT / "hamiltonian"))

from molecular_geometry import (  # noqa: E402
    GeometryUnitError,
    bohr_trap_geometry,
    h2_geometry,
)

from fermionic_operator import (  # noqa: E402
    number_operator,
    occupation_bitstring,
)

from qubit_mapping import (  # noqa: E402
    MAPPING_NAMES,
    basis_state_vector,
    hf_bitstring,
    map_fermionic_operator,
    operator_fingerprint,
    pauli_weight,
    pauli_words,
)

from molecular_hamiltonian import (  # noqa: E402
    build_mapped_hamiltonian,
    corrupt_coefficient,
    dense_matrix,
    sparse_matrix,
)

from operator_validation import (  # noqa: E402
    check_hermiticity,
    coefficient_imaginary_parts,
    compare_energy,
    compare_spectra,
    dense_spectrum,
    expectation,
    ground_state_vector,
    sparse_ground_energy,
)


ENERGY_TOLERANCE = 1e-9
HERMITICITY_TOLERANCE = 1e-12

ELECTRONS = 2
SPIN_ORBITALS = 4

QEXP0001_RESULTS = (
    ENGINE_ROOT / "experiments" / "QEXP-0001-h2-reference"
    / "results" / "reference_energies.json"
)

QEXP0002_RESULTS = (
    ENGINE_ROOT / "experiments" / "QEXP-0002-mapping-invariance"
    / "results"
)


def _frozen():
    """Frozen reference loaded from QEXP-0001, never redefined here."""

    with open(QEXP0001_RESULTS, encoding="utf-8") as handle:
        record = json.load(handle)

    return (
        record["reference"]["energy_hartree_fock"],
        record["reference"]["energy_exact_dense_numpy"],
    )


# ----------------------------------------------------------------------
# Frozen reference plumbing
# ----------------------------------------------------------------------

def test_frozen_reference_artifact_exists():

    assert QEXP0001_RESULTS.exists(), (
        "QEXP-0001 reference artifact missing; QEXP-0002 depends on it"
    )

    with open(QEXP0001_RESULTS, encoding="utf-8") as handle:
        record = json.load(handle)

    assert record["experiment"] == "QEXP-0001"
    assert record["all_checks_passed"] is True


# ----------------------------------------------------------------------
# Fermionic layer
# ----------------------------------------------------------------------

def test_number_operator_structure():

    operator = number_operator(SPIN_ORBITALS)

    assert type(operator).__name__ == "FermiSentence"

    try:
        number_operator(0)
    except ValueError:
        pass
    else:
        raise AssertionError("zero spin-orbitals must be rejected")


def test_occupation_bitstring():

    assert occupation_bitstring(2, 4) == [1, 1, 0, 0]

    try:
        occupation_bitstring(5, 4)
    except ValueError:
        pass
    else:
        raise AssertionError("more electrons than orbitals must be rejected")


# ----------------------------------------------------------------------
# Mapping layer
# ----------------------------------------------------------------------

def test_hf_bitstrings_per_mapping():

    assert hf_bitstring("jordan_wigner", 2, 4) == [1, 1, 0, 0]
    assert hf_bitstring("parity", 2, 4) == [1, 0, 0, 0]
    assert hf_bitstring("bravyi_kitaev", 2, 4) == [1, 0, 0, 0]


def test_unknown_mapping_rejected():

    try:
        hf_bitstring("not_a_mapping", 2, 4)
    except ValueError:
        pass
    else:
        raise AssertionError("unknown mapping must be rejected")


def test_pauli_word_helpers():

    assert pauli_weight("IIII") == 0
    assert pauli_weight("XZXI") == 3
    assert pauli_weight("XXYY") == 4

    hamiltonian, qubits = build_mapped_hamiltonian(
        h2_geometry(), "jordan_wigner"
    )

    words = pauli_words(hamiltonian, qubits)

    assert len(words) == 15
    assert all(len(word) == qubits for word in words)
    assert "IIII" in words


def test_basis_state_vector():

    vector = basis_state_vector([1, 1, 0, 0])

    assert vector.shape == (16,)
    assert abs(np.linalg.norm(vector) - 1.0) < 1e-15

    # |1100> is index 12.
    assert abs(vector[12] - 1.0) < 1e-15


def test_unit_guard_still_closed_on_mapped_path():
    """The QEXP-0001 Bohr trap must also be shut on the hamiltonian/ path."""

    raised = False

    try:
        build_mapped_hamiltonian(bohr_trap_geometry(0.735), "jordan_wigner")
    except GeometryUnitError:
        raised = True

    assert raised, "mapped Hamiltonian path must reject a Bohr geometry"


# ----------------------------------------------------------------------
# Check 1 — per-mapping energies against the frozen reference
# ----------------------------------------------------------------------

def test_each_mapping_reproduces_frozen_ground_energy():

    _, frozen_e0 = _frozen()

    for mapping in MAPPING_NAMES:

        hamiltonian, qubits = build_mapped_hamiltonian(
            h2_geometry(), mapping
        )

        energy = float(dense_spectrum(dense_matrix(hamiltonian, qubits))[0])

        comparison = compare_energy(energy, frozen_e0, ENERGY_TOLERANCE)

        assert comparison["agrees"], (mapping, comparison)


def test_dense_and_sparse_agree_per_mapping():

    for mapping in MAPPING_NAMES:

        hamiltonian, qubits = build_mapped_hamiltonian(
            h2_geometry(), mapping
        )

        dense = float(dense_spectrum(dense_matrix(hamiltonian, qubits))[0])
        sparse = sparse_ground_energy(sparse_matrix(hamiltonian, qubits))

        assert abs(dense - sparse) < ENERGY_TOLERANCE, mapping


def test_all_mappings_use_four_qubits_and_fifteen_terms():
    """Recorded because the hypothesis predicted these would differ."""

    for mapping in MAPPING_NAMES:

        hamiltonian, qubits = build_mapped_hamiltonian(
            h2_geometry(), mapping
        )

        fingerprint = operator_fingerprint(hamiltonian, qubits)

        assert fingerprint["qubits"] == 4, mapping
        assert fingerprint["term_count"] == 15, mapping
        assert fingerprint["max_pauli_weight"] == 4, mapping


# ----------------------------------------------------------------------
# Check 2 — full spectrum agreement
# ----------------------------------------------------------------------

def test_full_spectra_identical_across_mappings():

    spectra = {}

    for mapping in MAPPING_NAMES:

        hamiltonian, qubits = build_mapped_hamiltonian(
            h2_geometry(), mapping
        )

        spectra[mapping] = dense_spectrum(dense_matrix(hamiltonian, qubits))

    reference = spectra["jordan_wigner"]

    assert len(reference) == 16

    for mapping, spectrum in spectra.items():

        comparison = compare_spectra(reference, spectrum, ENERGY_TOLERANCE)

        assert comparison["agrees"], (mapping, comparison)


def test_spectrum_comparison_detects_mismatch():
    """compare_spectra must be capable of failing."""

    first = np.array([0.0, 1.0, 2.0])
    second = np.array([0.0, 1.0, 2.1])

    assert not compare_spectra(first, second, ENERGY_TOLERANCE)["agrees"]

    different_size = np.array([0.0, 1.0])

    result = compare_spectra(first, different_size, ENERGY_TOLERANCE)

    assert not result["comparable"]
    assert not result["agrees"]


# ----------------------------------------------------------------------
# Check 3 — hermiticity
# ----------------------------------------------------------------------

def test_hermiticity_and_real_coefficients():

    for mapping in MAPPING_NAMES:

        hamiltonian, qubits = build_mapped_hamiltonian(
            h2_geometry(), mapping
        )

        matrix = dense_matrix(hamiltonian, qubits)

        result = check_hermiticity(matrix, HERMITICITY_TOLERANCE)

        assert result["is_hermitian"], (mapping, result)

        assert (
            coefficient_imaginary_parts(hamiltonian) < HERMITICITY_TOLERANCE
        ), mapping


def test_hermiticity_check_detects_non_hermitian():

    matrix = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=complex)

    assert not check_hermiticity(matrix)["is_hermitian"]


# ----------------------------------------------------------------------
# Check 4 — HF expectation per mapping
# ----------------------------------------------------------------------

def test_hf_expectation_matches_frozen_per_mapping():

    frozen_hf, _ = _frozen()

    for mapping in MAPPING_NAMES:

        hamiltonian, qubits = build_mapped_hamiltonian(
            h2_geometry(), mapping
        )

        matrix = dense_matrix(hamiltonian, qubits)

        bits = hf_bitstring(mapping, ELECTRONS, SPIN_ORBITALS)

        value = expectation(basis_state_vector(bits), matrix)

        assert abs(value - frozen_hf) < ENERGY_TOLERANCE, (mapping, value)


def test_wrong_bitstring_gives_wrong_energy():
    """Using the JW bitstring with a parity Hamiltonian must NOT give E_HF."""

    frozen_hf, _ = _frozen()

    hamiltonian, qubits = build_mapped_hamiltonian(h2_geometry(), "parity")

    matrix = dense_matrix(hamiltonian, qubits)

    wrong = expectation(
        basis_state_vector(hf_bitstring("jordan_wigner", 2, 4)), matrix
    )

    assert abs(wrong - frozen_hf) > 1e-3, (
        "parity Hamiltonian with a JW bitstring should not reproduce E_HF"
    )


# ----------------------------------------------------------------------
# Check 5 — particle number
# ----------------------------------------------------------------------

def test_mapped_number_operator_counts_two_electrons():

    fermionic = number_operator(SPIN_ORBITALS)

    for mapping in MAPPING_NAMES:

        hamiltonian, qubits = build_mapped_hamiltonian(
            h2_geometry(), mapping
        )

        matrix = dense_matrix(hamiltonian, qubits)

        mapped = map_fermionic_operator(fermionic, mapping, SPIN_ORBITALS)

        number_matrix = qml.matrix(mapped, wire_order=range(qubits))

        value = expectation(ground_state_vector(matrix), number_matrix)

        assert abs(value - ELECTRONS) < 1e-8, (mapping, value)


# ----------------------------------------------------------------------
# Check 6 — tapering
# ----------------------------------------------------------------------

def test_tapering_preserves_energy_and_sector_matters():

    _, frozen_e0 = _frozen()

    hamiltonian, qubits = build_mapped_hamiltonian(
        h2_geometry(), "jordan_wigner"
    )

    generators = qml.symmetry_generators(hamiltonian)
    paulix_ops = qml.paulix_ops(generators, qubits)

    assert len(generators) == 3

    sector = [
        int(value)
        for value in qml.qchem.optimal_sector(
            hamiltonian, generators, ELECTRONS
        )
    ]

    tapered = qml.taper(hamiltonian, generators, paulix_ops, sector)

    wires = sorted(tapered.wires)

    assert len(wires) == 1, f"expected 1 tapered qubit, got {len(wires)}"

    energy = float(
        dense_spectrum(qml.matrix(tapered, wire_order=wires))[0]
    )

    assert abs(energy - frozen_e0) < ENERGY_TOLERANCE

    # Wrong sector must give a different, higher energy.
    wrong = qml.taper(
        hamiltonian, generators, paulix_ops, [-value for value in sector]
    )

    wrong_wires = sorted(wrong.wires)

    wrong_energy = float(
        dense_spectrum(qml.matrix(wrong, wire_order=wrong_wires))[0]
    )

    assert wrong_energy > energy + ENERGY_TOLERANCE, (
        energy, wrong_energy
    )


# ----------------------------------------------------------------------
# Check 7 — negative control
# ----------------------------------------------------------------------

def test_corruption_is_detected():

    _, frozen_e0 = _frozen()

    hamiltonian, qubits = build_mapped_hamiltonian(
        h2_geometry(), "jordan_wigner"
    )

    coefficients, _ = hamiltonian.terms()

    for index in range(len(coefficients)):

        corrupted = corrupt_coefficient(hamiltonian, index, 1e-3)

        energy = float(dense_spectrum(dense_matrix(corrupted, qubits))[0])

        comparison = compare_energy(energy, frozen_e0, ENERGY_TOLERANCE)

        assert not comparison["agrees"], (
            f"corruption of coefficient {index} went undetected"
        )


def test_corrupt_coefficient_rejects_bad_index():

    hamiltonian, _ = build_mapped_hamiltonian(
        h2_geometry(), "jordan_wigner"
    )

    try:
        corrupt_coefficient(hamiltonian, 9999, 1e-3)
    except IndexError:
        pass
    else:
        raise AssertionError("out-of-range index must be rejected")


# ----------------------------------------------------------------------
# Check 8 — determinism
# ----------------------------------------------------------------------

def test_determinism_over_three_runs():

    for mapping in MAPPING_NAMES:

        energies = []

        for _ in range(3):

            hamiltonian, qubits = build_mapped_hamiltonian(
                h2_geometry(), mapping
            )

            energies.append(
                float(dense_spectrum(dense_matrix(hamiltonian, qubits))[0])
            )

        assert len(set(energies)) == 1, (mapping, energies)


# ----------------------------------------------------------------------
# Artifacts
# ----------------------------------------------------------------------

def test_results_artifacts_present_and_consistent():
    """Skipped silently if the experiment has not been run yet."""

    results_path = QEXP0002_RESULTS / "mapping_invariance.json"
    config_path = QEXP0002_RESULTS / "experiment_config.json"

    if not results_path.exists():
        print("  (skipped: run_qexp0002.py has not been run)")
        return

    with open(results_path, encoding="utf-8") as handle:
        record = json.load(handle)

    assert record["experiment"] == "QEXP-0002"
    assert record["all_checks_passed"] is True
    assert len(record["checks"]) == 8
    assert all(entry["passed"] for entry in record["checks"])

    # The frozen reference must be recorded as loaded, not recomputed.
    assert "QEXP-0001" in record["frozen_reference"]["source"]

    tapering = record["tapering"]

    assert tapering["optimal"]["qubits"] == 1
    assert tapering["wrong_sector_is_higher"] is True
    assert tapering["sector_energy_separation"] > 1e-3

    negative = record["negative_control"]

    assert negative["all_detected"] is True
    assert negative["detected_by_energy_check"] == (
        negative["coefficients_tested"]
    )

    with open(config_path, encoding="utf-8") as handle:
        config = json.load(handle)

    # Scope guards.
    assert config["vqe_used"] is False
    assert config["quantum_hardware_used"] is False
    assert config["cross_validated_with_pyscf"] is False
    assert config["frozen_reference_recomputed"] is False
    assert config["shots"] is None


# ----------------------------------------------------------------------
# Runner
# ----------------------------------------------------------------------

def main():

    tests = [
        (name, function)
        for name, function in sorted(globals().items())
        if name.startswith("test_") and callable(function)
    ]

    print("=" * 70)
    print("QEXP-0002 test suite (plain asserts; pytest not installed)")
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
