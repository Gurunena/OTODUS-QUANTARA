"""Tests for QEXP-0001 — H2 reference energy validation.

OTODUS QUANTARA - quantum-engine-0

pytest is not installed in this environment, so these are written as plain
`test_*` functions with bare asserts and a `__main__` runner. They are also
valid pytest tests: if pytest is installed later, `pytest quantum-engine-0/tests`
collects them unchanged.

Run directly:

    .venv\\Scripts\\python.exe quantum-engine-0/tests/test_qexp0001.py
"""

from pathlib import Path
import json
import sys

import numpy as np


ENGINE_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ENGINE_ROOT / "chemistry"))

from molecular_geometry import (  # noqa: E402
    ANGSTROM,
    ANGSTROM_TO_BOHR,
    BOHR,
    GeometryUnitError,
    MolecularGeometry,
    bohr_trap_geometry,
    h2_geometry,
)

from exact_reference import (  # noqa: E402
    CHEMICAL_ACCURACY,
    build_hamiltonian,
    compute_reference,
    demonstrate_unit_trap_energy,
    exact_ground_state_dense,
    exact_ground_state_sparse,
    hartree_fock_energy,
)


EXPECTED_HARTREE_FOCK = -1.1169989969
EXPECTED_EXACT_GROUND_STATE = -1.1373060360

ENERGY_TOLERANCE = 1e-8
SOLVER_AGREEMENT_TOLERANCE = 1e-10
SECTOR_TOLERANCE = 1e-8

RESULTS_DIR = (
    ENGINE_ROOT / "experiments" / "QEXP-0001-h2-reference" / "results"
)


# ----------------------------------------------------------------------
# Geometry and unit handling
# ----------------------------------------------------------------------

def test_h2_geometry_declares_angstrom():

    geometry = h2_geometry()

    assert geometry.unit == ANGSTROM
    assert geometry.symbols == ("H", "H")
    assert geometry.charge == 0
    assert geometry.multiplicity == 1
    assert geometry.n_electrons == 2
    assert abs(geometry.bond_length() - 0.735) < 1e-12


def test_angstrom_to_bohr_conversion():

    geometry = h2_geometry()

    coordinates_bohr = geometry.to_bohr()

    expected = 0.735 * ANGSTROM_TO_BOHR

    assert abs(coordinates_bohr[1, 2] - expected) < 1e-12

    # The conversion must actually change the numbers.
    assert abs(coordinates_bohr[1, 2] - 0.735) > 0.6


def test_bohr_declared_geometry_raises_on_to_bohr():
    """The 0.735-as-Bohr trap must raise, not compute."""

    trap = bohr_trap_geometry(0.735)

    assert trap.unit == BOHR

    raised = False

    try:
        trap.to_bohr()
    except GeometryUnitError:
        raised = True

    assert raised, "Bohr-declared geometry must raise GeometryUnitError"


def test_bohr_declared_geometry_raises_in_pipeline():
    """The guard must fire at the engine boundary, before any solver."""

    raised = False

    try:
        compute_reference(bohr_trap_geometry(0.735))
    except GeometryUnitError:
        raised = True

    assert raised, "compute_reference must reject a Bohr-declared geometry"


def test_geometry_unit_error_is_assertion_error():
    """So that pytest.raises(AssertionError) and bare asserts both work."""

    assert issubclass(GeometryUnitError, AssertionError)


def test_unit_trap_energy_magnitude():
    """Document how wrong the unguarded answer would be."""

    wrong = demonstrate_unit_trap_energy(0.735)

    # Phase A measured -0.89062904 Ha for this mistake.
    assert abs(wrong - (-0.89062904)) < 1e-6

    error = abs(wrong - EXPECTED_EXACT_GROUND_STATE)

    # Far outside chemical accuracy, and silent without the guard.
    assert error > 100 * CHEMICAL_ACCURACY


def test_invalid_geometry_shapes_rejected():

    try:
        MolecularGeometry(
            symbols=("H", "H"),
            coordinates=np.array([0.0, 0.0, 0.0]),
            unit=ANGSTROM,
        )
    except ValueError:
        pass
    else:
        raise AssertionError("1-D coordinates must be rejected")

    try:
        MolecularGeometry(
            symbols=("H",),
            coordinates=np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.735]]),
            unit=ANGSTROM,
        )
    except ValueError:
        pass
    else:
        raise AssertionError("Symbol/atom count mismatch must be rejected")

    try:
        MolecularGeometry(
            symbols=("H", "H"),
            coordinates=np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.735]]),
            unit="nanometre",
        )
    except ValueError:
        pass
    else:
        raise AssertionError("Unknown unit must be rejected")


# ----------------------------------------------------------------------
# Hamiltonian and reference energies
# ----------------------------------------------------------------------

def test_hamiltonian_shape():

    hamiltonian, qubits = build_hamiltonian(h2_geometry())

    assert qubits == 4

    coefficients, _ = hamiltonian.terms()

    assert len(coefficients) == 15


def test_hartree_fock_energy():

    energy = hartree_fock_energy(h2_geometry())

    assert abs(energy - EXPECTED_HARTREE_FOCK) < ENERGY_TOLERANCE


def test_exact_ground_state_energy():

    hamiltonian, qubits = build_hamiltonian(h2_geometry())

    eigenvalues, _ = exact_ground_state_dense(hamiltonian, qubits)

    assert abs(eigenvalues[0] - EXPECTED_EXACT_GROUND_STATE) < ENERGY_TOLERANCE


def test_dense_and_sparse_solvers_agree():

    hamiltonian, qubits = build_hamiltonian(h2_geometry())

    eigenvalues, _ = exact_ground_state_dense(hamiltonian, qubits)
    sparse_energy = exact_ground_state_sparse(hamiltonian, qubits)

    assert abs(eigenvalues[0] - sparse_energy) < SOLVER_AGREEMENT_TOLERANCE


def test_hamiltonian_is_hermitian():

    import pennylane as qml

    hamiltonian, qubits = build_hamiltonian(h2_geometry())

    matrix = qml.matrix(hamiltonian, wire_order=range(qubits))

    assert np.allclose(matrix, matrix.conj().T, atol=1e-12)


def test_correlation_energy_is_negative():
    """Correlation energy must lower the energy below Hartree-Fock."""

    reference = compute_reference(h2_geometry())

    assert reference["correlation_energy"] < 0

    assert abs(reference["correlation_energy"] - (-0.0203070391)) < 1e-8


def test_variational_ordering():
    """E0 must be below E_HF: HF is a single determinant in the same space."""

    reference = compute_reference(h2_geometry())

    assert (
        reference["energy_exact_dense_numpy"]
        < reference["energy_hartree_fock"]
    )


# ----------------------------------------------------------------------
# Sectors, determinism, bond length
# ----------------------------------------------------------------------

def test_ground_state_is_two_electron_singlet():

    reference = compute_reference(h2_geometry())

    sectors = reference["sectors"]

    assert abs(sectors["particle_number"] - 2.0) < SECTOR_TOLERANCE
    assert abs(sectors["total_spin_z"]) < SECTOR_TOLERANCE
    assert abs(sectors["total_spin_squared"]) < SECTOR_TOLERANCE


def test_hartree_fock_reference_state():

    reference = compute_reference(h2_geometry())

    assert reference["hf_reference_state"] == [1, 1, 0, 0]


def test_determinism_over_three_runs():

    energies_hf = []
    energies_exact = []

    for _ in range(3):

        reference = compute_reference(h2_geometry())

        energies_hf.append(reference["energy_hartree_fock"])
        energies_exact.append(reference["energy_exact_dense_numpy"])

    assert len(set(energies_hf)) == 1, energies_hf
    assert len(set(energies_exact)) == 1, energies_exact


def test_bond_length_sanity():
    """0.735 A must be lower in energy than 0.5 A and 1.0 A."""

    def energy_at(bond_length):
        hamiltonian, qubits = build_hamiltonian(
            h2_geometry(bond_length_angstrom=bond_length)
        )
        eigenvalues, _ = exact_ground_state_dense(hamiltonian, qubits)
        return float(eigenvalues[0])

    compressed = energy_at(0.500)
    equilibrium = energy_at(0.735)
    stretched = energy_at(1.000)

    assert equilibrium < compressed, (equilibrium, compressed)
    assert equilibrium < stretched, (equilibrium, stretched)


# ----------------------------------------------------------------------
# Artifacts written by the experiment
# ----------------------------------------------------------------------

def test_results_artifacts_present_and_consistent():
    """Skipped silently if the experiment has not been run yet."""

    reference_path = RESULTS_DIR / "reference_energies.json"
    config_path = RESULTS_DIR / "experiment_config.json"

    if not reference_path.exists():
        print("  (skipped: run_qexp0001.py has not been run)")
        return

    with open(reference_path, encoding="utf-8") as handle:
        record = json.load(handle)

    assert record["experiment"] == "QEXP-0001"
    assert record["all_checks_passed"] is True
    assert len(record["checks"]) == 6
    assert all(entry["passed"] for entry in record["checks"])

    reference = record["reference"]

    assert reference["qubits"] == 4
    assert reference["hamiltonian_terms"] == 15

    assert (
        abs(reference["energy_exact_dense_numpy"] - EXPECTED_EXACT_GROUND_STATE)
        < ENERGY_TOLERANCE
    )

    with open(config_path, encoding="utf-8") as handle:
        config = json.load(handle)

    # Scope guards: nothing in this experiment may claim hardware or VQE.
    assert config["vqe_used"] is False
    assert config["quantum_hardware_used"] is False
    assert config["cross_validated_with_pyscf"] is False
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

    print("=" * 68)
    print("QEXP-0001 test suite (plain asserts; pytest not installed)")
    print("=" * 68)

    failures = []

    for name, function in tests:

        try:
            function()
            print(f"  PASS  {name}")
        except Exception as error:  # noqa: BLE001
            failures.append((name, error))
            print(f"  FAIL  {name}: {type(error).__name__}: {error}")

    print("-" * 68)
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
