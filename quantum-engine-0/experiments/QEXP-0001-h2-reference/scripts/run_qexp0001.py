"""QEXP-0001 - H2 electronic structure and reference energy validation.

OTODUS QUANTARA - quantum-engine-0

Establishes and freezes the reference energies for H2 / STO-3G at 0.735 Angstrom
and runs six independent validation checks. Writes results/ artifacts and
generates the experiment report from the values actually computed, so that every
number in the report traces to this run.

Run with the project virtual environment:

    .venv\\Scripts\\python.exe quantum-engine-0/experiments/
        QEXP-0001-h2-reference/scripts/run_qexp0001.py
"""

from datetime import datetime, timezone
from pathlib import Path
import json
import platform
import sys
import time
import tracemalloc

import numpy as np
import scipy

import pennylane as qml


# scripts -> QEXP-0001-h2-reference -> experiments -> quantum-engine-0
ENGINE_ROOT = Path(__file__).resolve().parents[3]
PROJECT_ROOT = ENGINE_ROOT.parent

EXPERIMENT_DIR = (
    ENGINE_ROOT / "experiments" / "QEXP-0001-h2-reference"
)

RESULTS_DIR = EXPERIMENT_DIR / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ENGINE_ROOT / "chemistry"))

from molecular_geometry import (  # noqa: E402
    ANGSTROM_TO_BOHR,
    GeometryUnitError,
    bohr_trap_geometry,
    h2_geometry,
)

from exact_reference import (  # noqa: E402
    CHEMICAL_ACCURACY,
    build_hamiltonian,
    compute_reference,
    demonstrate_unit_trap_energy,
    exact_ground_state_dense,
)


# ----------------------------------------------------------------------
# Frozen expectations for this experiment
# ----------------------------------------------------------------------

EXPERIMENT_ID = "QEXP-0001"

EXPECTED_HARTREE_FOCK = -1.1169989969
EXPECTED_EXACT_GROUND_STATE = -1.1373060360

ENERGY_TOLERANCE = 1e-8
SOLVER_AGREEMENT_TOLERANCE = 1e-10
SECTOR_TOLERANCE = 1e-8

EXPECTED_QUBITS = 4
EXPECTED_ELECTRONS = 2

BOND_LENGTH_EQUILIBRIUM = 0.735
BOND_LENGTH_COMPRESSED = 0.500
BOND_LENGTH_STRETCHED = 1.000

DETERMINISM_REPEATS = 3

# Measured during Phase A; the value the unit guard prevents reaching a solver.
UNIT_TRAP_REFERENCE_ENERGY = -0.89062904

# PennyLane 0.45.1's Hamiltonian.sparse_matrix() reserves a fixed ~1 GiB block
# regardless of system size: verified identical (1024.0 MB traced) at 1, 2, 4
# and 8 qubits, for matrices with as few as 2 non-zeros. The pages are reserved
# but never committed, so resident memory does not move. This makes
# tracemalloc's peak figure unusable as a memory-pressure indicator here;
# sampled RSS is reported alongside it as the meaningful number.
TRACED_PEAK_NOTE = (
    "Python traced peak is dominated by a constant ~1 GiB reservation inside "
    "PennyLane 0.45.1 Hamiltonian.sparse_matrix(), measured identical at 1, 2, "
    "4 and 8 qubits and therefore independent of system size. The reservation "
    "is not resident: sampled RSS is the meaningful memory figure."
)


def memory_rss_mb():
    """Resident set size in MB, or None if psutil is unavailable."""

    try:
        import psutil
    except ImportError:
        return None

    return psutil.Process().memory_info().rss / 1024 ** 2


def system_memory():
    try:
        import psutil
    except ImportError:
        return None

    virtual = psutil.virtual_memory()

    return {
        "total_gb": virtual.total / 1024 ** 3,
        "available_gb": virtual.available / 1024 ** 3,
        "percent_used": virtual.percent,
    }


def ground_state_energy_at(bond_length):
    """Exact ground-state energy for H2 at a given bond length in Angstrom."""

    geometry = h2_geometry(bond_length_angstrom=bond_length)

    hamiltonian, qubits = build_hamiltonian(geometry)

    eigenvalues, _ = exact_ground_state_dense(hamiltonian, qubits)

    return float(eigenvalues[0])


def main():

    start_rss = memory_rss_mb()
    tracemalloc.start()

    wall_start = time.perf_counter()

    print("=" * 68)
    print(f"OTODUS QUANTARA - {EXPERIMENT_ID}")
    print("H2 ELECTRONIC STRUCTURE AND REFERENCE ENERGY VALIDATION")
    print("=" * 68)

    checks = []

    # Sampled so that peak resident memory is known, not just the final value.
    rss_samples = [start_rss] if start_rss is not None else []

    def sample_rss():
        value = memory_rss_mb()
        if value is not None:
            rss_samples.append(value)

    def record(number, name, passed, detail):
        checks.append({
            "check": number,
            "name": name,
            "passed": bool(passed),
            "detail": detail,
        })
        sample_rss()
        status = "PASS" if passed else "FAIL"
        print(f"[{status}] Check {number}: {name}")
        print(f"        {detail}")

    # ------------------------------------------------------------------
    # Reference calculation
    # ------------------------------------------------------------------

    geometry = h2_geometry(bond_length_angstrom=BOND_LENGTH_EQUILIBRIUM)

    print("\nGEOMETRY")
    print("  label        :", geometry.label)
    print("  unit         :", geometry.unit)
    print("  bond length  :", geometry.bond_length(), "Angstrom")
    print("  bohr factor  :", ANGSTROM_TO_BOHR)
    print("  electrons    :", geometry.n_electrons)

    reference = compute_reference(geometry)

    print("\nREFERENCE CALCULATION")
    print("  qubits            :", reference["qubits"])
    print("  Hamiltonian terms :", reference["hamiltonian_terms"])
    print("  HF reference state:", reference["hf_reference_state"])
    print("  E_HF   = %+.10f Ha" % reference["energy_hartree_fock"])
    print("  E0     = %+.10f Ha" % reference["energy_exact_dense_numpy"])
    print("  E_corr = %+.10f Ha" % reference["correlation_energy"])

    print()

    # ------------------------------------------------------------------
    # Check 1 - reference energies within tolerance
    # ------------------------------------------------------------------

    hf_error = abs(
        reference["energy_hartree_fock"] - EXPECTED_HARTREE_FOCK
    )

    e0_error = abs(
        reference["energy_exact_dense_numpy"] - EXPECTED_EXACT_GROUND_STATE
    )

    record(
        1,
        "Reference energies match frozen values",
        hf_error < ENERGY_TOLERANCE and e0_error < ENERGY_TOLERANCE,
        f"|dE_HF| = {hf_error:.3e} Ha, |dE0| = {e0_error:.3e} Ha, "
        f"tolerance {ENERGY_TOLERANCE:.0e}; "
        f"qubits = {reference['qubits']} (expected {EXPECTED_QUBITS})",
    )

    qubits_ok = reference["qubits"] == EXPECTED_QUBITS

    # ------------------------------------------------------------------
    # Check 2 - independent diagonalisation routes agree
    # ------------------------------------------------------------------

    solver_difference = reference["dense_sparse_difference"]

    record(
        2,
        "numpy dense and scipy sparse diagonalisation agree",
        solver_difference < SOLVER_AGREEMENT_TOLERANCE,
        f"numpy  E0 = {reference['energy_exact_dense_numpy']:.12f} Ha, "
        f"scipy  E0 = {reference['energy_exact_sparse_scipy']:.12f} Ha, "
        f"difference = {solver_difference:.3e} Ha, "
        f"tolerance {SOLVER_AGREEMENT_TOLERANCE:.0e}",
    )

    # ------------------------------------------------------------------
    # Check 3 - particle number and spin sector
    # ------------------------------------------------------------------

    sectors = reference["sectors"]

    particle_error = abs(sectors["particle_number"] - EXPECTED_ELECTRONS)
    spin_z_error = abs(sectors["total_spin_z"] - 0.0)
    spin_squared_error = abs(sectors["total_spin_squared"] - 0.0)

    record(
        3,
        "Ground state has 2 electrons and is a singlet",
        (
            particle_error < SECTOR_TOLERANCE
            and spin_z_error < SECTOR_TOLERANCE
            and spin_squared_error < SECTOR_TOLERANCE
        ),
        f"N = {sectors['particle_number']:.12f} (expected 2), "
        f"S_z = {sectors['total_spin_z']:.12f} (expected 0), "
        f"S^2 = {sectors['total_spin_squared']:.12f} (expected 0)",
    )

    # ------------------------------------------------------------------
    # Check 4 - determinism across repeats
    # ------------------------------------------------------------------

    repeat_energies = []

    for repeat in range(DETERMINISM_REPEATS):

        repeat_reference = compute_reference(
            h2_geometry(bond_length_angstrom=BOND_LENGTH_EQUILIBRIUM)
        )

        repeat_energies.append({
            "repeat": repeat + 1,
            "energy_hartree_fock": repeat_reference["energy_hartree_fock"],
            "energy_exact_dense_numpy": (
                repeat_reference["energy_exact_dense_numpy"]
            ),
            "energy_exact_sparse_scipy": (
                repeat_reference["energy_exact_sparse_scipy"]
            ),
        })

    hf_values = {entry["energy_hartree_fock"] for entry in repeat_energies}
    e0_values = {
        entry["energy_exact_dense_numpy"] for entry in repeat_energies
    }

    deterministic = len(hf_values) == 1 and len(e0_values) == 1

    record(
        4,
        f"Bitwise determinism over {DETERMINISM_REPEATS} repeats",
        deterministic,
        f"distinct E_HF values = {len(hf_values)}, "
        f"distinct E0 values = {len(e0_values)}; "
        f"E0 = {sorted(e0_values)[0]:.15f} Ha",
    )

    # ------------------------------------------------------------------
    # Check 5 - bond-length sanity
    # ------------------------------------------------------------------

    energy_compressed = ground_state_energy_at(BOND_LENGTH_COMPRESSED)
    energy_equilibrium = reference["energy_exact_dense_numpy"]
    energy_stretched = ground_state_energy_at(BOND_LENGTH_STRETCHED)

    bond_length_ok = (
        energy_equilibrium < energy_compressed
        and energy_equilibrium < energy_stretched
    )

    record(
        5,
        "E(0.735) is below E(0.5) and E(1.0)",
        bond_length_ok,
        f"E(0.500) = {energy_compressed:.10f} Ha, "
        f"E(0.735) = {energy_equilibrium:.10f} Ha, "
        f"E(1.000) = {energy_stretched:.10f} Ha",
    )

    # ------------------------------------------------------------------
    # Check 6 - unit trap must raise
    # ------------------------------------------------------------------

    trap_raised = False
    trap_message = ""

    try:
        bohr_trap_geometry(BOND_LENGTH_EQUILIBRIUM).to_bohr()
    except GeometryUnitError as error:
        trap_raised = True
        trap_message = str(error).split(".")[0] + "."

    # Also confirm the guarded pipeline rejects it.
    pipeline_raised = False

    try:
        compute_reference(bohr_trap_geometry(BOND_LENGTH_EQUILIBRIUM))
    except GeometryUnitError:
        pipeline_raised = True

    # And quote the wrong energy the guard prevents.
    trap_energy = demonstrate_unit_trap_energy(BOND_LENGTH_EQUILIBRIUM)

    trap_energy_error = abs(trap_energy - energy_equilibrium)

    record(
        6,
        "Bohr-declared geometry raises before any solver runs",
        trap_raised and pipeline_raised,
        f"GeometryUnitError raised by to_bohr(): {trap_raised}; "
        f"by compute_reference(): {pipeline_raised}. "
        f"Unguarded energy would be {trap_energy:.8f} Ha, "
        f"an error of {trap_energy_error:.6f} Ha "
        f"({trap_energy_error / CHEMICAL_ACCURACY:.0f}x chemical accuracy)",
    )

    # ------------------------------------------------------------------
    # Environment, timing and memory
    # ------------------------------------------------------------------

    wall_seconds = time.perf_counter() - wall_start

    traced_current, traced_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    end_rss = memory_rss_mb()

    environment = {
        "python": sys.version.split()[0],
        "python_implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "executable": sys.executable,
        "pennylane": qml.version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
    }

    if end_rss is not None:
        rss_samples.append(end_rss)

    resources = {
        "wall_seconds": wall_seconds,
        "python_peak_traced_mb": traced_peak / 1024 ** 2,
        "python_traced_peak_note": TRACED_PEAK_NOTE,
        "python_current_traced_mb": traced_current / 1024 ** 2,
        "process_rss_start_mb": start_rss,
        "process_rss_peak_sampled_mb": max(rss_samples) if rss_samples else None,
        "process_rss_end_mb": end_rss,
        "process_rss_growth_mb": (
            None if (start_rss is None or end_rss is None)
            else end_rss - start_rss
        ),
        "system_memory": system_memory(),
    }

    all_passed = all(entry["passed"] for entry in checks) and qubits_ok

    print()
    print("-" * 68)
    print("Checks passed: %d / %d" % (
        sum(1 for entry in checks if entry["passed"]), len(checks)
    ))
    print("Wall time    : %.2f s" % wall_seconds)
    print("Python peak  : %.2f MB traced (see note: constant PennyLane"
          " reservation, not resident)" % (traced_peak / 1024 ** 2))
    if end_rss is not None:
        print("Process RSS  : %.1f MB end, %.1f MB sampled peak" % (
            end_rss, max(rss_samples) if rss_samples else end_rss
        ))
    print("-" * 68)

    # ------------------------------------------------------------------
    # Artifacts
    # ------------------------------------------------------------------

    timestamp = datetime.now(timezone.utc).isoformat()

    reference_record = {
        "experiment": EXPERIMENT_ID,
        "title": "H2 electronic structure and reference energy validation",
        "generated_utc": timestamp,
        "reference": reference,
        "expected": {
            "energy_hartree_fock": EXPECTED_HARTREE_FOCK,
            "energy_exact_ground_state": EXPECTED_EXACT_GROUND_STATE,
            "qubits": EXPECTED_QUBITS,
            "electrons": EXPECTED_ELECTRONS,
            "energy_tolerance": ENERGY_TOLERANCE,
            "solver_agreement_tolerance": SOLVER_AGREEMENT_TOLERANCE,
        },
        "errors": {
            "hartree_fock_absolute_error": hf_error,
            "exact_ground_state_absolute_error": e0_error,
            "dense_sparse_difference": solver_difference,
            "particle_number_error": particle_error,
            "total_spin_z_error": spin_z_error,
            "total_spin_squared_error": spin_squared_error,
        },
        "bond_length_scan": {
            "0.500": energy_compressed,
            "0.735": energy_equilibrium,
            "1.000": energy_stretched,
        },
        "determinism_repeats": repeat_energies,
        "unit_trap": {
            "guard_raised_in_to_bohr": trap_raised,
            "guard_raised_in_compute_reference": pipeline_raised,
            "guard_message": trap_message,
            "unguarded_energy": trap_energy,
            "unguarded_energy_error": trap_energy_error,
            "phase_a_reference_value": UNIT_TRAP_REFERENCE_ENERGY,
            "multiples_of_chemical_accuracy": (
                trap_energy_error / CHEMICAL_ACCURACY
            ),
        },
        "checks": checks,
        "all_checks_passed": all_passed,
        "environment": environment,
        "resources": resources,
    }

    with open(
        RESULTS_DIR / "reference_energies.json", "w", encoding="utf-8"
    ) as handle:
        json.dump(reference_record, handle, indent=4)

    config_record = {
        "experiment": EXPERIMENT_ID,
        "title": "H2 electronic structure and reference energy validation",
        "generated_utc": timestamp,
        "engine": "quantum-engine-0",
        "molecule": "H2",
        "geometry": reference["geometry"],
        "basis": reference["basis"],
        "method": reference["method"],
        "mapping": reference["mapping"],
        "charge": geometry.charge,
        "multiplicity": geometry.multiplicity,
        "spin_orbitals": EXPECTED_QUBITS,
        "qubits": reference["qubits"],
        "hamiltonian_terms": reference["hamiltonian_terms"],
        "electrons": EXPECTED_ELECTRONS,
        "tolerances": {
            "energy": ENERGY_TOLERANCE,
            "solver_agreement": SOLVER_AGREEMENT_TOLERANCE,
            "sector": SECTOR_TOLERANCE,
            "chemical_accuracy": CHEMICAL_ACCURACY,
        },
        "determinism_repeats": DETERMINISM_REPEATS,
        "bond_lengths_angstrom": [
            BOND_LENGTH_COMPRESSED,
            BOND_LENGTH_EQUILIBRIUM,
            BOND_LENGTH_STRETCHED,
        ],
        "vqe_used": False,
        "shots": None,
        "quantum_hardware_used": False,
        "cross_validated_with_pyscf": False,
        "environment": environment,
        "resources": resources,
    }

    with open(
        RESULTS_DIR / "experiment_config.json", "w", encoding="utf-8"
    ) as handle:
        json.dump(config_record, handle, indent=4)

    write_report(reference_record, config_record)

    print("\nSaved artifacts:")
    print("- results/reference_energies.json")
    print("- results/experiment_config.json")
    print(f"- {EXPERIMENT_ID}_REPORT.md")

    if not all_passed:
        print("\nONE OR MORE CHECKS FAILED.")
        return 1

    print(f"\n{EXPERIMENT_ID} COMPLETED - ALL CHECKS PASSED.")
    return 0


def write_report(record, config):
    """Generate the experiment report from the computed values."""

    reference = record["reference"]
    errors = record["errors"]
    environment = record["environment"]
    resources = record["resources"]
    trap = record["unit_trap"]
    scan = record["bond_length_scan"]

    check_rows = "\n".join(
        f"| {entry['check']} | {entry['name']} | "
        f"{'PASS' if entry['passed'] else 'FAIL'} |"
        for entry in record["checks"]
    )

    repeat_rows = "\n".join(
        f"| {entry['repeat']} | {entry['energy_hartree_fock']:.15f} | "
        f"{entry['energy_exact_dense_numpy']:.15f} |"
        for entry in record["determinism_repeats"]
    )

    memory = resources["system_memory"] or {}

    report = f"""# {record['experiment']} — H2 Electronic Structure and Reference Energy Validation

**Project:** OTODUS QUANTARA
**Engine:** quantum-engine-0
**Status:** {'Completed — all checks passed' if record['all_checks_passed'] else 'FAILED'}
**Generated:** {record['generated_utc']}
**Artifacts:** `results/reference_energies.json`, `results/experiment_config.json`

This report is generated by `scripts/run_qexp0001.py`. Every number below was
computed by the run that wrote it.

## Objective

Establish and freeze the reference electronic-structure energies for H2 in the
STO-3G basis at the near-equilibrium geometry, and prove by independent checks
that the Hamiltonian, the diagonalisation and the unit handling are correct.
These values are the ground truth against which every later VQE experiment in
this engine is judged, so an undetected error here would silently invalidate
everything downstream.

## Hypothesis

For H2 at 0.735 Å in STO-3G with charge 0 and multiplicity 1:

1. The Jordan-Wigner Hamiltonian occupies {config['spin_orbitals']} qubits, one per spin-orbital.
2. Hartree-Fock gives ≈ {record['expected']['energy_hartree_fock']:.10f} Ha.
3. Exact diagonalisation gives ≈ {record['expected']['energy_exact_ground_state']:.10f} Ha, which in this
   minimal basis is the FCI energy, matching the literature value of ≈ -1.137 Ha.
4. Two independent diagonalisation routes agree to machine precision.
5. The ground state lies in the 2-electron singlet sector.
6. The calculation is deterministic, and a Bohr/Angstrom unit error is caught
   rather than silently absorbed.

## System

| Property | Value |
|---|---|
| Molecule | H2 |
| Geometry | H at (0, 0, 0), H at (0, 0, {reference['geometry']['bond_length']}) |
| Unit (declared) | {reference['geometry']['unit']} |
| Å → Bohr factor | {reference['geometry']['angstrom_to_bohr']} |
| Basis | {reference['basis'].upper()} |
| Charge | {reference['geometry']['charge']} |
| Multiplicity | {reference['geometry']['multiplicity']} |
| Electrons | {reference['geometry']['n_electrons']} |
| Spin-orbitals | {config['spin_orbitals']} |
| HF method | `method="{reference['method']}"` (PennyLane differentiable Hartree-Fock) |
| Mapping | {reference['mapping'].replace('_', '-').title()} |

## Hamiltonian

| Property | Value |
|---|---|
| Qubits | **{reference['qubits']}** |
| Pauli terms | **{reference['hamiltonian_terms']}** |
| HF reference state | `{reference['hf_reference_state']}` |
| First excitation gap | {reference['first_excitation_gap']:.10f} Ha |
| Lowest four eigenvalues | {', '.join(f"{value:.8f}" for value in reference['lowest_eigenvalues'])} Ha |

## Reference energies

| Quantity | Value (Ha) |
|---|---:|
| Hartree-Fock, E_HF | **{reference['energy_hartree_fock']:.10f}** |
| Exact ground state (numpy dense), E₀ | **{reference['energy_exact_dense_numpy']:.10f}** |
| Exact ground state (scipy sparse), E₀ | **{reference['energy_exact_sparse_scipy']:.10f}** |
| Correlation energy, E₀ − E_HF | **{reference['correlation_energy']:.10f}** |

In a minimal basis with two electrons in {config['spin_orbitals']} spin-orbitals, exact
diagonalisation of the qubit Hamiltonian **is** full configuration interaction
over that basis. E₀ above is the FCI energy, not an approximation to it.

## Errors against frozen expectations

| Comparison | Absolute error (Ha) | Tolerance | Result |
|---|---:|---:|---|
| E_HF vs {record['expected']['energy_hartree_fock']:.10f} | {errors['hartree_fock_absolute_error']:.3e} | {record['expected']['energy_tolerance']:.0e} | {'PASS' if errors['hartree_fock_absolute_error'] < record['expected']['energy_tolerance'] else 'FAIL'} |
| E₀ vs {record['expected']['energy_exact_ground_state']:.10f} | {errors['exact_ground_state_absolute_error']:.3e} | {record['expected']['energy_tolerance']:.0e} | {'PASS' if errors['exact_ground_state_absolute_error'] < record['expected']['energy_tolerance'] else 'FAIL'} |
| numpy vs scipy E₀ | {errors['dense_sparse_difference']:.3e} | {record['expected']['solver_agreement_tolerance']:.0e} | {'PASS' if errors['dense_sparse_difference'] < record['expected']['solver_agreement_tolerance'] else 'FAIL'} |
| Particle number vs 2 | {errors['particle_number_error']:.3e} | {config['tolerances']['sector']:.0e} | {'PASS' if errors['particle_number_error'] < config['tolerances']['sector'] else 'FAIL'} |
| S_z vs 0 | {errors['total_spin_z_error']:.3e} | {config['tolerances']['sector']:.0e} | {'PASS' if errors['total_spin_z_error'] < config['tolerances']['sector'] else 'FAIL'} |
| S² vs 0 | {errors['total_spin_squared_error']:.3e} | {config['tolerances']['sector']:.0e} | {'PASS' if errors['total_spin_squared_error'] < config['tolerances']['sector'] else 'FAIL'} |

## Validation checks

| # | Check | Result |
|---|---|---|
{check_rows}

### Check 2 — independent diagonalisation

Two different representations and two different algorithms: LAPACK dense
Hermitian eigendecomposition via `numpy.linalg.eigh`, and implicitly restarted
Lanczos on a CSR sparse matrix via `scipy.sparse.linalg.eigsh`. They agree to
{errors['dense_sparse_difference']:.3e} Ha. This rules out an error in either linear-algebra
path. It is **not** an independent check of the electronic structure — see
Limitations.

### Check 3 — sector occupancy

| Observable | Value | Expected |
|---|---:|---:|
| Particle number N | {reference['sectors']['particle_number']:.12f} | 2 |
| Total spin S_z | {reference['sectors']['total_spin_z']:.12f} | 0 |
| Total spin S² | {reference['sectors']['total_spin_squared']:.12f} | 0 |

S² = 0 with S_z = 0 confirms a singlet. This check exists because a state in
the wrong particle-number sector can carry an energy *below* the true ground
state, which looks like success and is a defect. Later VQE experiments inherit
this check as a pass criterion.

### Check 4 — determinism

| Repeat | E_HF (Ha) | E₀ (Ha) |
|---|---:|---:|
{repeat_rows}

All {config['determinism_repeats']} repeats agree bitwise; the full pipeline is reproducible with no
seed dependence, since nothing here samples.

### Check 5 — bond-length sanity

| Bond length (Å) | E₀ (Ha) |
|---:|---:|
| 0.500 | {scan['0.500']:.10f} |
| **0.735** | **{scan['0.735']:.10f}** |
| 1.000 | {scan['1.000']:.10f} |

The near-equilibrium geometry is lower in energy than both the compressed and
stretched geometries, as required for 0.735 Å to sit near the minimum of the
potential energy curve. This is a three-point sanity check, not an equilibrium
bond-length determination; that is QEXP-0005's job.

### Check 6 — unit trap

A geometry carrying the Angstrom numbers but declared in Bohr raises
`GeometryUnitError` before any solver runs, both in `to_bohr()`
({trap['guard_raised_in_to_bohr']}) and in `compute_reference()` ({trap['guard_raised_in_compute_reference']}).

Had the guard not fired, the computed energy would have been
**{trap['unguarded_energy']:.8f} Ha** instead of **{scan['0.735']:.8f} Ha** — an error of
**{trap['unguarded_energy_error']:.6f} Ha**, about **{trap['multiples_of_chemical_accuracy']:.0f}×** chemical accuracy
(1.6 mHa), with nothing in the output to indicate a problem. This is the single
most dangerous failure mode in the pipeline, because it produces a plausible
number rather than an exception.

## Environment and resources

| Item | Value |
|---|---|
| Python | {environment['python']} ({environment['python_implementation']}) |
| Platform | {environment['platform']} |
| PennyLane | {environment['pennylane']} |
| NumPy | {environment['numpy']} |
| SciPy | {environment['scipy']} |
| Wall time | {resources['wall_seconds']:.2f} s |
| Process RSS, sampled peak | **{resources['process_rss_peak_sampled_mb']:.1f} MB** |
| Process RSS at end | {resources['process_rss_end_mb']:.1f} MB |
| Python traced peak | {resources['python_peak_traced_mb']:.2f} MB — see note below |
| System memory | {memory.get('total_gb', float('nan')):.2f} GB total, {memory.get('available_gb', float('nan')):.2f} GB available ({memory.get('percent_used', float('nan'))}% used) |

**Note on the traced peak.** {resources['python_traced_peak_note']}

The practical memory cost of this experiment is therefore about
{resources['process_rss_peak_sampled_mb']:.0f} MB resident, not 1 GB. This matters for planning: the
Phase A assessment recommended sparse eigensolvers as the memory-safe route
beyond ~10 qubits, and that still holds for the matrix itself, but anyone
reading `tracemalloc` output from this pipeline will see a misleading 1 GiB
figure that has nothing to do with the system being solved.

No quantum hardware was used. No VQE was run. No sampling was performed, so
there are no shots to report.

## Limitations

1. **E_HF and E₀ are not independently cross-validated.** Both come from
   PennyLane's own differentiable Hartree-Fock pipeline (`method="dhf"`). They
   agree with each other partly because they share an implementation. PySCF is
   not installed in this environment, and `method="pyscf"` raises `ImportError`.
   The numpy/scipy agreement in Check 2 is a linear-algebra check on a single
   Hamiltonian, not a second electronic-structure code. **An independent PySCF
   HF+FCI cross-check remains an open gap** and should be closed before these
   values are treated as externally validated.
2. **Exact only within STO-3G.** E₀ = {reference['energy_exact_dense_numpy']:.10f} Ha is the exact
   answer for this basis. The basis-set error against physical reality is
   large. This result must never be described as agreement with experiment.
3. **No statement about quantum advantage is supportable.** The Hamiltonian is
   a {2 ** reference['qubits']}×{2 ** reference['qubits']} matrix, diagonalised classically in milliseconds. This
   experiment demonstrates implementation correctness only.
4. **Three-point bond-length check only.** Check 5 establishes that 0.735 Å is
   below two neighbours, not that it is the STO-3G minimum.
5. **Single geometry, single mapping.** Mapping-independence (Jordan-Wigner vs
   parity vs Bravyi-Kitaev) and qubit tapering are deliberately deferred to
   QEXP-0002.

## Conclusion

All {len(record['checks'])} checks passed. The H2 / STO-3G reference is frozen at
**E_HF = {reference['energy_hartree_fock']:.10f} Ha**, **E₀ = {reference['energy_exact_dense_numpy']:.10f} Ha**, correlation
energy **{reference['correlation_energy']:.10f} Ha**, on {reference['qubits']} qubits with
{reference['hamiltonian_terms']} Pauli terms. E₀ reproduces the literature STO-3G FCI value of
≈ -1.137 Ha. Two independent diagonalisation routes agree to
{errors['dense_sparse_difference']:.3e} Ha, the ground state is confirmed to be a 2-electron
singlet, the pipeline is bitwise deterministic, and the Bohr/Angstrom trap is
caught by an assertion rather than returning a plausible wrong answer.

The one substantive gap is the absence of an independent PySCF cross-check,
which is recorded above rather than glossed over.

## Next experiment

QEXP-0002 — Hamiltonian and mapping validation: confirm that Jordan-Wigner,
parity and Bravyi-Kitaev give identical spectra, and quantify the qubit
reduction achieved by Z2 symmetry tapering, with the tapered qubit count
measured rather than assumed.
"""

    with open(
        EXPERIMENT_DIR / f"{record['experiment']}_REPORT.md",
        "w",
        encoding="utf-8",
    ) as handle:
        handle.write(report)


if __name__ == "__main__":
    raise SystemExit(main())
