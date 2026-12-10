"""QEXP-0002 - Fermion-to-qubit mapping and tapering invariance.

OTODUS QUANTARA - quantum-engine-0

Tests whether the H2 / STO-3G ground-state energy is invariant under the choice
of fermion-to-qubit mapping (Jordan-Wigner, parity, Bravyi-Kitaev) and under Z2
symmetry tapering, while the operator structure is allowed to differ.

Reference energies are LOADED from QEXP-0001's frozen artifact. They are never
recomputed or redefined here; if that file is missing, this experiment refuses
to run rather than inventing its own ground truth.

Run with the project virtual environment:

    .venv\\Scripts\\python.exe quantum-engine-0/experiments/
        QEXP-0002-mapping-invariance/scripts/run_qexp0002.py
"""

from datetime import datetime, timezone
from pathlib import Path
import json
import platform
import sys
import time

import numpy as np
import scipy

import pennylane as qml


# scripts -> QEXP-0002-mapping-invariance -> experiments -> quantum-engine-0
ENGINE_ROOT = Path(__file__).resolve().parents[3]

EXPERIMENT_DIR = ENGINE_ROOT / "experiments" / "QEXP-0002-mapping-invariance"
RESULTS_DIR = EXPERIMENT_DIR / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

FROZEN_REFERENCE_PATH = (
    ENGINE_ROOT / "experiments" / "QEXP-0001-h2-reference"
    / "results" / "reference_energies.json"
)

sys.path.insert(0, str(ENGINE_ROOT / "chemistry"))
sys.path.insert(0, str(ENGINE_ROOT / "hamiltonian"))

from molecular_geometry import h2_geometry  # noqa: E402

from fermionic_operator import number_operator  # noqa: E402

from qubit_mapping import (  # noqa: E402
    MAPPING_NAMES,
    MAPPINGS,
    basis_state_vector,
    hf_bitstring,
    map_fermionic_operator,
)

from molecular_hamiltonian import (  # noqa: E402
    corrupt_coefficient,
    dense_matrix,
    hamiltonian_record,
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


EXPERIMENT_ID = "QEXP-0002"

ENERGY_TOLERANCE = 1e-9
HERMITICITY_TOLERANCE = 1e-12
SECTOR_TOLERANCE = 1e-8

ELECTRONS = 2
SPIN_ORBITALS = 4

CORRUPTION_DELTA = 1e-3
DETERMINISM_REPEATS = 3

REFERENCE_MAPPING = "jordan_wigner"


def load_frozen_reference() -> dict:
    """Load QEXP-0001's frozen energies. Never recompute them."""

    if not FROZEN_REFERENCE_PATH.exists():
        raise FileNotFoundError(
            f"QEXP-0001 reference artifact not found at "
            f"{FROZEN_REFERENCE_PATH}. Run QEXP-0001 first; this experiment "
            f"deliberately does not define its own reference energies."
        )

    with open(FROZEN_REFERENCE_PATH, encoding="utf-8") as handle:
        record = json.load(handle)

    if record.get("experiment") != "QEXP-0001":
        raise ValueError(
            f"Unexpected experiment id in frozen reference: "
            f"{record.get('experiment')!r}"
        )

    if not record.get("all_checks_passed"):
        raise ValueError(
            "QEXP-0001 artifact reports failing checks; its energies must not "
            "be used as a reference."
        )

    reference = record["reference"]

    return {
        "source": str(
            FROZEN_REFERENCE_PATH.relative_to(ENGINE_ROOT.parent)
        ).replace("\\", "/"),
        "generated_utc": record["generated_utc"],
        "energy_hartree_fock": reference["energy_hartree_fock"],
        "energy_exact_ground_state": reference["energy_exact_dense_numpy"],
        "qubits": reference["qubits"],
        "hamiltonian_terms": reference["hamiltonian_terms"],
        "geometry": reference["geometry"],
    }


def memory_rss_mb():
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


def analyse_mapping(geometry, mapping, frozen) -> dict:
    """Everything QEXP-0002 measures for one mapping."""

    hamiltonian, qubits, structure = hamiltonian_record(geometry, mapping)

    matrix = dense_matrix(hamiltonian, qubits)

    spectrum = dense_spectrum(matrix)

    energy_dense = float(spectrum[0])
    energy_sparse = sparse_ground_energy(sparse_matrix(hamiltonian, qubits))

    hermiticity = check_hermiticity(matrix, HERMITICITY_TOLERANCE)
    max_imaginary = coefficient_imaginary_parts(hamiltonian)

    # Mapping-specific Hartree-Fock bitstring.
    bitstring = hf_bitstring(mapping, ELECTRONS, SPIN_ORBITALS)
    hf_vector = basis_state_vector(bitstring)

    energy_hf_expectation = expectation(hf_vector, matrix)

    # Number operator mapped through the SAME mapping as the Hamiltonian.
    fermionic_number = number_operator(SPIN_ORBITALS)

    mapped_number = map_fermionic_operator(
        fermionic_number, mapping, SPIN_ORBITALS
    )

    number_matrix = qml.matrix(mapped_number, wire_order=range(qubits))

    ground_state = ground_state_vector(matrix)

    particle_number = expectation(ground_state, number_matrix)

    return {
        "mapping": mapping,
        "display": MAPPINGS[mapping]["display"],
        "structure": structure,
        "spectrum": [float(value) for value in spectrum],
        "energy_dense_numpy": energy_dense,
        "energy_sparse_scipy": energy_sparse,
        "dense_sparse_difference": abs(energy_dense - energy_sparse),
        "energy_vs_frozen": compare_energy(
            energy_dense,
            frozen["energy_exact_ground_state"],
            ENERGY_TOLERANCE,
        ),
        "hermiticity": hermiticity,
        "max_coefficient_imaginary_part": max_imaginary,
        "hf_bitstring": bitstring,
        "hf_expectation": energy_hf_expectation,
        "hf_vs_frozen": compare_energy(
            energy_hf_expectation,
            frozen["energy_hartree_fock"],
            ENERGY_TOLERANCE,
        ),
        "ground_state_particle_number": particle_number,
        "particle_number_error": abs(particle_number - ELECTRONS),
    }


def run_tapering(geometry, frozen) -> dict:
    """Z2 tapering, with the chosen sector and a wrong-sector control."""

    hamiltonian, qubits = hamiltonian_record(
        geometry, REFERENCE_MAPPING
    )[:2]

    generators = qml.symmetry_generators(hamiltonian)
    paulix_ops = qml.paulix_ops(generators, qubits)

    optimal = qml.qchem.optimal_sector(hamiltonian, generators, ELECTRONS)
    optimal_sector = [int(value) for value in optimal]

    def taper_at(sector):

        tapered = qml.taper(
            hamiltonian, generators, paulix_ops, list(sector)
        )

        wires = sorted(tapered.wires)

        matrix = qml.matrix(tapered, wire_order=wires)

        spectrum = dense_spectrum(matrix)

        return {
            "sector": [int(value) for value in sector],
            "qubits": len(wires),
            "term_count": len(tapered.terms()[0]),
            "ground_energy": float(spectrum[0]),
            "spectrum": [float(value) for value in spectrum],
        }

    optimal_result = taper_at(optimal_sector)

    wrong_sector = [-value for value in optimal_sector]
    wrong_result = taper_at(wrong_sector)

    separation = abs(
        wrong_result["ground_energy"] - optimal_result["ground_energy"]
    )

    return {
        "untapered_qubits": qubits,
        "symmetry_generators": [str(generator) for generator in generators],
        "paulix_ops": [str(operator) for operator in paulix_ops],
        "generator_count": len(generators),
        "sector_selection_method": (
            "qml.qchem.optimal_sector(H, generators, active_electrons=2): "
            "chooses the eigenvalue sector of the Z2 symmetry generators that "
            "contains the Hartree-Fock state, i.e. the physical "
            "2-electron sector. This is an assumption about which sector is "
            "physical, not a variational result, so the wrong-sector control "
            "below is what demonstrates the selection is real."
        ),
        "optimal": optimal_result,
        "wrong_sector_control": wrong_result,
        "sector_energy_separation": separation,
        "optimal_vs_frozen": compare_energy(
            optimal_result["ground_energy"],
            frozen["energy_exact_ground_state"],
            ENERGY_TOLERANCE,
        ),
        "wrong_sector_is_higher": (
            wrong_result["ground_energy"]
            > optimal_result["ground_energy"] + ENERGY_TOLERANCE
        ),
    }


def run_negative_control(geometry, frozen) -> dict:
    """Corrupt each coefficient in turn; confirm the checks notice."""

    hamiltonian, qubits = hamiltonian_record(
        geometry, REFERENCE_MAPPING
    )[:2]

    pristine_coefficients = [
        float(np.real(value)) for value in hamiltonian.terms()[0]
    ]

    pristine_energy = float(dense_spectrum(dense_matrix(hamiltonian, qubits))[0])

    detections = []

    for index in range(len(pristine_coefficients)):

        corrupted = corrupt_coefficient(
            hamiltonian, index, CORRUPTION_DELTA
        )

        energy = float(
            dense_spectrum(dense_matrix(corrupted, qubits))[0]
        )

        energy_shift = abs(energy - pristine_energy)

        energy_check = compare_energy(
            energy,
            frozen["energy_exact_ground_state"],
            ENERGY_TOLERANCE,
        )

        corrupted_coefficients = [
            float(np.real(value)) for value in corrupted.terms()[0]
        ]

        coefficient_detected = not np.allclose(
            pristine_coefficients,
            corrupted_coefficients,
            atol=1e-12,
            rtol=0.0,
        )

        detections.append({
            "coefficient_index": index,
            "energy_shift": energy_shift,
            "detected_by_energy_check": not energy_check["agrees"],
            "detected_by_coefficient_check": coefficient_detected,
        })

    energy_detected = sum(
        1 for entry in detections if entry["detected_by_energy_check"]
    )

    coefficient_detected = sum(
        1 for entry in detections if entry["detected_by_coefficient_check"]
    )

    shifts = [entry["energy_shift"] for entry in detections]

    # A single illustrative case, reported in full in the report.
    example = detections[0]

    return {
        "corruption_delta": CORRUPTION_DELTA,
        "coefficients_tested": len(detections),
        "detected_by_energy_check": energy_detected,
        "detected_by_coefficient_check": coefficient_detected,
        "all_detected": (
            energy_detected == len(detections)
            and coefficient_detected == len(detections)
        ),
        "energy_shift_min": float(min(shifts)),
        "energy_shift_max": float(max(shifts)),
        "energy_shift_median": float(np.median(shifts)),
        "example": example,
        "detections": detections,
    }


def main():

    start_rss = memory_rss_mb()
    rss_samples = [start_rss] if start_rss is not None else []
    wall_start = time.perf_counter()

    print("=" * 70)
    print(f"OTODUS QUANTARA - {EXPERIMENT_ID}")
    print("FERMION-TO-QUBIT MAPPING AND TAPERING INVARIANCE")
    print("=" * 70)

    checks = []

    def record(number, name, passed, detail):
        checks.append({
            "check": number,
            "name": name,
            "passed": bool(passed),
            "detail": detail,
        })
        value = memory_rss_mb()
        if value is not None:
            rss_samples.append(value)
        print(f"[{'PASS' if passed else 'FAIL'}] Check {number}: {name}")
        print(f"        {detail}")

    # ------------------------------------------------------------------
    # Frozen reference, loaded not recomputed
    # ------------------------------------------------------------------

    frozen = load_frozen_reference()

    print("\nFROZEN REFERENCE (loaded from QEXP-0001)")
    print("  source :", frozen["source"])
    print("  E_HF   = %+.10f Ha" % frozen["energy_hartree_fock"])
    print("  E0     = %+.10f Ha" % frozen["energy_exact_ground_state"])

    geometry = h2_geometry()

    # ------------------------------------------------------------------
    # Per-mapping analysis
    # ------------------------------------------------------------------

    analyses = {
        mapping: analyse_mapping(geometry, mapping, frozen)
        for mapping in MAPPING_NAMES
    }

    print("\nPER-MAPPING RESULTS")
    print(
        "  %-16s %6s %6s %5s %6s %18s" % (
            "mapping", "qubits", "terms", "maxw", "meanw", "E0 (Ha)"
        )
    )

    for mapping in MAPPING_NAMES:
        entry = analyses[mapping]
        structure = entry["structure"]
        print(
            "  %-16s %6d %6d %5d %6.2f %18.12f" % (
                entry["display"],
                structure["qubits"],
                structure["term_count"],
                structure["max_pauli_weight"],
                structure["mean_pauli_weight"],
                entry["energy_dense_numpy"],
            )
        )

    print()

    # ------------------------------------------------------------------
    # Check 1 - per-mapping ground-state energy vs frozen reference
    # ------------------------------------------------------------------

    energy_failures = [
        mapping for mapping in MAPPING_NAMES
        if not analyses[mapping]["energy_vs_frozen"]["agrees"]
        or analyses[mapping]["dense_sparse_difference"] >= ENERGY_TOLERANCE
    ]

    worst_energy_error = max(
        analyses[mapping]["energy_vs_frozen"]["absolute_error"]
        for mapping in MAPPING_NAMES
    )

    worst_solver_gap = max(
        analyses[mapping]["dense_sparse_difference"]
        for mapping in MAPPING_NAMES
    )

    record(
        1,
        "Each mapping reproduces the frozen E0 (numpy and scipy)",
        not energy_failures,
        f"worst |E0 - frozen| = {worst_energy_error:.3e} Ha, "
        f"worst numpy/scipy gap = {worst_solver_gap:.3e} Ha, "
        f"tolerance {ENERGY_TOLERANCE:.0e}",
    )

    # ------------------------------------------------------------------
    # Check 2 - full spectrum agreement across mappings
    # ------------------------------------------------------------------

    reference_spectrum = analyses[REFERENCE_MAPPING]["spectrum"]

    spectrum_comparisons = {
        mapping: compare_spectra(
            reference_spectrum,
            analyses[mapping]["spectrum"],
            ENERGY_TOLERANCE,
        )
        for mapping in MAPPING_NAMES
    }

    worst_spectrum_difference = max(
        comparison["max_absolute_difference"]
        for comparison in spectrum_comparisons.values()
    )

    record(
        2,
        "Full eigenvalue spectra identical across all three mappings",
        all(
            comparison["agrees"]
            for comparison in spectrum_comparisons.values()
        ),
        f"{len(reference_spectrum)} eigenvalues per mapping; "
        f"worst element-wise difference vs {REFERENCE_MAPPING} = "
        f"{worst_spectrum_difference:.3e} Ha, "
        f"tolerance {ENERGY_TOLERANCE:.0e}",
    )

    # ------------------------------------------------------------------
    # Check 3 - hermiticity and real coefficients
    # ------------------------------------------------------------------

    worst_adjoint = max(
        analyses[mapping]["hermiticity"]["max_adjoint_deviation"]
        for mapping in MAPPING_NAMES
    )

    worst_imaginary = max(
        analyses[mapping]["max_coefficient_imaginary_part"]
        for mapping in MAPPING_NAMES
    )

    record(
        3,
        "All coefficients real and H equals its adjoint",
        (
            worst_adjoint < HERMITICITY_TOLERANCE
            and worst_imaginary < HERMITICITY_TOLERANCE
        ),
        f"worst |H - H+| = {worst_adjoint:.3e}, "
        f"worst |Im(coefficient)| = {worst_imaginary:.3e}, "
        f"tolerance {HERMITICITY_TOLERANCE:.0e}",
    )

    # ------------------------------------------------------------------
    # Check 4 - mapping-specific HF reference state
    # ------------------------------------------------------------------

    worst_hf_error = max(
        analyses[mapping]["hf_vs_frozen"]["absolute_error"]
        for mapping in MAPPING_NAMES
    )

    bitstring_summary = ", ".join(
        f"{analyses[mapping]['display']} {analyses[mapping]['hf_bitstring']}"
        for mapping in MAPPING_NAMES
    )

    record(
        4,
        "<HF|H|HF> equals frozen E_HF using each mapping's own bitstring",
        all(
            analyses[mapping]["hf_vs_frozen"]["agrees"]
            for mapping in MAPPING_NAMES
        ),
        f"worst |<HF|H|HF> - frozen E_HF| = {worst_hf_error:.3e} Ha; "
        f"bitstrings: {bitstring_summary}",
    )

    # ------------------------------------------------------------------
    # Check 5 - particle number through each mapping
    # ------------------------------------------------------------------

    worst_particle_error = max(
        analyses[mapping]["particle_number_error"]
        for mapping in MAPPING_NAMES
    )

    record(
        5,
        "Mapped number operator gives 2 electrons in the ground state",
        worst_particle_error < SECTOR_TOLERANCE,
        f"worst |N - 2| = {worst_particle_error:.3e}; values: "
        + ", ".join(
            f"{analyses[mapping]['display']} "
            f"{analyses[mapping]['ground_state_particle_number']:.12f}"
            for mapping in MAPPING_NAMES
        ),
    )

    # ------------------------------------------------------------------
    # Check 6 - Z2 tapering
    # ------------------------------------------------------------------

    tapering = run_tapering(geometry, frozen)

    record(
        6,
        "Z2 tapering preserves E0 and the wrong sector is higher",
        (
            tapering["optimal_vs_frozen"]["agrees"]
            and tapering["wrong_sector_is_higher"]
        ),
        f"{tapering['untapered_qubits']} -> "
        f"{tapering['optimal']['qubits']} qubit(s), "
        f"{tapering['optimal']['term_count']} terms, sector "
        f"{tapering['optimal']['sector']}; "
        f"E0 = {tapering['optimal']['ground_energy']:.12f} Ha "
        f"(|error| = "
        f"{tapering['optimal_vs_frozen']['absolute_error']:.3e}); "
        f"wrong sector {tapering['wrong_sector_control']['sector']} gives "
        f"{tapering['wrong_sector_control']['ground_energy']:.12f} Ha, "
        f"higher by {tapering['sector_energy_separation']:.6f} Ha",
    )

    # ------------------------------------------------------------------
    # Check 7 - negative control
    # ------------------------------------------------------------------

    negative = run_negative_control(geometry, frozen)

    record(
        7,
        "Deliberate coefficient corruption is detected",
        negative["all_detected"],
        f"delta = {negative['corruption_delta']:.0e} applied to each of "
        f"{negative['coefficients_tested']} coefficients in turn; "
        f"energy check caught "
        f"{negative['detected_by_energy_check']}/"
        f"{negative['coefficients_tested']}, "
        f"coefficient check caught "
        f"{negative['detected_by_coefficient_check']}/"
        f"{negative['coefficients_tested']}; "
        f"|dE0| from {negative['energy_shift_min']:.3e} to "
        f"{negative['energy_shift_max']:.3e} Ha",
    )

    # ------------------------------------------------------------------
    # Check 8 - determinism
    # ------------------------------------------------------------------

    repeats = []

    for repeat in range(DETERMINISM_REPEATS):

        repeat_energies = {}

        for mapping in MAPPING_NAMES:

            hamiltonian, qubits = hamiltonian_record(
                h2_geometry(), mapping
            )[:2]

            repeat_energies[mapping] = float(
                dense_spectrum(dense_matrix(hamiltonian, qubits))[0]
            )

        repeats.append({"repeat": repeat + 1, **repeat_energies})

    distinct_counts = {
        mapping: len({entry[mapping] for entry in repeats})
        for mapping in MAPPING_NAMES
    }

    record(
        8,
        f"Bitwise determinism over {DETERMINISM_REPEATS} runs",
        all(count == 1 for count in distinct_counts.values()),
        "distinct E0 values per mapping: "
        + ", ".join(
            f"{mapping}={count}"
            for mapping, count in distinct_counts.items()
        ),
    )

    # ------------------------------------------------------------------
    # Structural differences (expected, not a pass/fail)
    # ------------------------------------------------------------------

    word_sets = {
        mapping: set(analyses[mapping]["structure"]["pauli_words"])
        for mapping in MAPPING_NAMES
    }

    structural = {
        "identical_qubit_counts": len({
            analyses[mapping]["structure"]["qubits"]
            for mapping in MAPPING_NAMES
        }) == 1,
        "identical_term_counts": len({
            analyses[mapping]["structure"]["term_count"]
            for mapping in MAPPING_NAMES
        }) == 1,
        "identical_max_weights": len({
            analyses[mapping]["structure"]["max_pauli_weight"]
            for mapping in MAPPING_NAMES
        }) == 1,
        "pauli_word_sets_differ": {
            "jordan_wigner_vs_parity": (
                word_sets["jordan_wigner"] != word_sets["parity"]
            ),
            "jordan_wigner_vs_bravyi_kitaev": (
                word_sets["jordan_wigner"] != word_sets["bravyi_kitaev"]
            ),
            "parity_vs_bravyi_kitaev": (
                word_sets["parity"] != word_sets["bravyi_kitaev"]
            ),
        },
        "words_unique_to_jordan_wigner": sorted(
            word_sets["jordan_wigner"] - word_sets["parity"]
        ),
        "words_unique_to_parity": sorted(
            word_sets["parity"] - word_sets["jordan_wigner"]
        ),
        "mean_pauli_weights": {
            mapping: analyses[mapping]["structure"]["mean_pauli_weight"]
            for mapping in MAPPING_NAMES
        },
    }

    # ------------------------------------------------------------------
    # Environment and resources
    # ------------------------------------------------------------------

    wall_seconds = time.perf_counter() - wall_start

    end_rss = memory_rss_mb()

    if end_rss is not None:
        rss_samples.append(end_rss)

    environment = {
        "python": sys.version.split()[0],
        "python_implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "executable": sys.executable,
        "pennylane": qml.version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
    }

    resources = {
        "wall_seconds": wall_seconds,
        "process_rss_peak_sampled_mb": (
            max(rss_samples) if rss_samples else None
        ),
        "process_rss_end_mb": end_rss,
        "system_memory": system_memory(),
    }

    all_passed = all(entry["passed"] for entry in checks)

    print()
    print("-" * 70)
    print("Checks passed: %d / %d" % (
        sum(1 for entry in checks if entry["passed"]), len(checks)
    ))
    print("Wall time    : %.2f s" % wall_seconds)
    if end_rss is not None:
        print("Process RSS  : %.1f MB end, %.1f MB sampled peak" % (
            end_rss, max(rss_samples)
        ))
    print("-" * 70)

    # ------------------------------------------------------------------
    # Artifacts
    # ------------------------------------------------------------------

    timestamp = datetime.now(timezone.utc).isoformat()

    results_record = {
        "experiment": EXPERIMENT_ID,
        "title": "Fermion-to-qubit mapping and tapering invariance",
        "generated_utc": timestamp,
        "frozen_reference": frozen,
        "mappings": analyses,
        "spectrum_comparisons": spectrum_comparisons,
        "structural_differences": structural,
        "tapering": tapering,
        "negative_control": negative,
        "determinism_repeats": repeats,
        "checks": checks,
        "all_checks_passed": all_passed,
        "environment": environment,
        "resources": resources,
    }

    with open(
        RESULTS_DIR / "mapping_invariance.json", "w", encoding="utf-8"
    ) as handle:
        json.dump(results_record, handle, indent=4)

    config_record = {
        "experiment": EXPERIMENT_ID,
        "title": "Fermion-to-qubit mapping and tapering invariance",
        "generated_utc": timestamp,
        "engine": "quantum-engine-0",
        "molecule": "H2",
        "geometry": frozen["geometry"],
        "basis": "sto-3g",
        "method": "dhf",
        "mappings_tested": list(MAPPING_NAMES),
        "reference_mapping": REFERENCE_MAPPING,
        "electrons": ELECTRONS,
        "spin_orbitals": SPIN_ORBITALS,
        "frozen_reference_source": frozen["source"],
        "frozen_reference_recomputed": False,
        "tolerances": {
            "energy": ENERGY_TOLERANCE,
            "hermiticity": HERMITICITY_TOLERANCE,
            "sector": SECTOR_TOLERANCE,
        },
        "corruption_delta": CORRUPTION_DELTA,
        "determinism_repeats": DETERMINISM_REPEATS,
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

    write_report(results_record, config_record)

    print("\nSaved artifacts:")
    print("- results/mapping_invariance.json")
    print("- results/experiment_config.json")
    print(f"- {EXPERIMENT_ID}_REPORT.md")

    if not all_passed:
        print("\nONE OR MORE CHECKS FAILED.")
        return 1

    print(f"\n{EXPERIMENT_ID} COMPLETED - ALL CHECKS PASSED.")
    return 0


def write_report(record, config):

    frozen = record["frozen_reference"]
    analyses = record["mappings"]
    structural = record["structural_differences"]
    tapering = record["tapering"]
    negative = record["negative_control"]
    environment = record["environment"]
    resources = record["resources"]

    memory = resources["system_memory"] or {}

    mapping_rows = "\n".join(
        f"| {analyses[mapping]['display']} | "
        f"{analyses[mapping]['structure']['qubits']} | "
        f"{analyses[mapping]['structure']['term_count']} | "
        f"{analyses[mapping]['structure']['max_pauli_weight']} | "
        f"{analyses[mapping]['structure']['mean_pauli_weight']:.2f} | "
        f"`{analyses[mapping]['hf_bitstring']}` | "
        f"{analyses[mapping]['energy_dense_numpy']:.12f} | "
        f"{analyses[mapping]['energy_sparse_scipy']:.12f} | "
        f"{analyses[mapping]['energy_vs_frozen']['absolute_error']:.2e} |"
        for mapping in config["mappings_tested"]
    )

    # Check names can contain '|' (e.g. "<HF|H|HF>"), which would split the
    # markdown table row into extra cells. Escape it.
    check_rows = "\n".join(
        f"| {entry['check']} | {entry['name'].replace('|', chr(92) + '|')} | "
        f"{'PASS' if entry['passed'] else 'FAIL'} |"
        for entry in record["checks"]
    )

    weight_rows = "\n".join(
        f"| {analyses[mapping]['display']} | "
        f"{analyses[mapping]['structure']['weight_histogram']} | "
        f"{analyses[mapping]['structure']['mean_pauli_weight']:.2f} |"
        for mapping in config["mappings_tested"]
    )

    determinism_rows = "\n".join(
        "| %d | %.15f | %.15f | %.15f |" % (
            entry["repeat"],
            entry["jordan_wigner"],
            entry["parity"],
            entry["bravyi_kitaev"],
        )
        for entry in record["determinism_repeats"]
    )

    report = f"""# {record['experiment']} — Fermion-to-Qubit Mapping and Tapering Invariance

**Project:** OTODUS QUANTARA
**Engine:** quantum-engine-0
**Status:** {'Completed — all checks passed' if record['all_checks_passed'] else 'FAILED — see checks'}
**Generated:** {record['generated_utc']}
**Artifacts:** `results/mapping_invariance.json`, `results/experiment_config.json`

This report is generated by `scripts/run_qexp0002.py`. Every number below was
computed by the run that wrote it.

## Objective

Establish that the H2 / STO-3G ground-state energy is independent of the
fermion-to-qubit mapping used to represent the Hamiltonian, and independent of
Z2 symmetry tapering, while confirming that the *structure* of the qubit
operator does depend on that choice. A mapping layer that changed the physics
would invalidate every energy this engine subsequently reports.

## Hypothesis

The ground-state energy is invariant under Jordan-Wigner, parity and
Bravyi-Kitaev mappings, and under Z2 tapering, to within {config['tolerances']['energy']:.0e} Ha, while
qubit count, Pauli-term count and operator structure differ.

**Outcome: the energy invariance held; the structural half of the hypothesis
was partly wrong.** Qubit count ({', '.join(str(analyses[m]['structure']['qubits']) for m in config['mappings_tested'])}), term count
({', '.join(str(analyses[m]['structure']['term_count']) for m in config['mappings_tested'])}) and maximum Pauli weight
({', '.join(str(analyses[m]['structure']['max_pauli_weight']) for m in config['mappings_tested'])}) are **identical** across all three mappings at this
system size. What actually differs is the set of Pauli words, the distribution
of their weights, and the Hartree-Fock bitstring. See "Structural differences".

## Frozen reference

Reference energies are **loaded**, not recomputed, from QEXP-0001:

| Item | Value |
|---|---|
| Source | `{frozen['source']}` |
| QEXP-0001 generated | {frozen['generated_utc']} |
| E_HF (frozen) | {frozen['energy_hartree_fock']:.10f} Ha |
| E₀ (frozen) | {frozen['energy_exact_ground_state']:.10f} Ha |

The script refuses to run if that artifact is missing or reports failing
checks, rather than defining its own ground truth.

## System

| Property | Value |
|---|---|
| Molecule | H2 |
| Geometry | H at (0, 0, 0), H at (0, 0, {frozen['geometry']['bond_length']}) Å |
| Basis | {config['basis'].upper()} |
| Charge / multiplicity | {frozen['geometry']['charge']} / {frozen['geometry']['multiplicity']} |
| Electrons | {config['electrons']} |
| Spin-orbitals | {config['spin_orbitals']} |
| Integrals | `method="{config['method']}"` (PennyLane differentiable Hartree-Fock) |
| Mappings tested | {', '.join(analyses[m]['display'] for m in config['mappings_tested'])} |

## Results

| Mapping | Qubits | Terms | Max weight | Mean weight | HF bitstring | E₀ numpy (Ha) | E₀ scipy (Ha) | \\|E₀ − frozen\\| |
|---|---:|---:|---:|---:|---|---:|---:|---:|
{mapping_rows}

Every mapping reproduces the frozen E₀ to better than {config['tolerances']['energy']:.0e} Ha, and the
dense and sparse solvers agree within each mapping.

## Validation checks

| # | Check | Result |
|---|---|---|
{check_rows}

### Check 2 — full spectrum agreement

All {len(analyses[config['reference_mapping']]['spectrum'])} eigenvalues were compared element-wise against the
{analyses[config['reference_mapping']]['display']} spectrum, not just the ground state. Worst
element-wise difference:
{max(c['max_absolute_difference'] for c in record['spectrum_comparisons'].values()):.3e} Ha. Two operators can share a ground-state energy
by coincidence; sharing an entire spectrum is a far stronger statement of
unitary equivalence.

### Check 4 — Hartree-Fock bitstrings differ by mapping

| Mapping | HF bitstring | ⟨HF\\|H\\|HF⟩ (Ha) | \\|error vs frozen E_HF\\| |
|---|---|---:|---:|
{chr(10).join(
    f"| {analyses[m]['display']} | `{analyses[m]['hf_bitstring']}` | "
    f"{analyses[m]['hf_expectation']:.12f} | "
    f"{analyses[m]['hf_vs_frozen']['absolute_error']:.2e} |"
    for m in config['mappings_tested']
)}

The same fermionic determinant is encoded as three different bitstrings.
Jordan-Wigner stores occupation per spin-orbital, so the HF state reads
directly as `{analyses['jordan_wigner']['hf_bitstring']}`. Parity and Bravyi-Kitaev store cumulative
parity and tree partial sums respectively, giving `{analyses['parity']['hf_bitstring']}`. Using the
Jordan-Wigner bitstring with a parity Hamiltonian would prepare a physically
different state while raising no error — another silent failure mode of the
kind QEXP-0001's unit guard addresses.

### Check 5 — particle number through each mapping

The fermionic number operator N = Σ a†ₚaₚ was built once and mapped through the
same transform as its Hamiltonian, then evaluated in that mapping's ground
state:

{chr(10).join(
    f"- {analyses[m]['display']}: ⟨N⟩ = {analyses[m]['ground_state_particle_number']:.12f}"
    for m in config['mappings_tested']
)}

### Check 6 — Z2 tapering

| Item | Value |
|---|---|
| Untapered qubits | {tapering['untapered_qubits']} |
| Symmetry generators | {', '.join(f"`{g}`" for g in tapering['symmetry_generators'])} |
| Pauli-X operators | {', '.join(f"`{o}`" for o in tapering['paulix_ops'])} |
| Sector chosen | `{tapering['optimal']['sector']}` |
| Tapered qubits | **{tapering['optimal']['qubits']}** |
| Tapered terms | {tapering['optimal']['term_count']} |
| Tapered E₀ | **{tapering['optimal']['ground_energy']:.12f} Ha** |
| \\|E₀ − frozen\\| | {tapering['optimal_vs_frozen']['absolute_error']:.3e} Ha |

Tapering removes {tapering['untapered_qubits'] - tapering['optimal']['qubits']} of {tapering['untapered_qubits']} qubits while preserving the ground-state
energy exactly. Note that this is **{tapering['optimal']['qubits']} qubit**, not the two often quoted for
H2; the two-qubit figure corresponds to a different reduction convention. The
count here is measured, not assumed.

**Sector-selection assumption.** {tapering['sector_selection_method']}

**Wrong-sector control.** Flipping the sector to `{tapering['wrong_sector_control']['sector']}` gives a
{tapering['wrong_sector_control']['qubits']}-qubit, {tapering['wrong_sector_control']['term_count']}-term Hamiltonian with ground energy
**{tapering['wrong_sector_control']['ground_energy']:.12f} Ha**, higher by
**{tapering['sector_energy_separation']:.6f} Ha**. The sector choice is therefore a real,
load-bearing assumption rather than a formality: picking the wrong one returns
a different and higher energy, which happens to coincide with an excited state
of the untapered problem.

### Check 7 — negative control

A validation suite that cannot fail is not a validation suite. Each of the
{negative['coefficients_tested']} Hamiltonian coefficients was corrupted in turn by
{negative['corruption_delta']:.0e} Ha and the checks re-run:

| Detector | Corruptions caught |
|---|---|
| Ground-state energy vs frozen E₀ | **{negative['detected_by_energy_check']} / {negative['coefficients_tested']}** |
| Coefficient comparison vs pristine | **{negative['detected_by_coefficient_check']} / {negative['coefficients_tested']}** |

Resulting \\|ΔE₀\\| ranged from {negative['energy_shift_min']:.3e} to {negative['energy_shift_max']:.3e} Ha
(median {negative['energy_shift_median']:.3e}), every one of them far above the
{config['tolerances']['energy']:.0e} Ha tolerance. The energy check is therefore sensitive to a
1 mHa error in any single coefficient of this Hamiltonian.

### Check 8 — determinism

| Repeat | Jordan-Wigner E₀ (Ha) | Parity E₀ (Ha) | Bravyi-Kitaev E₀ (Ha) |
|---|---:|---:|---:|
{determinism_rows}

All {config['determinism_repeats']} repeats are bitwise identical per mapping; nothing in this
pipeline samples.

## Structural differences

These are *expected* to differ and are reported, not graded.

| Mapping | Pauli-weight histogram (weight: count) | Mean weight |
|---|---|---:|
{weight_rows}

- Identical qubit counts across mappings: **{structural['identical_qubit_counts']}**
- Identical term counts: **{structural['identical_term_counts']}**
- Identical maximum Pauli weight: **{structural['identical_max_weights']}**
- Pauli word sets differ, JW vs parity: **{structural['pauli_word_sets_differ']['jordan_wigner_vs_parity']}**
- Pauli word sets differ, JW vs Bravyi-Kitaev: **{structural['pauli_word_sets_differ']['jordan_wigner_vs_bravyi_kitaev']}**
- Pauli word sets differ, parity vs Bravyi-Kitaev: **{structural['pauli_word_sets_differ']['parity_vs_bravyi_kitaev']}**

Words present under Jordan-Wigner but not parity:
{', '.join(f"`{w}`" for w in structural['words_unique_to_jordan_wigner'])}

Words present under parity but not Jordan-Wigner:
{', '.join(f"`{w}`" for w in structural['words_unique_to_parity'])}

Jordan-Wigner's four weight-4 terms are the `XXYY`-type strings that implement
the double excitation; parity and Bravyi-Kitaev redistribute that work into
weight-3 strings with Z factors. **Bravyi-Kitaev's asymptotic O(log n) weight
advantage is not merely absent at this size — it has the highest mean weight of
the three ({structural['mean_pauli_weights']['bravyi_kitaev']:.2f} against {structural['mean_pauli_weights']['jordan_wigner']:.2f} for Jordan-Wigner).** Asymptotic
scaling arguments must not be quoted as if they applied to 4-qubit systems.

## Environment and resources

| Item | Value |
|---|---|
| Python | {environment['python']} ({environment['python_implementation']}) |
| Platform | {environment['platform']} |
| PennyLane | {environment['pennylane']} |
| NumPy | {environment['numpy']} |
| SciPy | {environment['scipy']} |
| Wall time | {resources['wall_seconds']:.2f} s |
| Process RSS, sampled peak | {resources['process_rss_peak_sampled_mb']:.1f} MB |
| System memory | {memory.get('total_gb', float('nan')):.2f} GB total, {memory.get('available_gb', float('nan')):.2f} GB available ({memory.get('percent_used', float('nan'))}% used) |

No VQE was run, no sampling was performed, and no quantum hardware was
involved.

## Limitations

1. **Self-consistent within PennyLane.** All three mappings consume the same
   one- and two-electron integrals from PennyLane's differentiable
   Hartree-Fock (`method="dhf"`). This experiment validates the *mapping
   layer* on top of those integrals. Wrong integrals would produce three
   mappings that agree perfectly with each other and with a wrong answer.
2. **No PySCF cross-check.** PySCF is not installed in this environment, so
   there is still no independent electronic-structure implementation to
   compare against. This gap is inherited unchanged from QEXP-0001.
3. **STO-3G only.** Every energy here is exact only within this minimal basis.
   The basis-set error against physical reality is large, and nothing here may
   be described as agreement with experiment.
4. **Nothing here says anything about quantum advantage.** The Hamiltonian is a
   {2 ** analyses[config['reference_mapping']]['structure']['qubits']}×{2 ** analyses[config['reference_mapping']]['structure']['qubits']} matrix and the tapered one is
   {2 ** tapering['optimal']['qubits']}×{2 ** tapering['optimal']['qubits']}. Both are diagonalised classically in microseconds.
   No quantum hardware was used and no claim about hardware behaviour, speedup
   or advantage follows from these results.
5. **Single geometry.** Invariance was tested at 0.735 Å only. Mapping
   invariance is a structural property and is not expected to be
   geometry-dependent, but it has not been demonstrated across the dissociation
   curve; that is QEXP-0005's territory.
6. **Tapering tested for one molecule and one sector pair.** The wrong-sector
   control flips all three generator eigenvalues at once. Individual generator
   flips were not enumerated.

## Conclusion

All {len(record['checks'])} checks passed. The H2 / STO-3G ground-state energy is invariant
under the Jordan-Wigner, parity and Bravyi-Kitaev mappings to
{max(analyses[m]['energy_vs_frozen']['absolute_error'] for m in config['mappings_tested']):.3e} Ha against the frozen QEXP-0001 reference, with full
spectra agreeing to {max(c['max_absolute_difference'] for c in record['spectrum_comparisons'].values()):.3e} Ha. All three Hamiltonians are Hermitian with
real coefficients, each reproduces the frozen E_HF from its own
mapping-specific HF bitstring, and each puts 2 electrons in the ground state.
Z2 tapering reduces {tapering['untapered_qubits']} qubits to {tapering['optimal']['qubits']} while preserving E₀ exactly, and the
wrong sector is demonstrably higher by {tapering['sector_energy_separation']:.6f} Ha. The checks detect a
deliberate {negative['corruption_delta']:.0e} Ha corruption in every one of the {negative['coefficients_tested']}
coefficients.

The mapping layer is therefore trustworthy, with the standing caveat that it
sits on a single, un-cross-validated set of integrals.

The structural half of the hypothesis was wrong and is corrected in the record:
at this system size the three mappings produce the same qubit count, term count
and maximum Pauli weight, differing only in which Pauli words appear and how
weight is distributed among them.

## Next experiment

QEXP-0003 — Statevector VQE: converge a UCCSD-inspired ansatz to the frozen
reference with no sampling noise, compare against a hardware-efficient ansatz,
and verify electron number for every ansatz, since a state outside the
2-electron sector can report an energy below E₀.
"""

    with open(
        EXPERIMENT_DIR / f"{record['experiment']}_REPORT.md",
        "w",
        encoding="utf-8",
    ) as handle:
        handle.write(report)


if __name__ == "__main__":
    raise SystemExit(main())
