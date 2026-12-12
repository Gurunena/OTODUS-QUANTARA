"""QEXP-0006 tests - shot-count dependence of the noisy-VQE ceiling.

Plain asserts; pytest is not installed in this environment and nothing may be
installed. Run directly:

    .venv\\Scripts\\python.exe quantum-engine-0/tests/test_qexp0006.py

The tests that matter most here are the ones that pin down *why* the
pre-registered prediction A1 failed: that per-gate depolarising noise does not
attenuate every Pauli term by the same factor, and therefore does move the
minimiser. That finding corrects QEXP-0005, so it is locked in rather than
left to a report paragraph.
"""

from pathlib import Path
import json
import sys

import numpy as np

ENGINE_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT_DIR = ENGINE_ROOT / "experiments" / "QEXP-0006-shot-dependence"

for _folder in ("chemistry", "hamiltonian", "circuits", "simulators", "vqe"):
    _path = str(ENGINE_ROOT / _folder)
    if _path not in sys.path:
        sys.path.insert(0, _path)

_scripts = str(EXPERIMENT_DIR / "scripts")
if _scripts not in sys.path:
    sys.path.insert(0, _scripts)

import run_qexp0006 as q6  # noqa: E402

import pennylane as qml  # noqa: E402

from ansatz import (  # noqa: E402
    SMALL_RANDOM_INIT,
    UCCSD_TIED,
    gate_level_ansatz,
    gate_shift_rule,
    initial_parameters,
)
from optimizer import (  # noqa: E402
    run_adam_parameter_shift,
    run_spsa,
)
from molecular_geometry import h2_geometry  # noqa: E402
from molecular_hamiltonian import build_mapped_hamiltonian  # noqa: E402
from noise_models import NOISELESS, NoiseSetting  # noqa: E402


# ---------------------------------------------------------------------------
# Shared fixtures, built once
# ---------------------------------------------------------------------------

HAMILTONIAN, QUBITS = build_mapped_hamiltonian(h2_geometry(), "jordan_wigner")
HF_STATE = qml.qchem.hf_state(2, QUBITS)
APPLY_ANSATZ, _GATE_KINDS, FREE_TO_GATE, _LABEL = gate_level_ansatz(
    UCCSD_TIED, QUBITS, HF_STATE
)
FREE_TO_GATE = np.asarray(FREE_TO_GATE, dtype=float)
OPTIMUM = q6.q5.exact_optimum(HAMILTONIAN, QUBITS, HF_STATE)


# ---------------------------------------------------------------------------
# Design: the grid must stay reusable against QEXP-0005
# ---------------------------------------------------------------------------


def test_grid_has_the_preregistered_shape():
    settings = q6.noise_grid()

    assert len(settings) == 5, [s.label for s in settings]

    p2_values = sorted({s.p2 for s in settings})
    readout_values = sorted({s.readout for s in settings})

    assert p2_values == [0.0, 5e-3, 1e-2], p2_values
    assert readout_values == [0.0, 2e-2, 5e-2], readout_values

    combined = [s for s in settings if s.p2 > 0 and s.readout > 0]
    assert len(combined) == 1, "exactly one combined point was pre-registered"


def test_shot_counts_span_two_decades_and_include_the_reused_arm():
    assert q6.SHOT_COUNTS == (1_000, 10_000, 100_000)
    assert q6.REUSE_SHOTS in q6.SHOT_COUNTS


def test_seeds_are_the_first_ten_of_qexp0005():
    """Reuse is only exact if the seeds are literally the same ones."""

    assert len(q6.SEEDS) == 10
    assert tuple(q6.SEEDS) == tuple(q6.q5.SEEDS[:10])


def test_iteration_budgets_match_qexp0005():
    """A reused cell is only comparable if the budgets did not change."""

    assert q6.SPSA_ITERATIONS == q6.q5.SPSA_ITERATIONS
    assert q6.ADAM_ITERATIONS == q6.q5.ADAM_ITERATIONS
    assert q6.MONITOR_EVERY == q6.q5.MONITOR_EVERY

    assert q6.iterations_for(q6.q5.SPSA) == q6.SPSA_ITERATIONS
    assert q6.iterations_for(q6.q5.ADAM) == q6.ADAM_ITERATIONS


def test_grid_rates_exist_in_qexp0005_so_reuse_is_possible():
    """Every grid label except none must be findable in the QEXP-0005 runs."""

    index = q6.load_qexp0005_runs()
    if not index:
        return  # QEXP-0005 artifact absent; nothing to assert against

    labels = {key[0] for key in index}

    for setting in q6.noise_grid():
        assert setting.label in labels, (
            f"{setting.label} is not in QEXP-0005, so it cannot be reused"
        )


# ---------------------------------------------------------------------------
# Pauli weights and the attenuation measurement
# ---------------------------------------------------------------------------


def test_pauli_weight_counts_non_identity_factors():
    assert q6.pauli_weight(qml.PauliZ(0), QUBITS) == 1
    assert q6.pauli_weight(qml.PauliZ(0) @ qml.PauliZ(1), QUBITS) == 2
    assert q6.pauli_weight(
        qml.PauliY(0) @ qml.PauliX(1) @ qml.PauliX(2) @ qml.PauliY(3), QUBITS
    ) == 4
    assert q6.pauli_weight(qml.Identity(0), QUBITS) == 0


def test_noiseless_attenuation_is_exactly_one_everywhere():
    rows = q6.weight_resolved_attenuation(
        HAMILTONIAN, QUBITS, HF_STATE, [NOISELESS], OPTIMUM
    )

    entry = rows[NOISELESS.label]

    for weight, group in entry["by_weight"].items():
        assert abs(group["mean"] - 1.0) < 1e-12, (weight, group["mean"])
        assert group["spread"] < 1e-12, (weight, group["spread"])

    assert entry["uniform_spread"] < 1e-12


def test_readout_attenuation_is_exactly_one_minus_two_r_to_the_weight():
    """The textbook form, measured rather than assumed."""

    readout = 5e-2
    setting = NoiseSetting(label="r-test", readout=readout)

    rows = q6.weight_resolved_attenuation(
        HAMILTONIAN, QUBITS, HF_STATE, [setting], OPTIMUM
    )
    entry = rows["r-test"]

    for weight, group in entry["by_weight"].items():
        expected = (1.0 - 2.0 * readout) ** int(weight)
        assert abs(group["mean"] - expected) < 1e-12, (
            weight, group["mean"], expected
        )


def test_depolarising_attenuation_is_not_uniform():
    """This is the measurement that falsified prediction A1.

    QEXP-0005 argued that a depolarising channel multiplies every non-identity
    Pauli expectation by the same factor, making the noisy energy an affine
    map of the exact energy with an unchanged minimiser. That holds for a
    single *global* channel on the final state. The channel simulated here is
    inserted after every gate, so a term is attenuated by the noise in its own
    causal past and the factor depends on the term's weight.
    """

    setting = NoiseSetting(label="p2-test", p2=1e-2)

    rows = q6.weight_resolved_attenuation(
        HAMILTONIAN, QUBITS, HF_STATE, [setting], OPTIMUM
    )
    entry = rows["p2-test"]

    means = {
        int(weight): group["mean"]
        for weight, group in entry["by_weight"].items()
        if int(weight) > 0
    }

    assert len(means) >= 2, means

    # Heavier Pauli strings are attenuated more.
    ordered = [means[weight] for weight in sorted(means)]
    assert all(a > b for a, b in zip(ordered, ordered[1:])), means

    # And the spread across all terms is far from zero, which is exactly
    # what a uniform contraction would require.
    assert entry["uniform_spread"] > 1e-2, entry["uniform_spread"]


def test_attenuation_factors_rebuild_the_noisy_energy():
    settings = [NOISELESS, NoiseSetting(label="mix", p2=5e-3, readout=2e-2)]

    rows = q6.weight_resolved_attenuation(
        HAMILTONIAN, QUBITS, HF_STATE, settings, OPTIMUM
    )
    outcome = q6.check_attenuation_consistency(
        rows, HAMILTONIAN, QUBITS, HF_STATE, settings, OPTIMUM
    )

    assert outcome["passed"], outcome["offenders"]


# ---------------------------------------------------------------------------
# The analytic noisy optimum and the floors
# ---------------------------------------------------------------------------


def test_noiseless_noisy_optimum_is_the_exact_optimum():
    entry = q6.analytic_noisy_optimum(
        HAMILTONIAN, QUBITS, HF_STATE, NOISELESS, OPTIMUM
    )

    assert abs(entry["floor"]) < 1e-10, entry["floor"]
    assert entry["parameter_shift"] < 1e-6, entry["parameter_shift"]
    assert abs(entry["noisy_energy"] - OPTIMUM["energy"]) < 1e-10


def test_readout_noise_moves_the_minimiser():
    """Prediction A2, as a test."""

    setting = NoiseSetting(label="r-shift", readout=5e-2)
    entry = q6.analytic_noisy_optimum(
        HAMILTONIAN, QUBITS, HF_STATE, setting, OPTIMUM
    )

    assert entry["parameter_shift"] > 1e-3, entry["parameter_shift"]
    assert entry["floor"] > q6.FLOOR_TOLERANCE, entry["floor"]


def test_depolarising_noise_also_moves_the_minimiser():
    """Prediction A1, which did *not* hold. Locked in so it cannot regress.

    If a future change to the noise model made this pass again, the A1 result
    in the report would silently become wrong, so the failure is asserted.
    """

    setting = NoiseSetting(label="p2-shift", p2=1e-2)
    entry = q6.analytic_noisy_optimum(
        HAMILTONIAN, QUBITS, HF_STATE, setting, OPTIMUM
    )

    assert entry["parameter_shift"] > 1e-3, entry["parameter_shift"]
    assert entry["floor"] > q6.FLOOR_TOLERANCE, entry["floor"]


def test_the_floor_is_a_genuine_minimum_not_a_stalled_optimiser():
    settings = [
        NOISELESS,
        NoiseSetting(label="p2-min", p2=1e-2),
        NoiseSetting(label="r-min", readout=5e-2),
    ]

    optima = {
        setting.label: q6.analytic_noisy_optimum(
            HAMILTONIAN, QUBITS, HF_STATE, setting, OPTIMUM
        )
        for setting in settings
    }

    outcome = q6.check_noisy_optimum_is_minimum(
        HAMILTONIAN, QUBITS, HF_STATE, optima, settings, OPTIMUM
    )

    assert outcome["passed"], outcome["offenders"]


def test_floor_is_measured_against_the_noise_free_energy():
    """The floor must be the *exact* energy at the noisy optimum, not the
    noisy energy there - otherwise it would not be comparable to E0."""

    setting = NoiseSetting(label="p2-floor", p2=1e-2)
    entry = q6.analytic_noisy_optimum(
        HAMILTONIAN, QUBITS, HF_STATE, setting, OPTIMUM
    )

    assert entry["floor"] == entry["exact_energy_at_noisy_optimum"] \
        - OPTIMUM["energy"]

    # The noisy energy at that point is enormously larger than the floor,
    # which is the whole point of reporting both.
    assert abs(entry["noisy_energy"] - OPTIMUM["energy"]) > 100 * entry["floor"]


def test_depolarising_floor_is_small_against_the_reported_bias():
    """A1 failed, but it failed by a small margin relative to the bias.

    This is what keeps the QEXP-0005 *observation* intact while correcting its
    explanation, so it is worth asserting rather than asserting in prose.
    """

    setting = NoiseSetting(label="p2-scale", p2=1e-2)
    entry = q6.analytic_noisy_optimum(
        HAMILTONIAN, QUBITS, HF_STATE, setting, OPTIMUM
    )

    bias = abs(entry["noisy_energy"] - OPTIMUM["energy"])

    assert entry["floor"] / bias < 0.01, (entry["floor"], bias)


def test_every_floor_is_half_the_curvature_times_the_shift_squared():
    """The post-hoc relation that unified the floors, pinned down.

    floor = 1/2 * E'' * ||dtheta||^2, with one constant across channels. If a
    future change broke this, the report's central synthesis would be wrong
    while every individual number still looked plausible.
    """

    settings = [
        NoiseSetting(label="a", p2=5e-3),
        NoiseSetting(label="b", p2=1e-2),
        NoiseSetting(label="c", readout=5e-2),
        NoiseSetting(label="d", p2=5e-3, readout=2e-2),
    ]

    optima = {
        setting.label: q6.analytic_noisy_optimum(
            HAMILTONIAN, QUBITS, HF_STATE, setting, OPTIMUM
        )
        for setting in settings
    }

    outcome = q6.curvature_law(
        optima, HAMILTONIAN, QUBITS, HF_STATE, OPTIMUM
    )

    # One constant, across both channel types and a combined point.
    assert outcome["spread"] / outcome["mean_ratio"] < 1e-3, outcome

    # And that constant is half the second derivative of the exact energy.
    assert outcome["agreement"] < 1e-3, outcome

    # The relation must hold for readout and depolarising alike, which is the
    # point: the floor depends on the displacement, not on the channel.
    ratios = [row["ratio"] for row in outcome["rows"]]
    assert len(ratios) == len(settings)


def test_combined_floor_is_superadditive():
    """Two channels together damage the parameters by more than the sum.

    A consequence of floor going as the square of a displacement that adds
    roughly linearly. Asserted because it is the least intuitive claim the
    report makes.
    """

    alone_p2 = q6.analytic_noisy_optimum(
        HAMILTONIAN, QUBITS, HF_STATE,
        NoiseSetting(label="p", p2=5e-3), OPTIMUM,
    )
    alone_r = q6.analytic_noisy_optimum(
        HAMILTONIAN, QUBITS, HF_STATE,
        NoiseSetting(label="r", readout=2e-2), OPTIMUM,
    )
    together = q6.analytic_noisy_optimum(
        HAMILTONIAN, QUBITS, HF_STATE,
        NoiseSetting(label="pr", p2=5e-3, readout=2e-2), OPTIMUM,
    )

    assert together["floor"] > alone_p2["floor"] + alone_r["floor"], (
        alone_p2["floor"], alone_r["floor"], together["floor"]
    )

    # The displacements are near-collinear, so they add close to linearly.
    summed = alone_p2["parameter_shift"] + alone_r["parameter_shift"]
    assert abs(together["parameter_shift"] - summed) / summed < 0.10


# ---------------------------------------------------------------------------
# Bookkeeping
# ---------------------------------------------------------------------------


def test_parameter_distance_is_euclidean():
    assert q6.parameter_distance([0.0, 0.0], [3.0, 4.0]) == 5.0
    assert q6.parameter_distance([1.5, -2.0], [1.5, -2.0]) == 0.0


def test_enrich_run_attaches_both_distances():
    noisy_optima = {
        "x": {"free_parameters": [1.0, 1.0], "floor": 1.23e-4},
    }
    run = {
        "noise_label": "x",
        "final_parameters": [1.0, 2.0],
    }

    q6.enrich_run(run, {"free_parameters": [0.0, 2.0]}, noisy_optima)

    assert run["distance_to_exact_optimum"] == 1.0
    assert run["distance_to_noisy_optimum"] == 1.0
    assert run["predicted_floor"] == 1.23e-4


def test_cell_key_is_unique_per_cell():
    keys = {
        q6.cell_key(label, optimizer, shots)
        for label in ("a", "b")
        for optimizer in ("spsa", "adam")
        for shots in q6.SHOT_COUNTS
    }

    assert len(keys) == 2 * 2 * len(q6.SHOT_COUNTS)


def test_runs_match_bitwise_detects_a_changed_field():
    left = {key: 1.0 for key in q6.REUSE_COMPARISON_KEYS}
    right = dict(left)

    assert q6.runs_match_bitwise(left, right)["identical"]

    # One ULP, which is the smallest difference float64 can actually hold.
    # (1.0 + 1e-16 rounds straight back to 1.0, so it would test nothing.)
    right["exact_absolute_error"] = np.nextafter(1.0, 2.0)
    assert right["exact_absolute_error"] != 1.0

    outcome = q6.runs_match_bitwise(left, right)

    assert not outcome["identical"]
    assert outcome["mismatches"][0]["field"] == "exact_absolute_error"


def test_runs_match_bitwise_compares_parameter_lists_elementwise():
    left = {"final_parameters": [0.1, 0.2]}
    right = {"final_parameters": [0.1, 0.2000000000000001]}

    assert not q6.runs_match_bitwise(left, right)["identical"]


def test_shot_trend_reports_ratios_and_monotonicity():
    summaries = [
        {
            "noise_label": "x", "optimizer": "spsa", "shots_requested": shots,
            "exact_absolute_error": {"mean": value},
        }
        for shots, value in zip(q6.SHOT_COUNTS, (4.0, 2.0, 1.0))
    ]

    trend = q6.shot_trend(summaries, "x", "spsa", "exact_absolute_error")

    assert trend["monotone_improving"] is True
    assert abs(trend["ratio_1k_over_100k"] - 4.0) < 1e-12
    assert abs(trend["ratio_1k_over_10k"] - 2.0) < 1e-12


def test_shot_trend_flags_a_non_monotone_series():
    summaries = [
        {
            "noise_label": "x", "optimizer": "adam", "shots_requested": shots,
            "exact_absolute_error": {"mean": value},
        }
        for shots, value in zip(q6.SHOT_COUNTS, (1.0, 2.0, 1.0))
    ]

    trend = q6.shot_trend(summaries, "x", "adam", "exact_absolute_error")

    assert trend["monotone_improving"] is False


def test_shot_trend_survives_a_missing_cell():
    summaries = [
        {
            "noise_label": "x", "optimizer": "spsa",
            "shots_requested": q6.SHOT_COUNTS[0],
            "exact_absolute_error": {"mean": 1.0},
        }
    ]

    trend = q6.shot_trend(summaries, "x", "spsa", "exact_absolute_error")

    assert trend["monotone_improving"] is None
    assert trend["ratio_1k_over_100k"] is None


def test_run_accounting_notices_a_missing_cell():
    settings = q6.noise_grid()
    outcome = q6.check_run_accounting([], settings)

    assert not outcome["passed"]
    assert outcome["expected_runs"] == (
        len(settings) * len(q6.OPTIMIZERS) * len(q6.SHOT_COUNTS)
        * len(q6.SEEDS)
    )
    assert len(outcome["missing_cells"]) == outcome["expected_cells"]


def test_reuse_check_fails_when_verification_was_skipped():
    outcome = q6.check_reuse_verification(
        {"skipped": True, "skip_reason": "nothing to verify"}
    )

    assert not outcome["passed"], (
        "unverified reuse must never be treated as verified"
    )


def test_reuse_check_fails_on_a_partial_match():
    outcome = q6.check_reuse_verification({
        "cell": "x", "runs_compared": 10, "identical_runs": 9,
        "mismatches": [{"run_id": "x"}], "skipped": False,
    })

    assert not outcome["passed"]


def test_loader_refuses_an_artifact_with_failing_checks(tmp_path=None):
    """Reuse from a run whose own checks failed must not be allowed."""

    original = q6.QEXP0005_RESULTS
    scratch = EXPERIMENT_DIR / "results" / "_test_bad_artifact.json"

    try:
        scratch.parent.mkdir(parents=True, exist_ok=True)
        scratch.write_text(
            json.dumps({
                "experiment": "QEXP-0005",
                "all_checks_passed": False,
                "runs": [{"noise_label": "x", "optimizer": "spsa",
                          "shots_requested": 1, "seed": 1}],
            }),
            encoding="utf-8",
        )
        q6.QEXP0005_RESULTS = scratch
        assert q6.load_qexp0005_runs() == {}
    finally:
        q6.QEXP0005_RESULTS = original
        if scratch.is_file():
            scratch.unlink()


# ---------------------------------------------------------------------------
# Artifacts
# ---------------------------------------------------------------------------


def test_artifact_preregistration_names_its_open_predictions():
    path = EXPERIMENT_DIR / "PREREGISTRATION.md"

    assert path.is_file(), path

    text = path.read_text(encoding="utf-8")

    for marker in ("A1", "A2", "S1", "S2", "S3", "S4"):
        assert marker in text, marker

    assert "Falsified if" in text, (
        "every prediction must say what would falsify it"
    )
    assert "Genuinely open" in text


def test_artifact_report_states_the_limitations_and_makes_no_claims():
    path = EXPERIMENT_DIR / "QEXP-0006_REPORT.md"

    if not path.is_file():
        return  # the sweep has not been run yet

    text = path.read_text(encoding="utf-8").lower()

    assert "simulated" in text
    assert "not a calibrated model of any real device" in text
    assert "no quantum advantage" in text
    assert "limitations" in text

    for forbidden in ("outperform", "faster than classical", "speedup over"):
        assert forbidden not in text, forbidden


def test_artifact_report_records_the_a1_outcome_honestly():
    path = EXPERIMENT_DIR / "QEXP-0006_REPORT.md"

    if not path.is_file():
        return

    text = path.read_text(encoding="utf-8")
    results = EXPERIMENT_DIR / "results" / q6.RESULTS_JSON

    if not results.is_file():
        return

    record = json.loads(results.read_text(encoding="utf-8"))
    passed = record["predictions"]["depolarising_floor"]["passed"]

    if passed:
        assert "A1 held" in text
    else:
        assert "A1 was falsified" in text, (
            "a falsified prediction must be stated as such"
        )
        assert "not held" in text


def test_artifact_floors_csv_covers_every_setting():
    path = EXPERIMENT_DIR / "results" / "noisy_optima_floors.csv"

    if not path.is_file():
        return

    lines = [
        line for line in path.read_text(encoding="utf-8").splitlines() if line
    ]

    # Header plus the grid plus the analytic-only auxiliary point.
    assert len(lines) >= 1 + len(q6.noise_grid()), lines


def test_artifact_every_run_is_recorded():
    results = EXPERIMENT_DIR / "results" / q6.RESULTS_JSON

    if not results.is_file():
        return

    record = json.loads(results.read_text(encoding="utf-8"))
    accounting = record["check_details"]["accounting"]

    assert accounting["actual_runs"] == len(record["runs"])

    # Distributions, not best-of-N: every cell keeps all its seeds.
    for entry in record["summaries"]:
        assert entry["runs"] > 1, entry["noise_label"]


# ---------------------------------------------------------------------------
# Why SPSA stops short of the noisy optimum
#
# Added after the sweep, in answer to the open question the first version of
# the report left. That version also described the effect backwards - it
# called the end points "past" the noisy optimum when SPSA in fact stops
# short of it - so the direction is pinned down here rather than left to
# prose that could drift back.
# ---------------------------------------------------------------------------


def _results():
    """The sweep artifact, or None when it has not been produced yet."""

    path = EXPERIMENT_DIR / "results" / q6.RESULTS_JSON

    if not path.is_file():
        return None

    record = json.loads(path.read_text(encoding="utf-8"))

    if "shortfall_law" not in record:
        record["shortfall_law"] = q6.shortfall_law(record)

    return record


def test_initial_parameters_start_below_the_noisy_optimum():
    """Why stopping short can be mistaken for overshooting.

    theta_0 starts near zero and climbs. Every noisy optimum lies above the
    start and below the noise-free optimum, so a run that stops short of its
    noisy optimum ends up *further* from the noise-free optimum than the
    floor allows. Measuring only the distance to the noise-free optimum
    therefore reads a shortfall as an overshoot.
    """

    record = _results()
    if record is None:
        return

    noise_free = record["optimum"]["free_parameters"][0]
    starts = [
        float(np.asarray(
            initial_parameters(SMALL_RANDOM_INIT, 2, seed), dtype=float
        )[0])
        for seed in record["seeds"]
    ]

    for label, entry in record["noisy_optima"].items():
        if label == NOISELESS.label:
            continue

        noisy = entry["free_parameters"][0]

        assert noisy < noise_free, (
            f"{label}: noisy optimum {noisy} is not below the noise-free "
            f"optimum {noise_free}; the geometry the section relies on has "
            f"changed"
        )

        below = sum(1 for value in starts if value < noisy)
        assert below >= 9, (
            f"{label}: only {below}/{len(starts)} seeds start below the "
            f"noisy optimum, so 'stopping short' is not well defined here"
        )


def test_spsa_stops_short_of_the_noisy_optimum_in_every_cell():
    """The effect, stated in the direction the data actually supports."""

    record = _results()
    if record is None:
        return

    # The auxiliary readout point exists only to give S4 a comparison and is
    # never optimised, so it has no runs to measure travel on.
    optimised = {setting.label for setting in q6.noise_grid()}

    for label in record["noisy_optima"]:
        if label == NOISELESS.label or label not in optimised:
            continue

        for shots in q6.SHOT_COUNTS:
            fractions = [
                q6.travel_fraction(run, record["noisy_optima"])
                for run in record["runs"]
                if run["noise_label"] == label
                and run["optimizer"] == "spsa"
                and run["shots_requested"] == shots
            ]
            assert fractions, f"no spsa runs for {label} at {shots} shots"

            median = float(np.median(fractions))
            assert median < 1.0, (
                f"{label} / spsa / {shots}: median travel fraction {median} "
                f"is not short of the noisy optimum"
            )


def test_adam_shows_no_systematic_shortfall():
    """Scale invariance, measured in the sweep rather than asserted.

    Adam divides the gradient by sqrt(v_hat), so attenuating the energy scale
    leaves its update unchanged. Its end points should scatter either side of
    the noisy optimum instead of falling short of it.
    """

    record = _results()
    if record is None:
        return

    travel = record["shortfall_law"]["travel"]

    spsa_short = travel["spsa"]["fraction_short"]
    adam_short = travel["adam"]["fraction_short"]

    assert spsa_short > 0.75, (
        f"spsa falls short in only {spsa_short:.1%} of runs; the finding the "
        f"section rests on has changed"
    )
    assert 0.35 < adam_short < 0.65, (
        f"adam falls short in {adam_short:.1%} of runs, which is not the "
        f"coin flip scale invariance predicts"
    )
    assert spsa_short - adam_short > 0.25, (
        "spsa and adam no longer differ in the way their step rules predict"
    )


def test_shortfall_is_monotone_in_the_noisy_curvature():
    """The flatter the noisy surface, the further short SPSA stops.

    Checked as a rank relationship, which is what ten seeds per cell can
    support. The underlying prediction, prod_k (1 - a_k * H_noisy), has no
    fitted parameter.
    """

    record = _results()
    if record is None:
        return

    pairs = sorted(
        (row["second_derivative"], row["spsa_shortfall"])
        for row in record["shortfall_law"]["rows"]
        if row["spsa_shortfall"] is not None
    )

    shortfalls = [shortfall for _, shortfall in pairs]

    assert shortfalls == sorted(shortfalls, reverse=True), (
        f"shortfall is not monotone in the noisy curvature: {pairs}"
    )

    law = record["shortfall_law"]
    assert law["spsa_shortfall_against_curvature"] < -0.9, law
    assert law["predicted_against_spsa"] > 0.9, law

    # Adam is the control: scale invariance means no relationship at all.
    assert abs(law["adam_shortfall_against_curvature"]) < 0.5, law


def test_noisy_curvature_is_below_the_noise_free_curvature():
    """Noise flattens the surface SPSA's step rule sees.

    This is the quantity that makes a fixed gain schedule cover less ground,
    so it is measured rather than taken on trust.
    """

    record = _results()
    if record is None:
        return

    rows = {
        row["noise_label"]: row
        for row in record["shortfall_law"]["rows"]
    }

    noiseless = rows[NOISELESS.label]["second_derivative"]

    # The noise-free curvature must agree with the one the floor relation
    # already uses, or the two sections are describing different surfaces.
    assert abs(
        noiseless - 2.0 * record["curvature_law"]["half_second_derivative"]
    ) < 1e-6, (noiseless, record["curvature_law"])

    for label, row in rows.items():
        if label == NOISELESS.label:
            continue
        assert row["second_derivative"] < noiseless, (
            f"{label}: noisy curvature {row['second_derivative']} is not "
            f"below the noise-free {noiseless}"
        )


def test_spsa_step_is_linear_in_the_objective_scale():
    """The mechanism, at the level of the update rule.

    Multiplying the objective by a constant multiplies SPSA's gradient
    estimate, and so its step, by that constant. On a quadratic the remaining
    distance after N steps is prod_k (1 - a_k * curvature), so scaling the
    objective is interchangeable with scaling the curvature. That is what
    makes an attenuated energy surface cost travel.
    """

    curvature = 0.8
    target = np.array([1.0, 0.0])
    start = np.array([0.0, 0.0])

    class Quadratic:
        """The smallest estimator run_spsa accepts: exact, no sampling."""

        def __init__(self, scale):
            self.scale = scale
            self.total_shots = 0
            self.evaluations = 0

        def energy(self, gate_parameters):
            offset = np.asarray(gate_parameters, dtype=float) - target
            return self.scale * 0.5 * curvature * float(offset @ offset)

        def energies(self, batch):
            return [self.energy(point) for point in batch]

    gains = q6.spsa_gains(300)

    for scale in (1.0, 2.0):
        outcome = run_spsa(Quadratic(scale), start, np.eye(2), 300, seed=11)

        shortfall = abs(
            float(outcome["parameters"][0]) - target[0]
        ) / abs(start[0] - target[0])

        predicted = float(np.prod(1.0 - gains * scale * curvature))

        assert abs(shortfall - predicted) < 0.3 * predicted, (
            f"scale {scale}: shortfall {shortfall} is not the contraction "
            f"product {predicted}; the step is not linear in the objective "
            f"scale as the report claims"
        )


def test_adam_update_is_invariant_to_the_objective_scale():
    """The other half of the mechanism.

    Adam divides the gradient by sqrt(v_hat), so a constant factor very
    nearly cancels, which is why attenuation costs Adam no travel and costs
    SPSA travel.

    The cancellation is not exact: the update is
    `m_hat / (sqrt(v_hat) + eps)`, and scaling the gradient by s gives
    `s * m_hat / (s * sqrt(v_hat) + eps)`. The `eps = 1e-08` survives, so a
    7x scaling leaves a residual of order 1e-08 per step. That is six orders
    of magnitude below the shortfalls this section is about, but it is a real
    difference and the tolerance says so rather than claiming exact
    invariance.
    """

    class Scaled:
        def __init__(self, scale):
            self.scale = scale
            self.total_shots = 0
            self.evaluations = 0

        def energy(self, gate_parameters):
            values = np.asarray(gate_parameters, dtype=float)
            return self.scale * float(np.sum(np.cos(values)))

        def energies(self, batch):
            return [self.energy(point) for point in batch]

    rules = [gate_shift_rule(kind) for kind in _GATE_KINDS]
    start = np.array([0.05, -0.02])

    plain = run_adam_parameter_shift(
        Scaled(1.0), start, FREE_TO_GATE, rules, 25
    )
    scaled = run_adam_parameter_shift(
        Scaled(7.0), start, FREE_TO_GATE, rules, 25
    )

    difference = float(np.max(np.abs(
        np.asarray(plain["parameters"], dtype=float)
        - np.asarray(scaled["parameters"], dtype=float)
    )))

    assert difference < 1e-6, (
        f"adam moved differently when the objective was scaled 7x (max "
        f"difference {difference}); that is far larger than the epsilon in "
        f"its denominator can explain, so the scale invariance behind the "
        f"spsa/adam split does not hold"
    )

    # And the residual must stay negligible against the effect being
    # explained: the smallest shortfall in the grid is about 0.02.
    assert difference < 1e-3 * 0.02, difference


def test_scaled_estimator_preserves_signal_to_noise():
    """Why the causal test separates step length from gradient resolution.

    Scaling multiplies signal and sampling noise by the same factor, so the
    ratio is untouched. If scaling changed the ratio, the probe would not
    distinguish the two causes at all.
    """

    setting = NoiseSetting(label="probe", p2=1e-2, p1=1e-3)

    estimator = q6.q5.FastNoisyEnergyEstimator(
        HAMILTONIAN, APPLY_ANSATZ, QUBITS, setting, 2_000, seed=5,
    )
    scaled = q6.ScaledEstimator(
        q6.q5.FastNoisyEnergyEstimator(
            HAMILTONIAN, APPLY_ANSATZ, QUBITS, setting, 2_000, seed=5,
        ),
        3.0,
    )

    point = FREE_TO_GATE @ np.array(OPTIMUM["free_parameters"], dtype=float)

    plain_values = [estimator.energy(point) for _ in range(40)]
    scaled_values = [scaled.energy(point) for _ in range(40)]

    plain_ratio = float(np.std(plain_values) / abs(np.mean(plain_values)))
    scaled_ratio = float(np.std(scaled_values) / abs(np.mean(scaled_values)))

    assert abs(plain_ratio - scaled_ratio) < 1e-9, (
        f"scaling changed the noise-to-signal ratio from {plain_ratio} to "
        f"{scaled_ratio}; the probe would not isolate step length"
    )


def test_probe_arms_agree_with_the_prediction_when_present():
    """The causal test, if it has been run.

    Rescaling restores the drift without touching signal-to-noise, so the
    rescaled arm should land near the noise-free prediction while the control
    stays well above it.
    """

    path = EXPERIMENT_DIR / "results" / q6.PROBE_JSON

    if not path.is_file():
        return

    record = _results()
    if record is None:
        return

    arms = json.loads(path.read_text(encoding="utf-8"))["arms"]

    rows = {
        row["noise_label"]: row
        for row in record["shortfall_law"]["rows"]
    }
    prediction = rows[NOISELESS.label]["predicted_shortfall"]

    by_setting = {}
    for entry in arms:
        by_setting.setdefault(entry["noise_label"], {})[entry["arm"]] = entry

    for label, found in by_setting.items():
        if "control" not in found or "rescaled" not in found:
            continue

        control = found["control"]["median_shortfall"]
        rescaled = found["rescaled"]["median_shortfall"]

        assert rescaled < control, (
            f"{label}: rescaling did not reduce the shortfall "
            f"({rescaled} against {control}); the step-length explanation "
            f"does not hold"
        )
        assert abs(rescaled - prediction) < 0.5 * prediction, (
            f"{label}: rescaled shortfall {rescaled} is not near the "
            f"noise-free prediction {prediction}"
        )


def test_some_runs_land_below_their_own_floor():
    """The floor is an asymptote, not a per-run bound.

    Earlier text called it "the floor the exact error cannot go below". A
    finite run can pass close to the noise-free optimum on its way to
    somewhere worse, and a quarter of them do, so the wording was corrected.
    """

    record = _results()
    if record is None:
        return

    law = record["shortfall_law"]

    assert law["runs_below_their_floor"] > 0, (
        "no run is below its floor; if that is now true the correction to "
        "the floor's wording should be revisited"
    )
    assert law["fraction_below_their_floor"] > 0.1, law


def test_report_states_the_shortfall_direction_and_its_cause():
    """The report must not go back to calling the shortfall an overshoot."""

    text = (EXPERIMENT_DIR / "QEXP-0006_REPORT.md").read_text(
        encoding="utf-8"
    )

    assert "## Why SPSA stops short" in text, (
        "the report no longer carries the section explaining the shortfall"
    )

    for phrase in (
        "step length",
        "scale-invariant",
        "never arrived",
        "asymptote, not a per-run limit",
    ):
        assert phrase in text, f"report no longer states {phrase!r}"

    # The withdrawn claim must stay withdrawn.
    assert "falls in 7 of 8 noisy cells" in text, (
        "the report no longer withdraws the claim that the distance to the "
        "noise-free optimum rises with shots"
    )


def main() -> int:

    tests = [
        (name, value) for name, value in sorted(globals().items())
        if name.startswith("test_") and callable(value)
    ]

    print("=" * 70)
    print("QEXP-0006 test suite (plain asserts; pytest not installed)")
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
