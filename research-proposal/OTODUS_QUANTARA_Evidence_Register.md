# OTODUS QUANTARA — Evidence Register

**Purpose.** This register records what has actually been implemented and
experimentally demonstrated in the repository, with the file that evidences
each claim. It is the audit trail behind the research proposal and the
progress report. Where a figure appears in a report *and* in a
machine-readable artifact, the artifact is treated as authoritative.

**Compiled:** 2026-12-20
**Repository state at audit:** commit `4364ef6`, branch `main`, working tree clean
**Audit method:** read-only inspection of git history, experiment directories,
machine-readable results, reports, module source and test suites. No file was
modified during the audit.

**Important:** every quantum result below is a **classical simulation** of a
small qubit system. No quantum hardware was used at any point. No
quantum-advantage claim is made or implied.

---

## 1. Component implementation status

| Component | Status | Evidence |
|---|---|---|
| Classical AI Engine-0 | **Partially implemented** | 8 Python modules: `descriptors/molecular_descriptors.py`, `fingerprints/molecular_fingerprints.py`, `gnn/` (6 modules) |
| Quantum Engine-0 | **Implemented** | 24 modules across `chemistry/` (2), `circuits/` (3), `hamiltonian/` (4), `simulators/` (3), `vqe/` (6), plus `tests/` (6 suites) |
| MolLM-0 | **Proposed — name only** | `mollm-0/` contains **0 files** |
| Biological Engine-0 | **Future research — name only** | `protein-analysis/` contains **0 files** |
| Drug Discovery Engine-0 | **Future research — not present** | no directory exists |

Additional empty directories: `molecular-research/`, `scientific-evaluation/`,
`classical-ai-engine-0/generation/`,
`classical-ai-engine-0/molecular-representation/`,
`classical-ai-engine-0/molecular-transformer/`,
`classical-ai-engine-0/prediction/`.

Documentation gap: all four files in `documentation/`
(`EXPERIMENT_REGISTRY.md`, `MASTER_ROADMAP.md`, `RESEARCH_DECISIONS.md`,
`RESEARCH_LOG.md`) are **0 bytes**. There is no root `README.md` and no
`classical-ai-engine-0/README.md`. The only substantive documentation is
`quantum-engine-0/README.md` (311 lines), `quantum-engine-0/ASSESSMENT.md`
(285 lines) and the per-experiment reports.

---

## 2. Classical experiments

### Dataset and split

| Item | Verified value | Evidence file |
|---|---|---|
| Source dataset | Delaney ESOL, 1,128 rows | `datasets/raw/delaney-processed.csv` |
| Target | measured log solubility (mol/L) | same |
| Final split | train 902 / validation 113 / test 113 | `experiments/EXP-0007-scaffold-split-robustness/final_split_manifest.csv`, `split` column |
| Grouping | Bemis–Murcko scaffold `group_key` | same file, `group_key` / `group_type` columns |
| Scaffold groups in train | 551 | `experiments/EXP-0015-grouped-cv/results/experiment_config.json` |
| Test split evaluated? | **No** | `EXP-0015_REPORT.md` line 74: "Test split used: **False**"; config `test_set_used: false`, `test_split_loaded: false` |

Earlier data-integrity work: EXP-0003 duplicate audit, EXP-0004
stereochemistry audit, EXP-0005 duplicate-label analysis, EXP-0006 dataset
preparation and leakage audit (`split_leakage_summary.csv`), EXP-0007
scaffold-split robustness.

### EXP-0014 — GNN training baseline

Evidence: `experiments/EXP-0014-gnn-training/results/validation_results.csv`,
`results/experiment_config.json`, `EXP-0014_REPORT.md`.

| Model | Representation | Val MAE | Val RMSE | Val R² |
|---|---|---|---|---|
| Molecular GNN | Molecular graph | 0.7494 | 0.9473 | 0.8884 |
| Combined Ridge | Descriptors + fingerprints | 0.7635 | 0.9534 | 0.8870 |
| Descriptor Ridge | Descriptors | 0.7974 | 0.9886 | 0.8785 |
| Fingerprint Ridge | Morgan fingerprints | 1.6435 | 2.0456 | 0.4796 |
| Mean baseline | None | 2.5865 | 3.1041 | −0.1983 |

**Validation status — KNOWN BIAS.** The GNN row is recorded as
"epoch 124 of 150", i.e. the epoch was chosen by validation performance and
then scored on that same validation set. The figure is therefore an
optimistic estimate, not an unbiased one. The repository states this itself:
EXP-0015's configuration records "No early stopping and no best-epoch
selection, **which is the bias corrected from EXP-0014**."

**Consequence for reporting:** EXP-0014 must be presented as a training
baseline with the selection bias disclosed, not as a headline comparison.
The non-GNN rows are carried over from EXP-0009 and were not re-run.

### EXP-0015 — Grouped cross-validation, GNN vs Ridge

Evidence: `experiments/EXP-0015-grouped-cv/results/cv_summary.csv`,
`paired_differences.csv`, `experiment_config.json`, `EXP-0015_REPORT.md`.

Protocol: GroupKFold, 5 outer folds, 3 inner folds for Ridge alpha selection,
grouped on scaffold `group_key`, 902 molecules, 551 groups. GNN run at 3 seeds
(42, 7, 21) with a **pre-registered fixed 100 epochs** and the final-epoch
model evaluated. Target standardisation per fold from that fold's training
part only. Fold verification recorded: no group in two folds, every molecule
evaluated exactly once, 551/551 groups covered.

| Model | Folds | MAE (mean ± sd) | RMSE (mean ± sd) | R² (mean ± sd) |
|---|---|---|---|---|
| Combined Ridge | 5 | **0.6403 ± 0.0278** | **0.8663 ± 0.0308** | **0.8135 ± 0.0285** |
| Molecular GNN | 5 | 0.7049 ± 0.0521 | 0.9423 ± 0.0622 | 0.7728 ± 0.0702 |
| Descriptor Ridge | 5 | 0.7939 ± 0.0431 | 1.0468 ± 0.0636 | 0.7280 ± 0.0424 |
| Mean baseline | 5 | 1.6230 ± 0.1638 | 2.0276 ± 0.1672 | −0.0043 ± 0.0042 |

Paired per-fold MAE difference (GNN − Combined Ridge): +0.1925, +0.0980,
+0.0165, −0.0432, +0.0591. **Mean difference +0.0646**; the Ridge baseline is
better in **4 of 5 folds**.

**Verified finding:** under scaffold-grouped cross-validation the combined
descriptor + fingerprint Ridge baseline **outperformed** the molecular GNN on
all three metrics. This does not establish that GNNs are inferior in general;
it establishes that on this dataset, at this size, with this architecture and
this protocol, the learned representation did not beat the engineered one.

### Classical test coverage

**None.** No test suite exists for the classical engine. (The only `test_*.py`
files in the tree are third-party files inside `.venv`.) This is the largest
single asymmetry between the two engines.

---

## 3. Quantum experiments

Common conditions unless stated: H₂, STO-3G basis, bond length 0.735 Å,
4 qubits, 15 Hamiltonian terms, Jordan–Wigner mapping, PennyLane `dhf`
(differentiable Hartree–Fock) electronic structure, classical simulation,
Python 3.12.10 / PennyLane 0.45.1 / numpy 2.5.5 / scipy 1.18.1 on Windows 11
with 7.71 GB total RAM. Chemical accuracy is taken as 1.6 × 10⁻³ Ha.

### QEXP-0001 — H₂ electronic structure and reference energy validation

Evidence: `experiments/QEXP-0001-h2-reference/results/reference_energies.json`.
Status: **6/6 checks passed.** Wall time 1.73 s.

| Quantity | Value (Ha) |
|---|---|
| E_HF | −1.1169989968863736 |
| E₀ (dense numpy) | −1.137306035961688 |
| E₀ (sparse scipy) | −1.137306035961688 |
| Dense–sparse difference | 0.0 (exactly) |
| Correlation energy | −0.020307039075314393 |
| First excitation gap | 0.6009359564624015 |

Sector of the ground state: ⟨N⟩ = 2.0000, S_z = 0.0, ⟨S²⟩ = 0.0.
Hartree–Fock reference state [1, 1, 0, 0].

Notable guard: a geometry declared in Bohr but supplied in Ångström is caught
before any solver runs. The unguarded energy would be −0.89062904 Ha, an error
of 0.246677 Ha — **154× chemical accuracy**.

**Validation status — OPEN LIMITATION.** Both E_HF and E₀ originate from the
same PennyLane `dhf` pipeline. They are mutually consistent and
cross-checked by two diagonalisation routines, but they have **never been
verified against a second, independent electronic-structure code.** The
repository records this as a known gap and notes that closing it requires a
one-off PySCF run in a separate environment, because `pyscf` is deliberately
not installed in `.venv` (it would impose numpy/scipy constraints that could
break the working ESOL/GNN pipeline).

**This is the single most consequential open issue in the quantum programme**,
because QEXP-0002 through QEXP-0006 all load this frozen reference and refuse
to run without it.

### QEXP-0002 — Fermion-to-qubit mapping and tapering invariance

Evidence: `experiments/QEXP-0002-mapping-invariance/`. Status: **Completed.**
Loads the frozen QEXP-0001 reference rather than defining its own ground truth,
and refuses to run if that artifact is missing or reports failing checks.
Establishes that Jordan–Wigner, parity and Bravyi–Kitaev mappings agree on the
spectrum while differing in Pauli-word set, weight distribution and the
Hartree–Fock bitstring.

### QEXP-0003 — Statevector VQE for H₂ vs the frozen reference

Evidence: `experiments/QEXP-0003-statevector-vqe/results/vqe_results.json`,
`QEXP-0003_REPORT.md`. Status: **Completed — 1 of 6 checks FAILED, reported.**

| Check | Result |
|---|---|
| 1. Every final state has ⟨N⟩=2 and ⟨S²⟩=0 | **FAIL** |
| 2. No run falls below E₀ (variational bound) | PASS |
| 3. Parameter-shift gradient matches finite differences | PASS |
| 4. Negative control: VQE tracks a corrupted Hamiltonian | PASS |
| 5. Determinism: same seed, 3 repeats, identical energy | PASS |
| 6. Stall fraction and initial-gradient magnitude recorded | PASS |

**Failed-check detail:** 80 runs end outside the 2-electron singlet sector,
almost all of them hardware-efficient. That ansatz has no symmetry structure,
so nothing constrains the optimiser to the physical sector. The UCCSD-style
ansatz never leaves the sector and reached the ground state from every
initialisation. Hardware-efficient RY+CNOT results ranged from 1/10 runs
within chemical accuracy at depth 1 to 9/10 at depth 3, with "in sector"
counts of 1/10 (depth 1) to 9/10 (depth 3, L-BFGS-B).

Commit `cc7622a` subsequently corrected the *stated cause* of the spin
residual, which is recorded here because the correction is part of the
evidence trail.

### QEXP-0004 — Finite-shot VQE for H₂: noise vs cost

Evidence: `experiments/QEXP-0004-finite-shot-vqe/results/vqe_results.json`.
Status: **Completed — 1 of 6 checks FAILED, reported.** Simulator
`lightning.qubit`, seeded per run.

| Check | Result |
|---|---|
| 1. Shot estimator is unbiased | PASS |
| 2. Measured std matches the analytic prediction | PASS |
| 3. At shots=None the estimator reproduces QEXP-0003 | PASS |
| 4. Every final state has ⟨N⟩=2 and ⟨S²⟩=0 | **FAIL** |
| 5. Fixed seeds give bitwise identical results | PASS |
| 6. Noisy energies below E₀ are fluctuations, not violations | PASS |

**The same symmetry-sector check fails in both QEXP-0003 and QEXP-0004.**
It remains open and is the direct motivation for the proposed Objective 2.

### QEXP-0005 — Noisy VQE for H₂: how hardware noise changes the cost curve

Evidence: `experiments/QEXP-0005-noisy-vqe/results/noisy_vqe_results.json`,
`QEXP-0005_REPORT.md`. Commit `08c10b1`.
Status: **Completed — 7/7 checks passed.**

Scale: **280 runs**, 156,520 energy evaluations, 1.5652 × 10⁹ total shots,
wall time 20,934.5 s = **5.82 hours**.

| # | Check | Result |
|---|---|---|
| 1 | At zero noise the density matrix matches QEXP-0003/0004 | PASS |
| 2 | Channels trace preserving, state Hermitian, trace 1 | PASS |
| 3 | Noisy energy at the exact optimum is ≥ E₀ | PASS |
| 4 | Readout mitigation removes pure readout bias exactly | PASS |
| 5 | Bias grows monotonically with p₂ and with r | PASS |
| 6 | Fixed seeds give bitwise identical results | PASS |
| 7 | numpy density matrix agrees with `default.mixed` | PASS |

Pre-registered predictions and outcomes:

| Prediction | Outcome |
|---|---|
| **D1/R1** Bias is positive, toward the identity-only energy | **Held.** All 6 noisy settings bias the energy upward; smallest is `r=0.01` at **+2.776 × 10⁻² Ha** (17.4× chemical accuracy) |
| **R2** Readout shifts the minimiser, so readout-optimised parameters degrade more | **Held.** Worse in **4 of 4** matched pairs |
| **M1** Readout mitigation is exact; it does nothing for depolarising | **Held.** Worst residual after inversion 8.882 × 10⁻¹⁶ Ha |
| **M2** ZNE helps at small p₂ and overshoots at large p₂ | **NOT HELD — it helped at every rate tested.** 3 of 3 depolarising settings (improvement 131×, 9×, 3×) |

Monotonic bias detail (check 5): p₂ series −2.220 × 10⁻¹⁶ → +5.079 × 10⁻² →
+2.301 × 10⁻¹ → +4.091 × 10⁻¹; readout series −2.220 × 10⁻¹⁶ →
+2.776 × 10⁻² → +1.352 × 10⁻¹.

### QEXP-0006 — Shot-count dependence of the noisy-VQE ceiling

Evidence: `experiments/QEXP-0006-shot-dependence/results/shot_dependence_results.json`,
`QEXP-0006_REPORT.md`, `PREREGISTRATION.md`. Commits `f7d7e11`, `4364ef6`.
Status: **Completed — 8/8 checks passed.**

Scale: **300 runs**, 6.2049 × 10⁹ total shots, wall time **1.50 hours**
(against a pre-registered 1.44 h estimate), no stalled cells. Shot budgets
1,000 / 10,000 / 100,000; 10 seeds per cell; SPSA and Adam.

Reuse: the 10,000-shot arm of 10 of 30 cells was reused from QEXP-0005 rather
than re-run, on identical seeds, budgets and estimator. Check 1 re-ran one
reused cell from scratch and required field-by-field identity — **10/10
matched**.

| Prediction | Outcome |
|---|---|
| **A1** Depolarising noise leaves the minimiser in place | **FALSIFIED.** Worst depolarising floor 1.169 × 10⁻³ Ha at parameter shift 5.353 × 10⁻² |
| **A2** Readout noise moves the minimiser to a non-zero floor | **Held.** Smallest readout-bearing floor 2.561 × 10⁻⁴ Ha |
| **S1** The depolarising ceiling improves monotonically with shots | **Held.** 2/2 optimisers at `p2=0.01` |
| **S2** Readout damage is flat in the shot budget | **Not held.** Depolarising 2.55× vs readout 1.69× |
| **S3** Distance to each setting's own noisy optimum shrinks with shots | **Held.** 10/10 cells |
| **S4** The combined floor is inherited from its readout component | **Not held.** 1.034 × 10⁻³ vs 2.561 × 10⁻⁴ Ha (303.8% apart) |

Post-hoc relation (not pre-registered): every floor in the grid satisfies
`floor = ½ · E″ · ‖Δθ‖²` with a single constant of 0.408020, spread
9.8 × 10⁻⁵ across depolarising, readout and combined settings, against a
directly measured ½ ∂²E/∂θ₀² of 0.408091 (agreement 7.0 × 10⁻⁵).

### QEXP-0006 follow-up — why runs end short of the noisy optimum (commit `4364ef6`)

A second post-hoc investigation, labelled as such throughout the report.

- **Direction corrected.** SPSA ends **short** of its noisy optimum in 99 of
  120 runs, not past it. Parameters start at N(0, 0.1), so θ₀ begins near zero
  and climbs, and every noisy optimum lies between the start and the
  noise-free optimum; stopping short therefore leaves a run further from the
  noise-free optimum than the floor allows. Adam: 58/120 — a coin flip.
- **Mechanism: step length, not gradient resolution.** SPSA steps by
  `a_k · gradient`, so attenuating the energy scale shortens every step;
  Adam divides by √v̂ and is unaffected (exactly, but for its 1 × 10⁻⁸
  epsilon). Shortfall = ∏ₖ(1 − aₖ·H_noisy), no fitted parameter: predicted
  against observed r = +0.9978; SPSA shortfall against noisy curvature
  r = −0.9746; Adam r = +0.1313.
- **Causal test.** Rescaling the objective by `H_noiseless/H_noisy` scales
  signal and sampling noise together, holding signal-to-noise exactly fixed
  while restoring step length. The shortfall fell in **4 of 4** settings onto
  the noise-free prediction of 0.02453 (measured 0.0316 / 0.0246 / 0.0319 /
  0.0137 against controls of 0.0525 / 0.1231 / 0.0465 / 0.0800). A
  zero-sampling arm lands a consistent 1.11–1.16× above each setting's
  prediction, which is the quadratic model's own residual error.

---

## 4. Correction trail — claims that were superseded

Recorded explicitly because the correction history is itself evidence of
research practice, and because citing the superseded versions would be an
error.

| Superseded claim | Where it originated | Correction | Where |
|---|---|---|---|
| Depolarising noise leaves the VQE minimiser in place (an affine map argument) | QEXP-0005 report, around line 105 | **Falsified** as pre-registered prediction A1. A global depolarising channel is affine; noise inserted after each of 64 gates is not, because each Hamiltonian term is attenuated by the noise in its own causal past. Measured attenuation is weight-dependent (0.646 / 0.592 / 0.490 for weights 1, 2, 4 at p₂ = 0.01) | QEXP-0006, commit `f7d7e11` |
| The ceiling is caused by noise costing gradient *resolution* at a fixed shot budget (QEXP-0005 "D3") | QEXP-0005 | **Not supported.** Rescaling holds resolution exactly fixed and removes most of the effect; the cause is SPSA's step length | QEXP-0006 follow-up, commit `4364ef6` |
| Runs end systematically *past* their noisy optimum | QEXP-0006 report, first version | **Direction reversed.** SPSA ends *short* of it | commit `4364ef6` |
| Distance to the noise-free optimum rises with the shot budget | QEXP-0006 report, first version | **Withdrawn.** It rises in 1 of 8 noisy cells and falls in 7 | commit `4364ef6` |
| "the floor the exact error cannot go below" | QEXP-0006 report, first version | **Reworded.** 59 of 240 noisy runs (24.6%) are below their own floor; it is the asymptote of a converged optimiser, not a per-run bound | commit `4364ef6` |
| The stated cause of the spin residual | QEXP-0003 | Corrected | commit `cc7622a` |

Two statements that remain **open and untested**, and must not be presented
as settled:

- Why SPSA runs end past their own *deterministic* endpoint in some cells —
  the post-hoc model explains the scaling but leaves a consistent 1.11–1.16×
  prefactor unexplained.
- Whether any of the noise findings generalise beyond H₂ with the tied
  two-parameter UCCSD ansatz. They are explicitly described as properties of
  this grid, not laws.

---

## 5. Software test coverage

| Suite | Tests | Result |
|---|---|---|
| `tests/test_qexp0001.py` | 19 | all pass |
| `tests/test_qexp0002.py` | 23 | all pass |
| `tests/test_qexp0003.py` | 27 | all pass |
| `tests/test_qexp0004.py` | 38 | all pass |
| `tests/test_qexp0005.py` | 50 | all pass |
| `tests/test_qexp0006.py` | 46 | all pass |
| **Total (quantum)** | **203** | **all pass** |
| Classical engine | **0** | no suite exists |

Tests use plain assertions and a hand-rolled runner, because `pytest` is not
installed and the environment policy forbids installing it.

---

## 6. Registry inconsistencies found during the audit

Minor, but recorded so they are not mistaken for missing work:

- **EXP-0011, EXP-0012, EXP-0013** appear as commits (molecular graph
  batching; split-aware dataset; DataLoader smoke test) but have **no
  experiment directories**. They delivered engine modules
  (`gnn/molecular_collate.py`, `gnn/molecular_split_dataset.py`,
  `gnn/molecular_dataloader.py`) rather than experiment artifacts.
- **EXP-0008 and EXP-0009** share the directory name
  `classical-molecular-baselines`.
- No EXP directories exist for numbers beyond 0015.
- `documentation/EXPERIMENT_REGISTRY.md`, the file that would normally
  reconcile this, is empty (0 bytes).

---

## 7. Resource and environment constraints

| Constraint | Value | Source |
|---|---|---|
| Total system memory | 7.71 GB | QEXP-0001 `resources.system_memory` |
| Available memory during QEXP-0001 | 0.742 GB (90.4% used) | same |
| Dense ground-truth memory | 0.25 GB at 12 qubits; 4.0 GB at 14 qubits | `quantum-engine-0/README.md`, Known gaps |
| Longest single experiment | 5.82 h (QEXP-0005) | QEXP-0005 `resources.wall_seconds` |
| Deliberately not installed | `qiskit`, `qiskit-nature`, `qiskit-aer`, `pyscf`, `openfermion`, `openfermionpyscf` | `quantum-engine-0/README.md` |

Consequence: BeH₂ (14 qubits) has no dense ground-truth option on this
machine, and anything beyond ~10 qubits requires sparse eigensolvers.

---

## 8. Summary of validation status by experiment

| ID | Title | Checks | Status |
|---|---|---|---|
| EXP-0014 | GNN training baseline | n/a | Completed — **known selection bias**, superseded by EXP-0015 |
| EXP-0015 | Grouped K-fold GNN vs Ridge | fold verification passed | Completed — Ridge outperformed GNN |
| QEXP-0001 | H₂ reference energy validation | 6/6 | Completed — **not independently cross-validated** |
| QEXP-0002 | Mapping and tapering invariance | passed | Completed |
| QEXP-0003 | Statevector VQE vs reference | 5/6 | Completed — **symmetry check failed, open** |
| QEXP-0004 | Finite-shot VQE | 5/6 | Completed — **same symmetry check failed, open** |
| QEXP-0005 | Noisy VQE | 7/7 | Completed — mechanism later corrected |
| QEXP-0006 | Shot-count dependence | 8/8 | Completed — corrects QEXP-0005 |
| QEXP-0007 | LiH feasibility and active space | — | **Planned**, gated on 0001–0006 |
| QEXP-0008 | Consolidated benchmark report | — | **Planned** |
