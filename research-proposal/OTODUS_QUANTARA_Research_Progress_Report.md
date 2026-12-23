# OTODUS QUANTARA — Research Progress Report

**Researcher:** Kaveesa Gayashan Dayananda
**Programme:** BSc (Honours) Computer Science, SLIIT City Uni (SCU)
**Date:** 2026-12-20
**Repository state:** commit `4364ef6`, branch `main`

**Scope of this document.** A concise record of research completed to date and
the findings that the repository evidences. Every figure is traceable to a
machine-readable artifact; the audit trail is in
`OTODUS_QUANTARA_Evidence_Register.md`.

**Nature of the work.** All quantum results are **classical simulations** of
small qubit systems. No quantum hardware was used. No quantum advantage is
claimed. H₂ in a minimal basis is a 16 × 16 matrix that is solved exactly in
milliseconds on a laptop; these experiments demonstrate implementation
correctness and characterise algorithm behaviour, not computational benefit.

---

## 1. What has been built

Two engines are implemented to differing degrees.

**Quantum Engine-0** is the more complete: 24 Python modules spanning molecular
geometry and reference calculation, Hamiltonian construction, fermion-to-qubit
mappings, ansatz and circuit building, statevector and density-matrix
simulation, shot-based estimation, noise channels, and optimisers. It carries
**203 automated tests, all passing**, and six completed experiments each with
its own pre-registration, generated report and machine-readable results.

**Classical AI Engine-0** implements molecular graph construction, descriptor
and fingerprint featurisation, a custom message-passing graph neural network
(64 hidden units, 2 layers, global mean pooling, MLP head), dataset and
dataloader infrastructure, and Ridge baselines. It has **no test suite**.

Three further components — MolLM-0, a biological engine and a drug-discovery
engine — exist as **directory names containing no files**. They are proposed
architecture, not implemented systems, and are described as such throughout.

---

## 2. Classical research completed

### Dataset and protective measures

Work is based on the Delaney ESOL dataset (1,128 molecules, target: measured
log solubility in mol/L). Before any model was trained, six experiments
addressed data integrity: dataset inspection, scaffold analysis, duplicate
audit, stereochemistry audit, duplicate-label analysis, and a dataset
preparation and leakage audit.

The resulting frozen split is **902 train / 113 validation / 113 test**, split
by Bemis–Murcko scaffold group rather than at random, so that molecules
sharing a core scaffold cannot appear on both sides of the boundary. **The
test split has never been evaluated** — this is recorded in the experiment
configuration (`test_set_used: false`) and stated in the report.

### EXP-0014 — GNN training baseline

The GNN reached validation MAE 0.7494, RMSE 0.9473, R² 0.8884, against a
combined descriptor + fingerprint Ridge baseline at MAE 0.7635, RMSE 0.9534,
R² 0.8870.

**This result carries a known bias and should not be read as a comparison.**
The GNN was reported at "epoch 124 of 150" — the epoch was chosen using the
validation set and then scored on that same set. The project identified this
itself and corrected it in the following experiment, whose configuration
records that it uses a fixed epoch count with "no early stopping and no
best-epoch selection, which is the bias corrected from EXP-0014."

### EXP-0015 — Grouped cross-validation (the sound comparison)

This is the methodologically reliable classical result. Protocol: GroupKFold
with 5 outer folds, grouped on scaffold key; Ridge regularisation selected by
3 inner folds within each outer training part, so the evaluation fold never
informs selection; GNN trained at 3 seeds with a **pre-registered fixed 100
epochs** and the final-epoch model evaluated; target standardisation computed
per fold from that fold's training part only. Fold integrity was verified: no
group in two folds, every molecule evaluated exactly once, all 551 groups
covered.

| Model | MAE (mean ± sd) | RMSE (mean ± sd) | R² (mean ± sd) |
|---|---|---|---|
| **Combined Ridge** | **0.6403 ± 0.0278** | **0.8663 ± 0.0308** | **0.8135 ± 0.0285** |
| Molecular GNN | 0.7049 ± 0.0521 | 0.9423 ± 0.0622 | 0.7728 ± 0.0702 |
| Descriptor Ridge | 0.7939 ± 0.0431 | 1.0468 ± 0.0636 | 0.7280 ± 0.0424 |
| Mean baseline | 1.6230 ± 0.1638 | 2.0276 ± 0.1672 | −0.0043 ± 0.0042 |

**Finding: the engineered-feature Ridge baseline outperformed the learned
graph representation** on all three metrics. Per-fold paired MAE differences
(GNN − Ridge) were +0.1925, +0.0980, +0.0165, −0.0432, +0.0591: a mean
difference of +0.0646, with Ridge better in 4 of 5 folds.

**Interpretation, stated carefully.** This does not establish that graph neural
networks are inferior to descriptor models for molecular property prediction.
It establishes that on a dataset of 902 training molecules, under
scaffold-grouped evaluation, with this architecture and this training budget,
the learned representation did not outperform the engineered one. The GNN also
shows roughly twice the fold-to-fold variance of Ridge (MAE sd 0.0521 vs
0.0278), which is consistent with a higher-capacity model fitted to limited
data. The result justifies further investigation of learned representations —
larger datasets, richer edge features, pretraining — rather than their
abandonment, and it supplies an honest baseline that any future
quantum-assisted method must beat.

---

## 3. Quantum research completed

All six quantum experiments concern H₂ in the STO-3G basis at a bond length of
0.735 Å: 4 qubits, 15 Hamiltonian terms, Jordan–Wigner mapping, electronic
structure from PennyLane's differentiable Hartree–Fock (`dhf`) solver.
Chemical accuracy is taken as 1.6 × 10⁻³ Ha.

### QEXP-0001 — Reference energies

Established the frozen reference every later experiment loads:

| Quantity | Value (Ha) |
|---|---|
| Hartree–Fock energy | −1.1169989969 |
| Exact ground-state energy | −1.1373060360 |
| Correlation energy | −0.0203070391 |
| First excitation gap | 0.6009359565 |

Dense (numpy) and sparse (scipy) diagonalisation agree **exactly** (difference
0.0). The ground state is verified in the correct sector: ⟨N⟩ = 2, S_z = 0,
⟨S²⟩ = 0. All 6 checks passed. A deliberate guard catches geometries declared
in Bohr but supplied in Ångström — an error that would shift the energy by
0.2467 Ha, or 154× chemical accuracy.

**Open limitation.** Both energies come from the same `dhf` pipeline. They are
internally consistent and cross-checked by two diagonalisation routines, but
have never been verified against a second electronic-structure code. Since
QEXP-0002 to QEXP-0006 all load this reference, **one unverified number
underpins the entire quantum programme.** Closing this requires a one-off
PySCF calculation in a separate environment, because installing `pyscf` into
the working virtual environment would impose numpy and scipy constraints that
could break the ESOL pipeline.

### QEXP-0002 — Mapping and tapering invariance

Confirmed that Jordan–Wigner, parity and Bravyi–Kitaev mappings reproduce the
same spectrum while differing in their Pauli-word sets, weight distributions
and Hartree–Fock bitstrings, and that symmetry tapering preserves the correct
sector. The script loads the frozen reference and refuses to run if it is
missing or reports failing checks, rather than defining its own ground truth.

### QEXP-0003 — Statevector VQE, and the first failed check

Five of six checks passed. The variational bound held, parameter-shift
gradients matched finite differences, a negative control confirmed the VQE
tracks a deliberately corrupted Hamiltonian, and runs were bitwise
deterministic under fixed seeds.

**Check 1 failed: not every final state has ⟨N⟩ = 2 and ⟨S²⟩ = 0.** Eighty runs
end outside the two-electron singlet sector, almost all of them using the
hardware-efficient RY+CNOT ansatz, which has no symmetry structure to
constrain the optimiser. The UCCSD-style ansatz never left the sector and
reached the ground state from every initialisation. Hardware-efficient
performance depended strongly on depth: 1/10 runs within chemical accuracy at
depth 1, rising to 9/10 at depth 3, with sector membership following the same
pattern.

**Scientific implication.** A variational circuit can report a plausible energy
while describing an unphysical state. Energy alone is an insufficient
acceptance criterion; particle number and spin must be validated independently.
This failure is the direct motivation for the proposed work on
symmetry-preserving ansätze.

### QEXP-0004 — Finite-shot VQE

Established that the shot-based estimator is unbiased, that its measured
standard deviation matches the analytic prediction, that it reproduces
QEXP-0003 exactly in the infinite-shot limit, and that energies appearing below
E₀ are sampling fluctuations rather than variational violations.

**The same symmetry-sector check failed again**, confirming the problem is a
property of the ansatz rather than of the estimator.

### QEXP-0005 — Noisy VQE

The largest experiment to date: **280 runs, 156,520 energy evaluations,
1.57 × 10⁹ shots, 5.82 hours**, with all 7 validation checks passing.

Pre-registered outcomes:

- **Held:** noise biases the energy upward at all six noisy settings. The
  smallest bias is +2.776 × 10⁻² Ha at readout rate r = 0.01 — already
  **17.4× chemical accuracy**.
- **Held:** readout noise displaces the optimiser's minimiser, so
  readout-optimised parameters degrade more than depolarising-optimised ones at
  comparable reported bias; worse in 4 of 4 matched pairs.
- **Held:** readout-error inversion is exact, with a worst residual of
  8.882 × 10⁻¹⁶ Ha, and does nothing for depolarising noise.
- **Not held:** zero-noise extrapolation was predicted to help at small
  depolarising rates and overshoot at large ones. It **helped at all three
  rates tested** (improvement factors 131×, 9×, 3×), with no overshoot.

### QEXP-0006 — Shot-count dependence, and a correction to QEXP-0005

**300 runs, 6.20 × 10⁹ shots, 1.50 hours, all 8 checks passing.** Shot budgets
spanned three decades (1,000 / 10,000 / 100,000), 10 seeds per cell, two
optimisers. The 10,000-shot arm of 10 of 30 cells was reused from QEXP-0005 on
identical seeds and settings; one reused cell was re-run from scratch and
required to reproduce field-by-field, which it did 10/10.

Of six pre-registered predictions, three held (A2, S1, S3) and three did not
(A1, S2, S4).

**The most important outcome is a falsification that corrects QEXP-0005.**
Prediction A1 — that depolarising noise leaves the minimiser in place, as
QEXP-0005's affine-map argument claimed — was **false for this circuit**. That
argument holds for a single global depolarising channel applied to the final
state, but not for noise inserted after each of 64 gates, where each
Hamiltonian term is attenuated by the noise in its own causal past. The
measured attenuation is weight-dependent (0.646, 0.592, 0.490 for Pauli weights
1, 2, 4 at p₂ = 0.01), so the noisy energy is a **different Hamiltonian, not a
rescaled one**, with a different ground state. The worst depolarising floor is
1.169 × 10⁻³ Ha at a parameter displacement of 5.353 × 10⁻².

A post-hoc relation unifies every floor in the grid:
`floor = ½ · E″ · ‖Δθ‖²`, with a single constant of 0.408020 (spread
9.8 × 10⁻⁵) across depolarising, readout and combined settings, against a
directly measured ½ ∂²E/∂θ₀² of 0.408091 — agreement 7.0 × 10⁻⁵. In words: **the accuracy
ceiling is set by how far the noise moved the minimum, not by which noise
channel moved it.**

### QEXP-0006 follow-up — the optimiser, not the noise

A second post-hoc investigation resolved the one observation the report had
left open, and corrected its description as well as its cause.

- Runs do not end *past* their noisy optimum. **SPSA ends short of it**, in 99
  of 120 runs; Adam does not (58 of 120, a coin flip). The position reads as
  "past" only because the noisy optimum sits between the starting point and the
  noise-free optimum.
- The cause is the **step rule, not the shot budget.** SPSA steps by
  `a_k × gradient`, so attenuating the energy scale shortens every step, while
  Adam divides by √v̂ and cancels the factor. The remaining shortfall follows
  ∏ₖ(1 − aₖ·H_noisy) with no fitted parameter (r = +0.998 predicted against
  observed; r = −0.975 for SPSA against noisy curvature; r = +0.131 for Adam).
- A causal test settles it. Multiplying the objective by H_noiseless/H_noisy
  scales signal and sampling noise together, holding signal-to-noise exactly
  fixed while restoring step length. The shortfall collapsed in **4 of 4**
  settings onto the noise-free prediction. Had the cause been lost gradient
  *resolution* — QEXP-0005's stated mechanism — holding resolution fixed would
  have changed nothing.

---

## 4. Corrections made to the project's own published claims

Recorded deliberately, because the correction history is part of the evidence.

| Claim | Correction |
|---|---|
| Depolarising noise leaves the VQE minimiser in place | Falsified by pre-registered prediction A1; per-gate noise is not an affine map |
| The accuracy ceiling comes from lost gradient resolution | Not supported; a causal test that holds resolution fixed removes most of the effect |
| Runs end past their noisy optimum | Direction reversed — SPSA ends short of it |
| Distance to the noise-free optimum rises with shots | Withdrawn; it rises in 1 of 8 cells and falls in 7 |
| "the floor the exact error cannot go below" | Reworded; 59 of 240 runs (24.6%) fall below their own floor. It is an asymptote, not a per-run bound |
| The stated cause of the spin residual in QEXP-0003 | Corrected in a dedicated commit |

Two matters remain **explicitly open**: the post-hoc shortfall model explains
the scaling but leaves a consistent 1.11–1.16× prefactor unexplained, and
nothing in the noise work has been shown to generalise beyond H₂ with a
two-parameter ansatz.

---

## 5. Honest assessment of where the project stands

**Genuine strengths.** Pre-registration of hypotheses before running, with
falsification conditions stated in advance. Reports whose numbers are generated
by the run rather than typed in. Failed checks left visible rather than
removed. Frozen references that downstream experiments refuse to run without.
Bitwise determinism and reuse verification. 203 passing tests. A documented
willingness to falsify the project's own earlier conclusions — twice.

**Genuine weaknesses.** The electronic-structure reference has no independent
cross-validation. A symmetry-sector check has failed in two experiments and
remains open. The classical engine has no tests, no README, and the
project-level documentation files are empty. Three of the five advertised
engines contain no code. Every quantum result concerns a single molecule in a
minimal basis on hardware limited to 7.71 GB of memory.

**What has and has not been shown.** The project has demonstrated that its
implementations are internally correct and that it can characterise the
behaviour of variational algorithms under measurement and noise with some rigour.
It has **not** demonstrated any computational benefit from quantum methods, has
not evaluated its classical models on held-out data, and has not integrated the
two engines in any form.
