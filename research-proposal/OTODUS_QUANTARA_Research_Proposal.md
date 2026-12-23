# OTODUS QUANTARA

## Validated Foundations for Hybrid Classical–Quantum Molecular Modelling: Reproducible Benchmarking of Molecular Machine Learning and Variational Quantum Eigensolvers

---

**Research Proposal**

**Researcher:** Kaveesa Gayashan Dayananda
**Programme:** BSc (Honours) Computer Science
**Institution:** SLIIT City Uni (SCU)
**Supervisor:** [TO BE CONFIRMED]
**Submission date:** 20 December 2026
**Repository:** https://github.com/Gurunena/OTODUS-QUANTARA
**Repository state at writing:** commit `4364ef6`, branch `main`

---

### Declaration on the scope of claims

This proposal describes a research-first project. It does **not** claim that
quantum advantage has been achieved, that a drug has been discovered, or that
drug-discovery performance has been improved. All quantum results reported here
are **classical simulations** of small qubit systems; no quantum hardware has
been used at any point. The molecular system studied, H₂ in a minimal basis, is
a 16 × 16 matrix that a laptop diagonalises exactly in milliseconds. The
quantum experiments therefore demonstrate **implementation correctness and
algorithm behaviour**, not computational benefit.

Commercialisation is a possible long-term direction and is not a current
scientific objective.

---

## Table of Contents

1. [Abstract](#1-abstract)
2. [Introduction](#2-introduction)
3. [Background and Research Context](#3-background-and-research-context)
4. [Research Problem](#4-research-problem)
5. [Research Gap](#5-research-gap)
6. [Research Aim](#6-research-aim)
7. [Specific Research Objectives](#7-specific-research-objectives)
8. [Research Questions](#8-research-questions)
9. [Proposed Conceptual Architecture](#9-proposed-conceptual-architecture)
10. [Methodology](#10-methodology)
11. [Work Completed So Far](#11-work-completed-so-far)
12. [Preliminary Results and Discussion](#12-preliminary-results-and-discussion)
13. [Limitations and Challenges](#13-limitations-and-challenges)
14. [Proposed Future Research Plan](#14-proposed-future-research-plan)
15. [Expected Research Contributions](#15-expected-research-contributions)
16. [Required Software, Hardware and Computational Resources](#16-required-software-hardware-and-computational-resources)
17. [Research Risks and Mitigation](#17-research-risks-and-mitigation)
18. [Proposed Timeline](#18-proposed-timeline)
19. [Conclusion](#19-conclusion)
20. [References](#20-references)
21. [Appendix](#21-appendix)

---

## 1. Abstract

Molecular property prediction and molecular electronic-structure calculation are
both central to computational chemistry, and both are being actively
reconsidered in the light of machine learning and quantum computing. Claims in
this area are frequently made on weak evidential foundations: models evaluated
on randomly split data that leaks structural information between training and
test sets, and quantum algorithms validated against references produced by the
same software that implements them.

OTODUS QUANTARA is a modular research platform built to investigate whether
classical and quantum computational methods can complement one another in
molecular modelling, under conditions strict enough that the answer would be
believable. This proposal reports work already completed and proposes the next
phase.

On the classical side, a scaffold-split pipeline for the Delaney ESOL
solubility dataset (1,128 molecules; frozen split of 902 / 113 / 113) has been
built, together with a message-passing graph neural network and descriptor and
fingerprint baselines. Under scaffold-grouped five-fold cross-validation, a
combined descriptor-plus-fingerprint Ridge baseline achieved a mean absolute
error of 0.6403 ± 0.0278 log units against the graph network's
0.7049 ± 0.0521 — that is, **the engineered representation outperformed the
learned one**, and did so in four of five folds. The held-out test split
remains unopened.

On the quantum side, six experiments on H₂/STO-3G (4 qubits, 15 Hamiltonian
terms) established a validated reference (E₀ = −1.1373060360 Ha), confirmed
spectral invariance across three fermion-to-qubit mappings, and characterised
variational quantum eigensolver behaviour under statevector, finite-shot and
noisy simulation across 580 recorded runs. Two findings are of methodological
note. First, a symmetry validation check — that every converged state retains
two electrons and zero total spin — **fails** in two experiments, with 80 runs
terminating outside the physical sector. Second, a pre-registered hypothesis
that depolarising noise leaves the variational minimiser in place was
**falsified**, correcting the project's own earlier conclusion: noise applied
per gate, unlike a single global channel, attenuates Hamiltonian terms by
weight and therefore changes the ground state rather than merely rescaling the
energy.

The proposed research addresses the three deficiencies these results expose:
the electronic-structure reference has never been checked against an
independent code; the symmetry failure is unresolved; and the classical engine
lacks the test coverage and held-out evaluation that the quantum engine
already has. The work is scoped to three objectives achievable within an
undergraduate research period, with four further objectives identified as
future work.

**Keywords:** molecular property prediction, graph neural networks, scaffold
splitting, variational quantum eigensolver, quantum noise simulation,
reproducible benchmarking

---

## 2. Introduction

Computational methods for molecular science divide broadly into two families.
*Data-driven* methods learn a mapping from molecular structure to a property of
interest from examples, and are fast but bounded by the data available.
*First-principles* methods solve approximations to the electronic Schrödinger
equation, and are in principle accurate but scale steeply with system size.
Each has limitations the other does not share, which is why their combination
is of research interest.

Quantum computing enters this picture because the electronic structure problem
is, in a specific sense, natural for quantum hardware: the state of a molecule
is a quantum state, and representing it on a quantum register avoids the
exponential classical cost of storing a general wavefunction. The Variational
Quantum Eigensolver (VQE) is the algorithm most often proposed for current
noisy devices, pairing a parameterised quantum circuit with a classical
optimiser. Whether VQE will ever outperform classical methods on molecules of
practical interest is an open question, and not one this project claims to
answer.

OTODUS QUANTARA approaches the question from the opposite direction. Rather
than attempting to demonstrate benefit, it asks what would have to be true
before a demonstration of benefit could be believed, and then builds and
validates those preconditions. The project's working assumption is that most of
the difficulty in this field is evidential rather than computational: it is
easy to produce a number, and hard to produce a number that withstands
scrutiny.

The project is organised as five modules, of which two are implemented
(a classical molecular AI engine and a quantum electronic-structure engine),
one is specified but not built (MolLM-0, an intended molecular intelligence
layer), and two are future research directions (biological target analysis and
drug-discovery workflows). This proposal is explicit about which is which,
because the gap between a named directory and a working system is precisely the
kind of overstatement the project exists to avoid.

---

## 3. Background and Research Context

### 3.1 Molecular property prediction

Predicting a molecule's physicochemical properties from its structure is a
long-standing task. Aqueous solubility is a standard benchmark: it matters
practically for drug formulation, and the Delaney ESOL dataset [1] provides
1,128 molecules with measured values, making it small enough for rapid
methodological work and large enough to be non-trivial.

Molecules can be represented for learning in several ways. *Descriptors* are
hand-computed physicochemical quantities such as molecular weight and polar
surface area. *Fingerprints*, such as extended-connectivity fingerprints [2],
encode the presence of circular substructures as a bit vector. *Molecular
graphs* represent atoms as nodes and bonds as edges, and are consumed by graph
neural networks, typically within the message-passing framework [3], which
learn a representation rather than relying on a prescribed one.

A critical and frequently mishandled issue is how data are split for
evaluation. Molecules in a dataset often share a common core structure, or
*scaffold* [4]. Under a random split, closely related molecules appear on both
sides of the train/test boundary, and a model can score well by recognising
familiar scaffolds rather than by generalising. Scaffold-based splitting is
the stricter and more realistic protocol, and benchmark studies such as
MoleculeNet [5] report markedly lower performance under it. This project uses
scaffold-grouped splitting throughout.

### 3.2 Molecular electronic structure

The electronic energy of a molecule is obtained by solving the electronic
Schrödinger equation under the Born–Oppenheimer approximation. The
*Hartree–Fock* method provides a mean-field solution in which each electron
moves in the averaged field of the others; the difference between the exact
energy and the Hartree–Fock energy is the *correlation energy*. For the H₂
molecule in the minimal STO-3G basis, the problem is small enough that the
exact solution can be obtained by direct diagonalisation, which makes it an
ideal validation system: the right answer is known independently of any
quantum algorithm.

*Chemical accuracy*, conventionally 1.6 × 10⁻³ Hartree (1 kcal/mol), is the
error threshold below which computed energies are considered useful for
chemistry. It is used as the acceptance criterion throughout this project.

### 3.3 Quantum simulation of molecules

To place a molecular problem on a quantum computer, the fermionic Hamiltonian
must be rewritten in terms of qubit operators. Several *fermion-to-qubit
mappings* exist — Jordan–Wigner [6], parity, and Bravyi–Kitaev [7] — which
yield the same spectrum but differ in the structure and locality of the
resulting operators [8]. Molecular symmetries such as conserved particle
number allow some qubits to be eliminated by *tapering*.

The VQE [9] prepares a trial state with a parameterised circuit and minimises
its energy expectation classically. Its accuracy depends on whether the chosen
*ansatz* can represent the true ground state. Chemically motivated ansätze such
as unitary coupled cluster respect molecular symmetries by construction;
*hardware-efficient* ansätze [10] use whatever gates a device implements
cheaply and have no such guarantee — a distinction that becomes concrete in
this project's results. The theoretical framework for variational hybrid
algorithms, including the measurement cost of estimating energies, is set out
in [11].

### 3.4 Noise and error mitigation

Current quantum hardware is noisy, a regime described as NISQ [12]. Two noise
mechanisms matter for VQE. *Depolarising noise* drives a quantum state toward
the maximally mixed state and is applied after gates. *Readout noise* flips
measurement outcomes and acts on the classical results rather than the quantum
state. Their effects on an optimisation are not equivalent, and separating them
is one of the things this project has measured.

Error *mitigation* attempts to recover accurate expectation values without full
error correction. Readout error can be inverted using a calibration matrix.
Zero-noise extrapolation [13, 14] deliberately amplifies noise, measures how
the result degrades, and extrapolates back to the zero-noise limit. Both are
implemented and evaluated in the completed work.

Reviews of the field as a whole are given in [15] and [16]. Simulations in this
project use PennyLane [17].

---

## 4. Research Problem

The central problem this project addresses is **evidential rather than
computational**: in both molecular machine learning and variational quantum
chemistry, it is considerably easier to produce a favourable number than to
produce one that survives scrutiny. Four specific manifestations motivate the
proposed work, and each was identified from measurements in this project rather
than from the literature alone.

**First, learned molecular representations do not reliably outperform
engineered ones at small data scale, and evaluation protocol decides the
answer.** This project's own graph neural network appeared competitive with a
Ridge baseline under one protocol and measurably worse under a stricter one.
The difference was not in the models but in whether the epoch at which the
network was evaluated had been chosen using the same data it was scored on.
Conclusions in this area are therefore protocol-sensitive to a degree that is
easy to underestimate.

**Second, generalisation across molecular scaffolds is the operative
difficulty.** A model that interpolates among structurally similar molecules is
of limited practical use; the relevant question is how it behaves on an
unfamiliar core structure. Scaffold-grouped evaluation is substantially harsher
than random splitting, and performance figures reported without stating the
split protocol are not comparable.

**Third, electronic-structure references are frequently self-validated.** If
the reference energy and the algorithm being tested against it originate from
the same software stack, then agreement between them demonstrates internal
consistency and nothing more. A systematic error in the shared component is
invisible to every test built on top of it. This is the condition that
currently obtains in this project's quantum engine, and recognising it is the
reason the first proposed objective is independent cross-validation.

**Fourth, a variational quantum algorithm can report a plausible energy while
describing an unphysical state.** This project measured it directly: 80 runs
converged to energies that looked reasonable while ending outside the
two-electron singlet sector — the wrong number of electrons, or the wrong spin.
Energy alone is an insufficient acceptance criterion. Because an unconstrained
ansatz explores a space larger than the physical one, validation must check the
state's quantum numbers explicitly, and most reported VQE results do not say
whether this was done.

Underlying all four is the difficulty of **evaluating whether quantum methods
offer practical benefit over classical baselines at all**. On systems small
enough to simulate, the classical method wins by construction. On systems large
enough to be interesting, no exact reference exists against which to check the
quantum result. The regime in which a fair comparison is possible is therefore
narrow, and a credible research programme must say honestly which side of that
boundary it is on.

To be clear about what is *not* claimed: classical methods are not universally
inadequate. For the problems studied here they are entirely adequate, and in
the classical comparison the simpler method won. The problem is not that
classical methods fail but that the conditions under which anything might
outperform them have not been established with sufficient care.

---

## 5. Research Gap

Four gaps are identified, each evidenced by the current repository state rather
than asserted.

**Gap 1 — No independent validation of the electronic-structure reference.**
The Hartree–Fock and exact ground-state energies in QEXP-0001 both originate
from PennyLane's differentiable Hartree–Fock pipeline. They are cross-checked
by two diagonalisation routines (dense numpy and sparse scipy, agreeing
exactly) and verified to lie in the correct symmetry sector, but they have
never been compared against a second, independent electronic-structure code.
Experiments QEXP-0002 through QEXP-0006 all load this single frozen reference
and refuse to run without it. **One unverified quantity therefore underpins the
entire quantum programme.** The project's own documentation records this gap.

**Gap 2 — An unresolved symmetry-sector failure.** The validation check
requiring every converged state to satisfy ⟨N⟩ = 2 and ⟨S²⟩ = 0 fails in both
QEXP-0003 and QEXP-0004. The cause is identified — the hardware-efficient
ansatz has no symmetry structure — but no symmetry-preserving alternative has
been implemented and evaluated against it.

**Gap 3 — Asymmetric evidential standards between the two engines.** The
quantum engine carries 203 automated tests, all passing, with pre-registered
hypotheses and generated reports. The classical engine has **no test suite at
all**, no README, and its held-out test split has never been evaluated. The two
halves of the project are not held to the same standard, which undermines any
future comparison between them.

**Gap 4 — No defined protocol for fair classical–quantum comparison.** The
project has produced classical results and quantum results but has never
specified the conditions under which they could meaningfully be compared: what
accuracy target, what resource accounting, what would count as evidence either
way. Without this, accumulating more results on either side does not advance
the central question.

A fifth observation is relevant to scope rather than being a research gap:
three of the five architectural components (MolLM-0, the biological engine, the
drug-discovery engine) contain no code. They are design intent, and this
proposal treats them accordingly.

---

## 6. Research Aim

To establish an independently validated, reproducible foundation for comparing
classical molecular machine learning with variational quantum
electronic-structure methods on small molecular systems, and to characterise
the conditions under which each approach is reliable — without asserting
quantum advantage.

The emphasis is deliberately on *foundation* rather than on demonstration. The
project's position is that the preconditions for a credible comparison are not
yet in place, in this project or generally, and that establishing them is a
worthwhile and self-contained research contribution.

---

## 7. Specific Research Objectives

Objectives O1, O2 and O5 constitute the **committed scope** for the current
research period. O3 is substantially complete. O4 and O6 are identified as
future work and are not committed.

**O1 — Independently cross-validate the molecular electronic-structure
reference.** *(Committed.)*
Compute the H₂/STO-3G Hartree–Fock and exact ground-state energies using a
second, independent electronic-structure code, in an isolated environment, and
compare against the frozen reference across at least three bond lengths.
*Measurable criterion:* agreement within a tolerance pre-registered before the
comparison is run; any disagreement exceeding chemical accuracy reported as a
significant negative result.

**O2 — Resolve the symmetry-sector failure through symmetry-preserving ansatz
design.** *(Committed.)*
Characterise the conditions producing out-of-sector convergence, implement a
particle-conserving ansatz, and evaluate it against the hardware-efficient
baseline on identical budgets.
*Measurable criterion:* ⟨N⟩ = 2 and ⟨S²⟩ = 0 in 100% of runs for the proposed
ansatz, with the currently failing check passing and the hardware-efficient
comparison retained for contrast.

**O3 — Characterise finite-shot and noise-induced optimisation error.**
*(Substantially complete; extension proposed.)*
Already delivered by QEXP-0004 to QEXP-0006 across 580 runs. Remaining work is
to repeat the principal findings on the Objective 2 ansatz, to test whether
they are properties of the noise or of the circuit.
*Measurable criterion:* each noise finding either reproduced on the new ansatz
or explicitly reported as ansatz-specific.

**O4 — Establish a fair classical-versus-quantum benchmarking protocol.**
*(Future work.)*
Define accuracy targets, resource accounting and reliability criteria under
which a comparison would be meaningful, with pre-registered predictions.
*Measurable criterion:* a written protocol specifying in advance what would
count as evidence in either direction, with the limits of simulated quantum
execution stated.

**O5 — Bring the classical engine to the quantum engine's standard of
evidence.** *(Committed.)*
Build a test suite covering graph construction, featurisation, split handling
and the network; populate the project documentation; and conduct a single
pre-registered held-out test evaluation of the best-justified model.
*Measurable criterion:* a passing test suite including a leakage test that
fails if any scaffold group spans a split boundary, and one test-set evaluation
whose protocol was fixed before the split was opened.

**O6 — Specify the integration interface for MolLM-0.** *(Future work;
specification only.)*
Define in writing how validated classical and quantum components would exchange
molecular information. No implementation is proposed, because the components
beneath it are not yet validated.
*Measurable criterion:* an interface specification with data contracts and a
reproducible evaluation plan, reviewed but not built.

---

## 8. Research Questions

Each question is paired with the objective that addresses it and the evidence
that would answer it.

**RQ1 — How effectively can classical molecular representations predict
molecular properties under scaffold-based evaluation, and does a learned graph
representation outperform engineered features at this data scale?**
*Addressed by:* O5. *Evidence:* grouped cross-validation already completed
(EXP-0015), extended by one pre-registered held-out test evaluation.
*Current partial answer:* no — the combined Ridge baseline outperformed the
graph network on all three metrics in four of five folds.

**RQ2 — How reliably can a quantum chemistry workflow reproduce independently
validated molecular reference energies?**
*Addressed by:* O1. *Evidence:* comparison of this project's frozen reference
against an independent code across multiple geometries, with a pre-registered
tolerance. *Current answer:* unknown — the reference has never been
independently checked, which is why this is the first objective.

**RQ3 — How do ansatz design and symmetry constraints affect VQE reliability,
and specifically can a symmetry-preserving ansatz eliminate the out-of-sector
convergence currently observed?**
*Addressed by:* O2. *Evidence:* sector membership rates, energy accuracy and
convergence behaviour for symmetry-preserving versus hardware-efficient ansätze
under identical budgets. *Current partial answer:* the failure is real and
ansatz-attributable — 80 runs ended out of sector, almost all
hardware-efficient, while the UCCSD-style circuit never left it.

**RQ4 — How do finite-shot measurement uncertainty and different noise
mechanisms influence VQE optimisation, and are those effects properties of the
noise or of the optimiser?**
*Addressed by:* O3. *Evidence:* the completed shot and noise sweeps, extended
to the Objective 2 ansatz. *Current partial answer:* substantially
characterised. Noise biases energies upward at every rate tested; readout and
depolarising noise damage parameters differently; and part of what appeared to
be a noise effect proved to be an artefact of the optimiser's step rule rather
than of the noise itself.

**RQ5 — Under what conditions could quantum computational methods provide
measurable benefits relative to classical approaches, and is a fair comparison
possible at the scales accessible to this project?**
*Addressed by:* O4. *Evidence:* a comparison protocol with declared conditions.
*Expected answer, stated honestly in advance:* **not at these scales.** For H₂
in a minimal basis the classical method is exact and immediate. The research
contribution is to specify what would have to change for the question to become
empirical, not to answer it affirmatively.

**RQ6 — How can validated classical molecular learning and quantum chemistry
components be integrated into a reproducible molecular intelligence
architecture?**
*Addressed by:* O6. *Evidence:* a written interface specification.
*Current answer:* premature to attempt — the integration layer is an empty
directory and its dependencies are not yet validated.

---

## 9. Proposed Conceptual Architecture

The Mermaid source for the architecture diagram is provided as
`OTODUS_QUANTARA_Architecture.mmd`, and the research-phase diagram as
`OTODUS_QUANTARA_Research_Timeline.mmd`. Both distinguish implemented
components from proposed ones by border style and colour. The classification
below is the authoritative version.

| Component | Classification | Basis |
|---|---|---|
| **A. Classical AI Engine-0** | **Partially implemented** | 8 modules: molecular graph construction, descriptors, Morgan fingerprints, message-passing GNN, dataset/dataloader/collate, Ridge baselines. No test suite. |
| **B. Quantum Engine-0** | **Implemented** | 24 modules: geometry, Hamiltonian construction, three mappings with tapering, ansätze, statevector and density-matrix simulation, shot estimator, noise channels, three optimisers, two mitigation methods. 203 passing tests. |
| **C. MolLM-0** | **Proposed** | Directory `mollm-0/` contains **zero files**. Intended as a molecular intelligence layer coordinating representations across engines. Objective O6 proposes specifying its interface only. |
| **D. Biological Engine-0** | **Future research** | Directory `protein-analysis/` contains **zero files**. Intended for protein target analysis and protein–ligand interaction research. |
| **E. Drug Discovery Engine-0** | **Future research** | **No directory exists.** Intended for candidate evaluation and integrated discovery workflows. |

The architecture is layered: a data layer (dataset, frozen splits, molecular
geometry) feeds the two implemented engines, which in the proposed design would
both feed MolLM-0, which would in turn feed the biological and discovery layers.
Only the first two layers exist. The diagram marks the two open validation gaps
— the uncross-validated reference and the symmetry failure — as blocking
constraints on the quantum path, because that is their actual role.

---

## 10. Methodology

### 10.1 Classical AI methodology

**Data preparation.** The Delaney ESOL dataset (1,128 molecules; target:
measured log solubility in mol/L) is audited before use for duplicates,
stereochemistry-related duplicate groups, and duplicate labels. A leakage audit
precedes split construction.

**Splitting.** Molecules are grouped by Bemis–Murcko scaffold and split by
group, producing a frozen manifest of 902 training, 113 validation and 113 test
molecules. Group membership, not molecule identity, defines the boundary, so
structurally related molecules cannot straddle it. The manifest is version
controlled and loaded rather than recomputed.

**Representation.** Three representations are compared: physicochemical
descriptors; Morgan circular fingerprints; and molecular graphs with atom
features (element, degree, charge, aromaticity, hybridisation) and bond
features (type, conjugation, ring membership).

**Models.** A message-passing graph neural network (64 hidden units, 2 layers,
dropout 0.1, global mean pooling, MLP head) is compared against Ridge
regression on descriptors, on fingerprints, and on both combined, with a mean
predictor as a floor.

**Evaluation.** The primary protocol is GroupKFold cross-validation on the
training split: 5 outer folds grouped by scaffold, with Ridge regularisation
selected by 3 inner folds *within each outer training part*, so the evaluation
fold never informs selection. The network is trained at three seeds with a
**pre-registered fixed epoch count** and the final-epoch model evaluated — no
early stopping and no best-epoch selection, because selecting the epoch on the
evaluation data biases the estimate. Targets are standardised per fold from
that fold's training part only. Fold integrity is verified programmatically:
no group in two folds, every molecule evaluated exactly once.

**Proposed addition (O5).** A test suite covering each stage, including a
leakage test that fails if any scaffold group spans a split boundary; and one
pre-registered held-out test evaluation, with model and metrics fixed in
advance, opening the test split exactly once.

### 10.2 Quantum chemistry methodology

**System.** H₂ at a bond length of 0.735 Å in the STO-3G minimal basis: 2
electrons, 4 spin orbitals, 4 qubits, 15 Pauli terms under Jordan–Wigner.

**Reference.** Hartree–Fock and exact ground-state energies are computed and
*frozen* as a JSON artifact. Every downstream experiment loads this artifact
and refuses to run if it is missing or reports failing checks, rather than
computing its own ground truth. Exact energies are obtained by two independent
diagonalisation routines (dense and sparse) and required to agree.

**Unit safety.** Geometry units are guarded: a geometry declared in Bohr but
supplied in Ångström raises before any solver executes. This guard exists
because the error is silent and large — 0.2467 Ha, or 154× chemical accuracy.

**Mappings.** Jordan–Wigner, parity and Bravyi–Kitaev are constructed and
required to reproduce the same spectrum; tapering is validated to preserve the
correct symmetry sector.

**Proposed addition (O1).** Independent recomputation in an isolated
environment using a second electronic-structure code, compared across at least
three bond lengths against a pre-registered tolerance.

### 10.3 VQE methodology

**Ansätze.** A chemically motivated UCCSD-style circuit (including a tied
two-parameter variant) and hardware-efficient RY+CNOT circuits at depths 1, 2
and 3, so that the effect of symmetry structure is measurable rather than
assumed.

**Optimisation.** Adam with parameter-shift gradients, SPSA [18] for the
sampled objective, and L-BFGS-B, with fixed seeds throughout.

**Validation.** Every run is checked for (i) the variational bound, (ii)
gradient correctness against finite differences, (iii) a negative control in
which the VQE must track a deliberately corrupted Hamiltonian, (iv) bitwise
determinism under repeated seeds, and (v) **symmetry-sector membership**:
⟨N⟩ = 2 and ⟨S²⟩ = 0. Criterion (v) currently fails and is reported rather
than suppressed.

**Proposed addition (O2).** A particle-conserving ansatz evaluated against the
hardware-efficient baseline, with multiple restarts and convergence analysis,
and sector membership promoted to a hard acceptance criterion.

### 10.4 Noise and error-mitigation methodology

**Noise model.** Synthetic, illustrative rates — **not a calibrated model of
any device**, a point stated in every report. Depolarising channels are applied
per gate after circuit decomposition; readout error is applied as a classical
bit-flip channel on measurement outcomes. The distinction is material: gate
noise acts on the density matrix, readout noise on the outcomes, and a
weight-k Pauli expectation is multiplied by (1 − 2r)^k.

**Simulation.** Density-matrix simulation with a validated fast numpy path,
cross-checked against PennyLane's reference mixed-state device.

**Mitigation.** Readout-error inversion via the calibration matrix, and
zero-noise extrapolation by local gate folding at scale factors 1, 3, 5 with
Richardson extrapolation.

**Reporting.** Both the **reported (noisy) energy** — what a device would
actually see — and the **exact energy at the final parameters** are recorded,
the latter being an oracle no device has. Distributions across seeds are
reported, never best-of-N.

### 10.5 Benchmarking and validation methodology

Five practices are applied uniformly to the quantum engine and are proposed for
extension to the classical engine.

1. **Pre-registration.** Hypotheses and their falsification conditions are
   written before the experiment runs and committed alongside the results, so
   predictions cannot be adjusted to match outcomes.
2. **Generated reports.** Numerical values in reports are produced by the run
   itself, not transcribed, so a prose correction cannot silently move a
   number.
3. **Visible failure.** Failed checks remain in the report and in the machine
   readable results. Validation checks (testing the instrument) are kept
   separate from prediction outcomes (testing the hypothesis), so a falsified
   prediction does not mark the experiment as broken.
4. **Determinism and reuse verification.** Fixed seeds must give bitwise
   identical results. Where results are reused across experiments, one reused
   cell is re-run from scratch and required to reproduce field-by-field.
5. **Resource accounting.** Wall time, evaluation counts, total shots and
   memory are recorded per experiment.

---

## 11. Work Completed So Far

A detailed audit trail is provided in `OTODUS_QUANTARA_Evidence_Register.md`
and a narrative account in `OTODUS_QUANTARA_Research_Progress_Report.md`.

### 11.1 Classical AI experiments

Fifteen experiments (EXP-0001 to EXP-0015), of which the following are
substantive:

- **EXP-0001 to EXP-0007** — dataset inspection, scaffold analysis, duplicate
  audit, stereochemistry audit, duplicate-label analysis, dataset preparation
  and leakage audit, and scaffold-split robustness. Output: the frozen
  902/113/113 manifest.
- **EXP-0008 to EXP-0010** — descriptor, fingerprint and combined baselines;
  random-forest baselines.
- **EXP-0011 to EXP-0013** — graph batching, split-aware dataset, dataloader
  integration. These delivered engine modules rather than experiment
  directories.
- **EXP-0014** — GNN training baseline.
- **EXP-0015** — grouped cross-validation comparing GNN against Ridge.

### 11.2 Quantum experiments

Six experiments (QEXP-0001 to QEXP-0006), all completed, all on H₂/STO-3G:

- **QEXP-0001** — reference energy validation. 6/6 checks passed.
- **QEXP-0002** — fermion-to-qubit mapping and tapering invariance. Passed.
- **QEXP-0003** — statevector VQE against the frozen reference. **5/6 checks
  passed; the symmetry check failed and is reported.**
- **QEXP-0004** — finite-shot VQE. **5/6 checks passed; the same symmetry check
  failed.**
- **QEXP-0005** — noisy VQE. 7/7 checks passed. 280 runs, 1.57 × 10⁹ shots,
  5.82 hours.
- **QEXP-0006** — shot-count dependence of the noisy ceiling. 8/8 checks
  passed. 300 runs, 6.20 × 10⁹ shots, 1.50 hours. **Falsified a pre-registered
  hypothesis and corrected QEXP-0005.**

QEXP-0007 (LiH feasibility) and QEXP-0008 (consolidated benchmark) are
**planned and not started**.

### 11.3 Verified results

All figures below are traceable to machine-readable artifacts, not to report
prose.

**Reference energies (QEXP-0001):**

| Quantity | Value (Ha) |
|---|---|
| Hartree–Fock energy | −1.1169989969 |
| Exact ground-state energy | −1.1373060360 |
| Correlation energy | −0.0203070391 |
| First excitation gap | 0.6009359565 |
| Dense vs sparse diagonalisation difference | 0.0 (exact) |

**Classical model performance** — see Section 12.

**Test coverage:** 203 automated tests across six quantum suites, all passing.
Zero tests for the classical engine.

---

## 12. Preliminary Results and Discussion

### 12.1 Classical: the engineered baseline outperformed the learned representation

Under scaffold-grouped five-fold cross-validation on the 902-molecule training
split (551 scaffold groups):

| Model | MAE (mean ± sd) | RMSE (mean ± sd) | R² (mean ± sd) |
|---|---|---|---|
| **Combined Ridge** (descriptors + fingerprints) | **0.6403 ± 0.0278** | **0.8663 ± 0.0308** | **0.8135 ± 0.0285** |
| Molecular GNN | 0.7049 ± 0.0521 | 0.9423 ± 0.0622 | 0.7728 ± 0.0702 |
| Descriptor Ridge | 0.7939 ± 0.0431 | 1.0468 ± 0.0636 | 0.7280 ± 0.0424 |
| Mean baseline | 1.6230 ± 0.1638 | 2.0276 ± 0.1672 | −0.0043 ± 0.0042 |

*Units: MAE and RMSE in log solubility units (log mol/L); R² dimensionless.*

Per-fold paired MAE differences (GNN minus Combined Ridge) were +0.1925,
+0.0980, +0.0165, −0.0432 and +0.0591: a mean difference of **+0.0646**, with
the Ridge baseline better in **four of five folds**.

**Discussion.** The result is reported as measured, including the direction
that is less flattering to the more sophisticated method. Three observations
follow. First, with 902 training molecules the higher-capacity model has
insufficient data to learn a representation that beats well-chosen engineered
features; this is consistent with the literature on small molecular datasets.
Second, the network's fold-to-fold variance is roughly twice the baseline's
(MAE standard deviation 0.0521 against 0.0278), which is the expected signature
of a flexible model fitted to limited data. Third, and most instructive, an
earlier experiment (EXP-0014) appeared to show the network ahead — validation
MAE 0.7494 against 0.7635 — but that figure was obtained at "epoch 124 of 150",
an epoch selected using the same validation set it was then scored on. The
project identified this bias itself and corrected it; the configuration for
EXP-0015 records the use of a fixed epoch count as "the bias corrected from
EXP-0014".

**The methodological lesson is the substantive finding here**: the apparent
ranking of the two methods reversed under a change of evaluation protocol
alone, with no change to either model. This is precisely why the proposed work
treats protocol rigour as a research objective rather than as housekeeping.

**What this does not establish.** It does not show that graph neural networks
are inferior for molecular property prediction. It shows that this
architecture, at this data scale, under this protocol, did not outperform this
baseline. It justifies continued investigation of learned representations —
with more data, richer features, or pretraining — and it supplies an honest
baseline that any future quantum-assisted method would have to beat. The
held-out test split remains unopened, so no generalisation claim is made.

### 12.2 Quantum: validated implementation, with two instructive failures

**The reference is internally sound.** Dense and sparse diagonalisation agree
exactly, the ground state is confirmed to have two electrons and zero total
spin, results are bitwise deterministic, and the energy minimum lies at the
expected bond length. A unit-confusion guard catches an error that would
otherwise shift the energy by 154× chemical accuracy.

**Failure 1 — a variational circuit can report a plausible energy for an
unphysical state.** The check requiring ⟨N⟩ = 2 and ⟨S²⟩ = 0 fails in
QEXP-0003 and again in QEXP-0004. Eighty runs end outside the two-electron
singlet sector, almost all using the hardware-efficient ansatz, which has no
symmetry structure to constrain the optimiser. The UCCSD-style ansatz never
left the sector and reached the ground state from every initialisation.
Hardware-efficient behaviour was depth-dependent: 1 of 10 runs within chemical
accuracy at depth 1, rising to 9 of 10 at depth 3.

*Implication:* energy is an insufficient acceptance criterion for VQE. This
failure is left visible in the reports, and it is the direct motivation for
Objective 2.

**Failure 2 — a pre-registered hypothesis was falsified, correcting the
project's own earlier conclusion.** QEXP-0005 argued that depolarising noise
shrinks energy contrast while leaving the variational minimiser in place,
reasoning from the fact that a global depolarising channel acts as an affine
map on the energy and therefore preserves the location of the minimum.
QEXP-0006 pre-registered this as prediction A1 and **falsified it**. The affine
argument holds for a single global channel applied to the final state, but not
for noise inserted after each of 64 gates: there, each Hamiltonian term is
attenuated by the noise in its own causal past, and the attenuation is
weight-dependent (0.646, 0.592, 0.490 for Pauli weights 1, 2 and 4 at
p₂ = 0.01). The noisy energy is therefore a **different Hamiltonian, not a
rescaled one**, with a different ground state. The worst depolarising floor is
1.169 × 10⁻³ Ha at a parameter displacement of 5.353 × 10⁻².

**A unifying relation.** Across every noise setting in the grid — depolarising,
readout and combined — the accuracy floor satisfies
`floor = ½ · E″ · ‖Δθ‖²` with a single constant of 0.408020, varying by only
9.8 × 10⁻⁵ across the grid, against a directly measured value of
½ ∂²E/∂θ₀² = 0.408091 (agreement 7.0 × 10⁻⁵). In
words: **the accuracy ceiling is set by how far the noise moved the minimum,
not by which channel moved it.** This relation was found after the sweep and is
labelled post-hoc throughout, not presented as a pre-registered result.

**Noise and mitigation findings (QEXP-0005, 280 runs).** Energy bias is upward
at all six noisy settings; the smallest, at readout rate r = 0.01, is already
+2.776 × 10⁻² Ha, or **17.4× chemical accuracy**. Readout noise damages
parameters more than depolarising noise per unit of reported bias, in four of
four matched pairs. Readout inversion is exact (worst residual
8.882 × 10⁻¹⁶ Ha) and does nothing for depolarising noise. Zero-noise
extrapolation was predicted to overshoot at high depolarising rates; it did
not, helping at all three rates tested.

**A finding about the optimiser rather than the noise.** A follow-up
investigation established that runs end systematically *short* of their noisy
optimum — in 99 of 120 SPSA runs, but only 58 of 120 for Adam. The cause is the
step rule: SPSA steps in proportion to the gradient magnitude, so attenuating
the energy scale shortens every step, whereas Adam divides by the gradient's
own scale and is unaffected. A causal test confirmed it: multiplying the
objective by a constant scales signal and sampling noise together, holding
signal-to-noise exactly fixed while restoring step length, and the shortfall
collapsed in four of four settings onto the predicted value. Had the cause been
lost gradient *resolution* — the mechanism QEXP-0005 had proposed — holding
resolution fixed would have changed nothing.

*Implication:* effects attributed to quantum noise may be artefacts of the
classical optimiser. Distinguishing the two requires an intervention that
changes one while holding the other fixed, which is a methodological point of
general relevance to VQE studies.

### 12.3 What the quantum work does and does not demonstrate

It demonstrates that the implementation is correct, that the project can
characterise variational algorithm behaviour under measurement and noise with
some rigour, and that it will falsify its own published conclusions when the
evidence requires. It does **not** demonstrate any computational benefit from
quantum methods. Every result concerns one molecule, in a minimal basis, under
simulated noise with illustrative rates, on classical hardware. None of these
findings should be read as general laws of quantum computation; they are
properties of the systems measured, and the reports say so.

---

## 13. Limitations and Challenges

**Scientific scope.**

1. **A single molecule in a minimal basis.** All quantum work concerns H₂ in
   STO-3G at one geometry, with at most 4 qubits and 15 Hamiltonian terms.
   Findings do not transfer automatically to larger systems.
2. **Synthetic noise with illustrative rates.** The noise model is not
   calibrated to any device. Two-qubit depolarising is a product approximation
   that generates no correlated two-qubit error, and readout error is modelled
   as symmetric and independent, whereas real readout is asymmetric and
   correlated.
3. **Oracle dependence.** Several central quantities — the exact energy at the
   final parameters, the distance to the noise-free optimum — require knowing
   the answer in advance. They describe what noise does to a VQE; they are not
   a protocol a device could follow.
4. **No independent reference validation.** Addressed by Objective 1 and
   currently the project's most significant limitation.
5. **An open symmetry failure.** Addressed by Objective 2.
6. **Post-hoc relations are labelled as such.** The floor relation and the
   shortfall model were formulated after seeing the data they explain, and the
   shortfall model leaves a consistent 1.11–1.16× prefactor unexplained.

**Classical scope.**

7. **ESOL is small and narrow.** 1,128 molecules, a single property, measured
   by varying experimental protocols, with a label distribution that limits
   what can be concluded about chemical space generally. Good results on ESOL
   do not imply good results on other properties.
8. **The held-out test split is unopened**, so no generalisation claim is
   made. It can be opened exactly once.
9. **No classical test suite**, no classical README, and empty project
   documentation files. Addressed by Objective 5.
10. **EXP-0014's headline figure is optimistically biased** by validation-set
    epoch selection, and is superseded by EXP-0015.

**Resources.**

11. **7.71 GB of system memory, no GPU, no quantum hardware.** Dense
    ground-truth construction reaches 4.0 GB at 14 qubits, so BeH₂ has no dense
    reference option on this machine; anything beyond roughly 10 qubits
    requires sparse methods.
12. **Environment isolation constraints.** Quantum chemistry packages are
    deliberately not installed in the working environment because their
    numerical dependency constraints could break the classical pipeline. Any
    independent validation requires a separate environment.
13. **Wall-time cost.** The largest completed experiment took 5.82 hours.

**Structural.**

14. **Three of five architectural components contain no code.** MolLM-0 and the
    biological and drug-discovery engines are design intent. The project is not
    an integrated platform and is not described as one.

---

## 14. Proposed Future Research Plan

The full phased plan, with dependencies and revision conditions, is in
`OTODUS_QUANTARA_Research_Roadmap.md`. A summary follows.

**Committed scope (O1, O2, O5):**

- **Phase 1 — Independent reference validation (2–3 weeks).** Install a second
  electronic-structure code in an isolated environment; recompute H₂/STO-3G
  Hartree–Fock and exact energies; compare against the frozen reference across
  three bond lengths with a pre-registered tolerance.
- **Phase 2 — Symmetry-preserving VQE (6–8 weeks).** Characterise the
  out-of-sector failure; implement and evaluate a particle-conserving ansatz;
  multi-restart convergence analysis; sector membership as a hard criterion.
- **Phase 5a — Classical evidence standard (4–5 weeks).** Build the classical
  test suite including a leakage test; populate documentation; conduct one
  pre-registered held-out test evaluation.

**Proposed future work (O3 extension, O4, O6):** repeating noise findings on
the new ansatz; defining a fair comparison protocol; specifying the MolLM-0
interface without building it.

**Future research, not scheduled:** biological integration and the integrated
discovery platform. No claim is made that these will be reached.

**Critical dependencies.** Independent reference validation precedes any
stronger VQE claim. Reliable symmetry-preserving VQE precedes expanded noise
work. Classical baselines precede any claim about quantum benefit. Components
are validated before integration.

---

## 15. Expected Research Contributions

**C1 — An independently validated molecular electronic-structure reference**
for H₂/STO-3G, with the comparison methodology documented so it can be applied
to larger systems. This converts a self-consistent reference into a verified
one and removes a single point of failure beneath six experiments.

**C2 — A characterisation of symmetry-sector failure in VQE, with a resolution.**
The project has measured a failure mode that is rarely reported: converged
states with plausible energies but the wrong electron count or spin. The
contribution is both the characterisation and a demonstrated remedy, with the
unconstrained baseline retained so the contrast is visible.

**C3 — A reproducible methodology for noise-aware VQE study.** Pre-registration
with stated falsification conditions, generated rather than transcribed
reports, visible failed checks, separation of instrument validation from
hypothesis testing, bitwise determinism, and verified result reuse. This is
transferable independently of the specific molecular findings.

**C4 — Empirical findings on noise and optimiser interaction.** Including the
weight-dependent attenuation result that distinguishes per-gate from global
depolarising noise; the relation between accuracy floor and parameter
displacement; and the demonstration that an effect attributed to quantum noise
was in part an artefact of the classical optimiser's step rule. The last is a
cautionary methodological result of general relevance.

**C5 — An honest classical baseline for molecular solubility prediction under
scaffold-grouped evaluation**, including the negative result that an engineered
representation outperformed a learned one at this data scale, and the
demonstration that the apparent ranking reversed under a change of evaluation
protocol alone.

**C6 — A validated foundation and interface specification** for future
integration, with components classified by implementation status so that the
boundary between demonstrated and intended work is explicit.

Contributions C4 and C5 include negative and self-correcting results. These are
presented as contributions rather than setbacks: a research programme that
publishes only its confirmations provides little evidence about its own
reliability.

---

## 16. Required Software, Hardware and Computational Resources

**Current environment (verified):**

| Item | Version / value |
|---|---|
| Python | 3.12.10 (CPython) |
| PennyLane | 0.45.1 |
| NumPy | 2.5.5 |
| SciPy | 1.18.1 |
| Platform | Windows 11 (10.0.26300) |
| System memory | 7.71 GB total |
| GPU | None |
| Quantum hardware | None |

Additional classical dependencies: RDKit (molecular parsing, descriptors,
fingerprints, scaffold decomposition), PyTorch (graph neural network),
scikit-learn (Ridge, grouped cross-validation), pandas and Matplotlib.

**Deliberately not installed:** `qiskit`, `qiskit-nature`, `qiskit-aer`,
`pyscf`, `openfermion`, `openfermionpyscf`. The working environment carries the
functioning classical pipeline, and these packages impose NumPy and SciPy
constraints that could break it.

**Additional resources required for the proposed work:**

1. **An isolated Python environment** for independent electronic-structure
   validation (Objective 1), containing PySCF or an equivalent. This must not
   share the working environment. No licence cost; PySCF is open source.
2. **Approximately 20–30 hours of CPU wall time** across the proposed phases,
   based on measured costs (QEXP-0005: 5.82 h; QEXP-0006: 1.50 h). No
   specialised hardware is needed for the committed scope.
3. **No quantum hardware access is required**, and none is requested. Should
   hardware access become available it would change the research questions
   substantially and would warrant a separate proposal.

**Constraints that shape scope.** The 7.71 GB memory limit means dense
ground-truth construction is viable to roughly 12 qubits (0.25 GB) and not at
14 (4.0 GB). The committed scope stays within 4 qubits.

---

## 17. Research Risks and Mitigation

| # | Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|---|
| R1 | Independent code disagrees with the frozen reference beyond chemical accuracy | Low | **High** — invalidates downstream error figures | Treat as a significant finding, not a setback. Priority shifts to diagnosing the reference; later phases deferred. The tolerance is pre-registered so the outcome cannot be rationalised afterwards. |
| R2 | PySCF will not install on this platform | Medium | Medium | Attempt a second independent package; failing both, compare against published literature values with the weaker evidentiary status stated explicitly. |
| R3 | Symmetry-preserving ansatz converges poorly or stalls | Medium | Medium | Report as a finding. A symmetry-preserving circuit that cannot reach chemical accuracy is itself informative, and the hardware-efficient baseline is retained for comparison. |
| R4 | Held-out test evaluation is substantially worse than cross-validation suggested | Medium | Medium | Expected and acceptable under scaffold splitting. The protocol is pre-registered, the split is opened once, and the result is reported whichever way it falls. |
| R5 | Computational budget exceeded | Low | Low | Experiments are resumable, write results incrementally, and log wall time per cell; a pre-registered stall rule abandons any cell exceeding ten times the median. Demonstrated in QEXP-0006, which finished in 1.50 h against a 1.44 h estimate. |
| R6 | Scope creep toward the unimplemented engines | **Medium** | **High** — the characteristic failure mode of ambitious platform projects | The committed scope is three objectives. MolLM-0 is specification only; biological and discovery work is explicitly unscheduled. Component status is tabulated in every document. |
| R7 | Results overstated in reporting | Low | **High** | Structural safeguards already in place: pre-registration, generated reports, visible failed checks, and an explicit prohibition on quantum-advantage claims recorded in the engine documentation. |
| R8 | Hardware failure or data loss | Low | Medium | Version control with all results, configurations and reports committed; frozen artifacts that downstream experiments refuse to run without. |

The two risks carrying the highest residual exposure are **R1** and **R6**. R1
is mitigated by design: the proposal treats a negative outcome as a result
rather than a failure, which is why independent validation is Objective 1 and
not an afterthought. R6 is mitigated by scope discipline, and it is the point
on which supervisor oversight would be most valuable.

---

## 18. Proposed Timeline

Mermaid source: `OTODUS_QUANTARA_Research_Timeline.mmd`.

**This is a proposal, not a schedule. Nothing is approved or booked.** Durations
estimate part-time undergraduate effort on the hardware described in Section 16,
and exclude time for supervisor feedback and scope revision, which should be
added on top.

| Phase | Objective | Scope | Estimate | Depends on |
|---|---|---|---|---|
| 1 | O1 — Independent reference validation | **Committed** | 2–3 weeks | — |
| 5a | O5 — Classical evidence standard | **Committed** | 4–5 weeks | — (parallel) |
| 2 | O2 — Symmetry-preserving VQE | **Committed** | 6–8 weeks | Phase 1 |
| 3 | O3 — Noise extension | Proposed | 3–4 weeks | Phase 2 |
| 4 | O4 — Benchmarking protocol | Proposed | 4–6 weeks | Phases 1, 2 |
| 5b | O6 — Interface specification | Proposed | 2–3 weeks | Phases 2, 5a |
| 6, 7 | Biological and platform integration | Future | not scheduled | all above |

**Committed scope: approximately 12–16 weeks**, with Phase 5a running alongside
Phases 1 and 2 because it concerns a different engine.

**Proposed supervisor checkpoints:** proposal review and scope revision at the
outset; a mid-period review at the Phase 2 milestone; and a final review.

**Conditions that would require revising this timeline** are stated in advance
in the roadmap, so that revision is a normal research outcome rather than a
justification offered after the fact.

---

## 19. Conclusion

OTODUS QUANTARA has produced a working classical molecular property prediction
pipeline evaluated under scaffold-grouped cross-validation, and a quantum
electronic-structure engine with 203 passing tests and six completed
experiments spanning reference validation, mapping invariance, statevector
VQE, finite-shot VQE and noise characterisation across 580 recorded runs.

The most useful outcomes so far have been the unflattering ones. A
descriptor-based Ridge baseline outperformed the graph neural network, and the
apparent ranking of the two reversed under a change of evaluation protocol
alone. A symmetry validation check fails in two experiments, revealing that a
variational circuit can report a plausible energy while describing a state with
the wrong number of electrons. A pre-registered hypothesis about depolarising
noise was falsified, correcting the project's own earlier published reasoning.
And an effect attributed to quantum noise turned out to be substantially an
artefact of the classical optimiser's step rule.

Taken together these results argue for the project's central position: in this
field the binding constraint is evidential rather than computational. The
proposed research therefore does not attempt to demonstrate quantum benefit. It
sets out to remove the three specific deficiencies that would make any such
demonstration unbelievable — an electronic-structure reference that has never
been checked against an independent code, an unresolved symmetry failure, and a
classical engine held to a weaker standard of evidence than the quantum one.

The committed scope is three objectives over approximately twelve to sixteen
weeks, each with a measurable acceptance criterion defined in advance, and each
closing a gap identified by measurement rather than assumed. Four further
objectives are identified as future work and are not committed. Three of the
five architectural components named in the project's long-term design contain no
code, and are presented throughout as intent rather than achievement.

The intended contribution is a validated foundation, a reproducible
methodology, and a set of honestly reported findings — including the negative
and self-correcting ones — on which a later and more ambitious comparison could
legitimately be built.

---

## 20. References

**Verification note.** The bibliographic details below were compiled for this
proposal and should be confirmed against the publisher record before
submission. DOIs are deliberately omitted rather than reproduced from memory,
because an incorrect DOI is worse than an absent one. Reference [17] is
software; reference [1] is the dataset source. No reference below is cited for
a claim about this project's own results — those are evidenced by the
repository.

[1] Delaney, J. S. (2004). "ESOL: Estimating aqueous solubility directly from
molecular structure." *Journal of Chemical Information and Computer Sciences*,
44(3), 1000–1005.

[2] Rogers, D., & Hahn, M. (2010). "Extended-connectivity fingerprints."
*Journal of Chemical Information and Modeling*, 50(5), 742–754.

[3] Gilmer, J., Schoenholz, S. S., Riley, P. F., Vinyals, O., & Dahl, G. E.
(2017). "Neural message passing for quantum chemistry." *Proceedings of the
34th International Conference on Machine Learning (ICML)*.

[4] Bemis, G. W., & Murcko, M. A. (1996). "The properties of known drugs. 1.
Molecular frameworks." *Journal of Medicinal Chemistry*, 39(15), 2887–2893.

[5] Wu, Z., Ramsundar, B., Feinberg, E. N., Gomes, J., Geniesse, C., Pappu,
A. S., Leswing, K., & Pande, V. (2018). "MoleculeNet: a benchmark for molecular
machine learning." *Chemical Science*, 9(2), 513–530.

[6] Jordan, P., & Wigner, E. (1928). "Über das Paulische Äquivalenzverbot."
*Zeitschrift für Physik*, 47(9–10), 631–651.

[7] Bravyi, S. B., & Kitaev, A. Yu. (2002). "Fermionic quantum computation."
*Annals of Physics*, 298(1), 210–226.

[8] Seeley, J. T., Richard, M. J., & Love, P. J. (2012). "The Bravyi-Kitaev
transformation for quantum computation of electronic structure." *The Journal
of Chemical Physics*, 137(22), 224109.

[9] Peruzzo, A., McClean, J., Shadbolt, P., Yung, M.-H., Zhou, X.-Q., Love,
P. J., Aspuru-Guzik, A., & O'Brien, J. L. (2014). "A variational eigenvalue
solver on a photonic quantum processor." *Nature Communications*, 5, 4213.

[10] Kandala, A., Mezzacapo, A., Temme, K., Takita, M., Brink, M., Chow, J. M.,
& Gambetta, J. M. (2017). "Hardware-efficient variational quantum eigensolver
for small molecules and quantum magnets." *Nature*, 549(7671), 242–246.

[11] McClean, J. R., Romero, J., Babbush, R., & Aspuru-Guzik, A. (2016). "The
theory of variational hybrid quantum-classical algorithms." *New Journal of
Physics*, 18(2), 023023.

[12] Preskill, J. (2018). "Quantum computing in the NISQ era and beyond."
*Quantum*, 2, 79.

[13] Temme, K., Bravyi, S., & Gambetta, J. M. (2017). "Error mitigation for
short-depth quantum circuits." *Physical Review Letters*, 119(18), 180509.

[14] Li, Y., & Benjamin, S. C. (2017). "Efficient variational quantum simulator
incorporating active error minimization." *Physical Review X*, 7(2), 021050.

[15] Cao, Y., Romero, J., Olson, J. P., Degroote, M., Johnson, P. D., Kieferová,
M., Kivlichan, I. D., Menke, T., Peropadre, B., Sawaya, N. P. D., Sim, S.,
Veis, L., & Aspuru-Guzik, A. (2019). "Quantum chemistry in the age of quantum
computing." *Chemical Reviews*, 119(19), 10856–10915.

[16] Bharti, K., Cervera-Lierta, A., Kyaw, T. H., Haug, T., Alperin-Lea, S.,
Anand, A., Degroote, M., Heimonen, H., Kottmann, J. S., Menke, T., Mok, W.-K.,
Sim, S., Kwek, L.-C., & Aspuru-Guzik, A. (2022). "Noisy intermediate-scale
quantum algorithms." *Reviews of Modern Physics*, 94(1), 015004.

[17] Bergholm, V., et al. (2018). "PennyLane: Automatic differentiation of
hybrid quantum-classical computations." *arXiv:1811.04968*. Software version
used: PennyLane 0.45.1.

[18] Spall, J. C. (1992). "Multivariate stochastic approximation using a
simultaneous perturbation gradient approximation." *IEEE Transactions on
Automatic Control*, 37(3), 332–341.

[19] Kingma, D. P., & Ba, J. (2015). "Adam: A method for stochastic
optimization." *International Conference on Learning Representations (ICLR)*.

[20] Landrum, G. RDKit: Open-source cheminformatics. https://www.rdkit.org

---

## 21. Appendix

### Appendix A — Experiment summary

**Classical experiments**

| ID | Title | Status |
|---|---|---|
| EXP-0001 | Dataset inspection | Completed |
| EXP-0002 | Scaffold analysis | Completed |
| EXP-0003 | Duplicate audit | Completed |
| EXP-0004 | Stereochemistry audit | Completed |
| EXP-0005 | Duplicate-label analysis | Completed |
| EXP-0006 | Dataset preparation and leakage audit | Completed |
| EXP-0007 | Scaffold-split robustness | Completed — produced the frozen split |
| EXP-0008 | Classical molecular baselines (features) | Completed |
| EXP-0009 | Classical molecular baselines (solubility) | Completed |
| EXP-0010 | Random-forest molecular baselines | Completed |
| EXP-0011 | Molecular graph batching | Completed — module only, no experiment directory |
| EXP-0012 | Split-aware molecular dataset | Completed — module only |
| EXP-0013 | DataLoader integration smoke test | Completed — module only |
| EXP-0014 | GNN training baseline | Completed — **known selection bias** |
| EXP-0015 | Grouped CV: GNN vs Ridge | Completed — **Ridge outperformed GNN** |

**Quantum experiments**

| ID | Title | Checks | Status |
|---|---|---|---|
| QEXP-0001 | H₂ electronic structure and reference energy validation | 6/6 | Completed — not independently cross-validated |
| QEXP-0002 | Fermion-to-qubit mapping and tapering invariance | passed | Completed |
| QEXP-0003 | Statevector VQE for H₂ vs the frozen reference | 5/6 | Completed — **symmetry check failed, open** |
| QEXP-0004 | Finite-shot VQE for H₂: noise vs cost | 5/6 | Completed — **same check failed, open** |
| QEXP-0005 | Noisy VQE for H₂: how hardware noise changes the cost curve | 7/7 | Completed — mechanism later corrected |
| QEXP-0006 | Shot-count dependence of the noisy-VQE ceiling | 8/8 | Completed — **corrects QEXP-0005** |
| QEXP-0007 | LiH feasibility and active-space study | — | **Planned, not started** |
| QEXP-0008 | Consolidated benchmark report | — | **Planned, not started** |

### Appendix B — Performance tables

**B.1 Classical: scaffold-grouped five-fold cross-validation (EXP-0015)**

902 training molecules, 551 scaffold groups, GroupKFold (5 outer / 3 inner),
GNN at 3 seeds with fixed 100 epochs.

| Model | MAE (mean ± sd) | RMSE (mean ± sd) | R² (mean ± sd) |
|---|---|---|---|
| Combined Ridge | 0.6403 ± 0.0278 | 0.8663 ± 0.0308 | 0.8135 ± 0.0285 |
| Molecular GNN | 0.7049 ± 0.0521 | 0.9423 ± 0.0622 | 0.7728 ± 0.0702 |
| Descriptor Ridge | 0.7939 ± 0.0431 | 1.0468 ± 0.0636 | 0.7280 ± 0.0424 |
| Mean baseline | 1.6230 ± 0.1638 | 2.0276 ± 0.1672 | −0.0043 ± 0.0042 |

Paired per-fold MAE difference (GNN − Combined Ridge): +0.1925, +0.0980,
+0.0165, −0.0432, +0.0591. Mean +0.0646; Ridge better in 4 of 5 folds.

**B.2 Classical: single-split validation (EXP-0014) — biased, shown for completeness**

| Model | Val MAE | Val RMSE | Val R² |
|---|---|---|---|
| Molecular GNN | 0.7494 | 0.9473 | 0.8884 |
| Combined Ridge | 0.7635 | 0.9534 | 0.8870 |
| Descriptor Ridge | 0.7974 | 0.9886 | 0.8785 |
| Fingerprint Ridge | 1.6435 | 2.0456 | 0.4796 |
| Mean baseline | 2.5865 | 3.1041 | −0.1983 |

The GNN row was recorded at "epoch 124 of 150", selected on the same
validation set used for scoring. **Superseded by B.1.** Non-GNN rows are
carried over from EXP-0009.

**B.3 Quantum: frozen reference energies (QEXP-0001)**

| Quantity | Value (Ha) |
|---|---|
| Hartree–Fock energy | −1.1169989969 |
| Exact ground state (dense, numpy) | −1.1373060360 |
| Exact ground state (sparse, scipy) | −1.1373060360 |
| Dense–sparse difference | 0.0 |
| Correlation energy | −0.0203070391 |
| First excitation gap | 0.6009359565 |

Sector verification: ⟨N⟩ = 2.0000, S_z = 0.0, ⟨S²⟩ = 0.0.
Conditions: STO-3G, d = 0.735 Å, 4 qubits, 15 terms, Jordan–Wigner, `dhf`.

**B.4 Quantum: noise bias (QEXP-0005)**

| Setting | Reported energy bias (Ha) | Multiples of chemical accuracy |
|---|---|---|
| Readout r = 0.01 | +2.776 × 10⁻² | 17.4× |
| Readout r = 0.05 | +1.352 × 10⁻¹ | — |
| Depolarising p₂ = 0.001 | +5.079 × 10⁻² | — |
| Depolarising p₂ = 0.005 | +2.301 × 10⁻¹ | — |
| Depolarising p₂ = 0.01 | +4.091 × 10⁻¹ | — |

All biases upward. Readout inversion residual: 8.882 × 10⁻¹⁶ Ha (exact).
Zero-noise extrapolation improvement: 131×, 9×, 3× at the three depolarising
rates.

**B.5 Quantum: experiment scale**

| Experiment | Runs | Total shots | Wall time | Checks |
|---|---|---|---|---|
| QEXP-0001 | — | — | 1.73 s | 6/6 |
| QEXP-0005 | 280 | 1.5652 × 10⁹ | 5.82 h | 7/7 |
| QEXP-0006 | 300 | 6.2049 × 10⁹ | 1.50 h | 8/8 |

**B.6 Test coverage**

| Suite | Tests | Result |
|---|---|---|
| QEXP-0001 to QEXP-0006 | 19, 23, 27, 38, 50, 46 | 203 total, all passing |
| Classical engine | 0 | no suite exists |

### Appendix C — Architecture diagram

Mermaid source: `OTODUS_QUANTARA_Architecture.mmd`. Component classification is
tabulated in Section 9. The diagram distinguishes implemented components (solid
border), partially implemented components (amber), and proposed or future
components containing no code (dashed grey), and marks the two open validation
gaps as blocking constraints.

### Appendix D — Research roadmap

Full roadmap: `OTODUS_QUANTARA_Research_Roadmap.md`. Timeline source:
`OTODUS_QUANTARA_Research_Timeline.mmd`. Summary in Section 18.

### Appendix E — Supporting documents

| Document | Contents |
|---|---|
| `OTODUS_QUANTARA_Research_Proposal.md` | This document |
| `OTODUS_QUANTARA_Research_Progress_Report.md` | Narrative record of completed research and verified findings |
| `OTODUS_QUANTARA_Research_Roadmap.md` | Phased plan with dependencies and revision conditions |
| `OTODUS_QUANTARA_Evidence_Register.md` | Audit trail: every claim mapped to its evidence file, including the correction history |
| `OTODUS_QUANTARA_Architecture.mmd` | Architecture diagram source |
| `OTODUS_QUANTARA_Research_Timeline.mmd` | Timeline diagram source |
