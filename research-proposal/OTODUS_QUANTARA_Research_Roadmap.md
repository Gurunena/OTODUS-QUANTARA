# OTODUS QUANTARA — Research Roadmap

**Researcher:** Kaveesa Gayashan Dayananda
**Programme:** BSc (Honours) Computer Science, SLIIT City Uni (SCU)
**Date:** 2026-12-20
**Status:** Proposed. Nothing in this document is scheduled or approved.

This roadmap is a **proposal for discussion with the supervisor**, not a
commitment. Durations are estimates for a part-time undergraduate research
effort on a single laptop (7.71 GB RAM, no GPU, no quantum hardware access).
Phases 4 onward are contingent on earlier phases succeeding and on the
supervisor agreeing that they are worth attempting.

**Committed initial scope:** Phase 1, Phase 2 and Phase 5a only
(Objectives O1, O2, O5). Everything from Phase 3 onward is presented as
proposed future work.

---

## Dependency logic

Four dependencies govern the ordering, and each exists for a reason found in
the current repository rather than imposed for neatness.

1. **Independent reference validation must precede any stronger VQE claim.**
   Every quantum experiment from QEXP-0002 onward loads a single frozen
   reference produced by one code path (PennyLane `dhf`). If that number is
   wrong, every downstream error figure is wrong by the same amount, and no
   amount of additional VQE work would reveal it.
2. **Reliable symmetry-preserving VQE must precede expanded noise study.**
   A symmetry check has failed in QEXP-0003 and QEXP-0004. Running larger noise
   sweeps on a circuit that can leave the physical sector would characterise
   the noise response of states that are not valid solutions.
3. **Classical baselines must precede any claim about quantum benefit.**
   The honest baseline is already in hand (EXP-0015), and it is the Ridge
   model, not the GNN. Any future comparison must beat that, not the weaker
   figure.
4. **Components must be validated before integration.** MolLM-0 is currently an
   empty directory; specifying its interface is reasonable, building it on top
   of an unvalidated reference is not.

---

## Phase 1 — Independent reference validation (O1)

**Objective.** Remove the single-code-path dependency beneath the quantum
programme.

**Rationale.** `quantum-engine-0/README.md` records this as a known gap:
Hartree–Fock and exact-diagonalisation energies are "self-consistent but not
verified against a second electronic-structure code."

**Work.**
- Create a separate environment (`.venv-quantum`) and install PySCF there. The
  working `.venv` must be left untouched, because it carries the ESOL/GNN
  pipeline and PySCF imposes numpy/scipy constraints that could break it.
- Compute H₂/STO-3G at d = 0.735 Å independently: Hartree–Fock and FCI.
- Compare against the frozen reference E_HF = −1.1169989969 Ha and
  E₀ = −1.1373060360 Ha.
- Extend the comparison across the existing bond-length scan (0.500, 0.735,
  1.000 Å) so agreement is tested at more than one geometry.
- Record the comparison as a new experiment (QEXP-0009 or similar) with its own
  pre-registration, checks and generated report, following the existing
  pattern.

**Acceptance criterion.** Agreement with the frozen reference within a
pre-registered tolerance, stated before the comparison is run. A disagreement
larger than chemical accuracy is a significant negative result and must be
reported as such, not reconciled after the fact.

**Estimated duration.** 2–3 weeks, dominated by environment setup rather than
computation. The calculation itself takes seconds.

**Risk.** PySCF may not install cleanly on this platform. Mitigation: a second
independent route via a different package, or a published-literature
comparison with the limitation explicitly stated.

---

## Phase 2 — Reliable symmetry-preserving VQE (O2)

**Objective.** Close the symmetry-sector failure that is currently open in two
experiments.

**Rationale.** QEXP-0003 check 1 and QEXP-0004 check 4 both fail: 80 runs end
outside the two-electron singlet sector, almost all hardware-efficient. A
circuit can report a plausible energy while describing an unphysical state.

**Work.**
- Characterise the failure precisely: which ansatz, depth, optimiser and
  initialisation produce out-of-sector results, and with what ⟨N⟩ and ⟨S²⟩
  residuals.
- Evaluate symmetry-preserving ansätze (particle-conserving excitation-based
  circuits) against the hardware-efficient baseline on identical budgets.
- Study initialisation and optimiser configuration, including multiple restarts
  and convergence analysis, reusing the existing determinism and
  negative-control machinery.
- Make sector membership a **hard acceptance criterion** alongside energy.

**Acceptance criterion.** ⟨N⟩ = 2 and ⟨S²⟩ = 0 in 100% of runs for the proposed
ansatz, with the previously failing check turned green and the
hardware-efficient comparison retained so the contrast stays visible.

**Estimated duration.** 6–8 weeks.

**Risk.** A symmetry-preserving ansatz may converge more slowly or stall. That
would itself be a reportable finding, not a failure of the phase.

---

## Phase 3 — Noise-aware VQE (O3) — substantially complete

**Status: largely done.** QEXP-0004, QEXP-0005 and QEXP-0006 already cover
shot-budget dependence, the optimisation ceiling, gate-noise versus
readout-noise comparison, mitigation by readout inversion and zero-noise
extrapolation, and exact-oracle versus noisy reported energy.

**Remaining work, if the supervisor considers it worthwhile.**
- Repeat the key noise findings on the symmetry-preserving ansatz from Phase 2,
  to test whether they are properties of the circuit or of the noise.
- Resolve the unexplained 1.11–1.16× prefactor in the post-hoc shortfall model,
  or state it as a standing limitation.
- Extend the shot ladder beyond three points if a scaling exponent is ever to be
  fitted; the present work explicitly declines to fit one.

**Estimated duration.** 3–4 weeks, and only after Phase 2.

---

## Phase 4 — Classical and quantum benchmarking (O4) — proposed future work

**Objective.** Establish a protocol under which a comparison between classical
and quantum methods would be meaningful.

**Honest framing.** On H₂ in a minimal basis, the classical method wins by
construction: the problem is a 16 × 16 matrix diagonalised exactly in
milliseconds. The research question is therefore **not** "which is faster" but
"under what conditions could a fair comparison even be made, and what would
have to be true for a quantum method to be competitive."

**Work.** Define comparison conditions explicitly (accuracy target, runtime,
memory, number of circuit executions, reliability under repetition). Report
resource consumption honestly on both sides. Pre-register predictions.
State clearly that simulated quantum execution is not quantum execution.

**Estimated duration.** 4–6 weeks. **Dependency:** Phases 1 and 2 complete.

---

## Phase 5 — Molecular AI consolidation and integration interface (O5, O6)

### Phase 5a — Classical engine evidence standard (O5) — *in committed scope*

**Objective.** Bring the classical engine to the standard of evidence the
quantum engine already meets.

**Rationale.** The quantum engine has 203 passing tests; the classical engine
has none. It also has no README, and the project-level documentation files are
empty.

**Work.**
- Build a test suite for molecular graph construction, featurisation, dataset
  and split handling, and the GNN forward/backward pass, including a leakage
  test that fails if a scaffold group ever spans a split boundary.
- Populate the empty documentation files and write a classical-engine README.
- **One pre-registered held-out test evaluation** of the single best-justified
  model — on current evidence the combined Ridge baseline. The test split must
  be opened exactly once, with the model, metrics and acceptance criteria fixed
  in advance.

**Acceptance criterion.** A passing test suite, and a test-set evaluation whose
protocol was registered before the split was opened.

**Estimated duration.** 4–5 weeks.

### Phase 5b — Integration interface specification (O6) — proposed future work

Specify, in writing and without building it, the interface by which validated
classical molecular models and quantum chemistry components would exchange
information: what a molecular representation would have to contain, what a
quantum calculation would consume and return, and how results would be
evaluated reproducibly. **Specification only.** MolLM-0 is presently an empty
directory and should not be built until the components beneath it are validated.

**Estimated duration.** 2–3 weeks.

---

## Phase 6 — Biological integration — future research

Protein and biological target analysis, molecular and biological data
integration, and protein–ligand interaction research. **No work has begun;
`protein-analysis/` contains no files.** This phase should not be scheduled
within the current research period and is listed to show the intended long-term
direction.

---

## Phase 7 — Integrated platform — long-term direction

MolLM-0 as a working molecular intelligence layer, and computational
drug-discovery workflows. Appropriate only once the underlying components carry
independent validation. **Explicitly out of scope** for the current research
period, and no claim is made that it will be reached.

---

## Proposed sequencing

| Phase | Objective | Scope | Estimated duration | Depends on |
|---|---|---|---|---|
| 1 | O1 — Independent reference validation | **Committed** | 2–3 weeks | — |
| 2 | O2 — Symmetry-preserving VQE | **Committed** | 6–8 weeks | Phase 1 |
| 5a | O5 — Classical evidence standard | **Committed** | 4–5 weeks | — (can run in parallel) |
| 3 | O3 — Noise-aware VQE extension | Proposed | 3–4 weeks | Phase 2 |
| 4 | O4 — Benchmarking protocol | Proposed | 4–6 weeks | Phases 1, 2 |
| 5b | O6 — Integration interface spec | Proposed | 2–3 weeks | Phases 2, 5a |
| 6 | Biological integration | Future | not scheduled | all above |
| 7 | Integrated platform | Future | not scheduled | all above |

Committed scope totals roughly **12–16 weeks** of part-time effort, with
Phase 5a able to proceed alongside Phases 1 and 2 because it touches a
different engine. Time for supervisor feedback and scope revision should be
added on top; the estimates above cover the work itself only.

---

## What would make this roadmap wrong

Stated in advance, so that revision is a normal outcome rather than an excuse.

- If Phase 1 reveals a genuine disagreement with an independent code, the
  priority shifts entirely to diagnosing the reference, and Phases 2 onward are
  deferred.
- If the symmetry-preserving ansatz in Phase 2 proves unable to reach chemical
  accuracy on this hardware, Phase 3's extension becomes uninformative and
  should be dropped rather than run.
- If the held-out test evaluation in Phase 5a shows the classical models
  generalise substantially worse than cross-validation suggested, the classical
  baseline for any future comparison must be re-established before Phase 4 can
  mean anything.
