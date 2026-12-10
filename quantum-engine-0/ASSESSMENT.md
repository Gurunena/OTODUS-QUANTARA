# QUANTUM ENGINE-0 — Phase A Assessment

**Project:** OTODUS QUANTARA
**Phase:** A — assessment only, no implementation
**Status:** Uncommitted working document
**Machine:** Windows 11 Home Single Language 10.0.26300, 12 logical / 10 physical cores, 7.71 GB RAM
**Interpreter:** `.venv\Scripts\python.exe` — CPython 3.12.10

Everything in this document marked **verified** was executed on this machine during the assessment. Everything marked **unverified** could not be checked here and is flagged with the command needed to settle it. No files were created in `benchmarks/`, `chemistry/`, `circuits/`, `hamiltonian/` or `vqe/`; nothing was installed, edited or committed.

---

## 1. Inspection

### Repository state

- Branch: `main`, clean working tree, **4 commits ahead of `origin/main`** (unpushed: `ac16b5b`, `8b77e62`, `5eb3dce`, `f35f205`).
- Branches: only `main` and `remotes/origin/main`. **No quantum branch exists.** No tags. The one commit matching `/quant/i` is `e476818 Initial commit: OTODUS QUANTARA research project`, matching the project name, not quantum work.

### `quantum-engine-0/` tree

```
quantum-engine-0/benchmarks/
quantum-engine-0/chemistry/
quantum-engine-0/circuits/
quantum-engine-0/hamiltonian/
quantum-engine-0/vqe/
```

**0 files. Nothing tracked by git.** Since git does not track empty directories, `git ls-files quantum-engine-0` returns nothing — these five directories exist only on this machine and are absent from the repository and from any clone. The engine is a clean slate with no prior art to reconcile.

### Reusable assets

| Asset | Reusable for quantum work? |
|---|---|
| `shared/molecule_analyzer.py` | **Partially — structural layer only.** Verified return keys: `['TPSA', 'atoms', 'bonds', 'canonical_smiles', 'formula', 'logP', 'molecular_weight', 'smiles']`. Atom records carry `symbol`, `atomic_number`, `degree`, `formal_charge`, `aromatic`. It produces **no 3D coordinates**, which is precisely what a quantum-chemistry Hamiltonian needs. Useful for element symbols, formula and validation; not a geometry source. |
| RDKit 3D embedding (`AllChem.EmbedMolecule`) | **Verified working** but **not accurate enough for reference calculations.** ETKDG gave H-H = 0.6980 Å against the 0.735 Å target, LiH = 1.6669 Å, water O-H = 0.9803 Å. Fine as a starting guess for larger molecules later; reference energies must use literature or properly optimised geometries. |
| `classical-ai-engine-0/gnn/` patterns | **Reusable as methodology, not code.** The 11-gate integrity pattern in `MolecularSplitDataset`, the frozen-manifest discipline, and the EXP-0009 report/config/results layout are the right templates for QEXP folders. No code dependency. |
| `.venv` | **Reusable as-is for the recommended path** — see §2. |
| `documentation/*.md` | All four files are 0 bytes. There is no existing roadmap text to align with. |

---

## 2. Dependency report

### 2.1 Verified: what is installed

Probed by import, not by recollection:

| Package | Status |
|---|---|
| `pennylane` | **0.45.1 — installed** |
| `pennylane_lightning` | **0.45.0 — installed** |
| `pennylane.qchem` | **imports successfully** (submodule of PennyLane, not a separate distribution) |
| `qiskit` | **MISSING** (`ModuleNotFoundError`) |
| `qiskit_nature` | **MISSING** |
| `qiskit_aer` | **MISSING** |
| `pyscf` | **MISSING** |
| `openfermion` | **MISSING** |
| `openfermionpyscf` | **MISSING** |
| `h5py` | **MISSING** |
| `basis_set_exchange` | **MISSING** |

Supporting numerics present: `numpy 2.5.5`, `scipy 1.18.1`, `torch 2.15.0+cpu`, `autograd 1.8.0`, `autoray 0.8.4`, `rustworkx 0.18.1`, `networkx 3.7`, `rdkit 2026.9.2`.

Your expectation was correct: **no Qiskit and no PySCF.** Note that `pennylane-qchem` as a standalone distribution is not installed and is not needed — `qml.qchem` ships inside PennyLane itself.

PennyLane devices available (verified): `default.qubit`, `lightning.qubit`, `default.tensor`, `default.mixed`, `default.clifford`, `null.qubit`, `reference.qubit`, and others.

### 2.2 Could not verify: PyPI metadata

**This sandbox has no working route to PyPI.** `pip index versions pyscf` and `pip index versions numpy` both return `ERROR: No matching distribution found` — numpy fails identically to pyscf, which proves the failure is the index connection, not the package. DNS resolves (`pypi.org -> 151.101.64.223`) but the HTTPS index fetch does not complete. Separately, `pip download --no-deps --dry-run` is not usable: **pip 26.3 has no `--dry-run` option for `download`** (`no such option: --dry-run`); that flag exists on `pip install`.

An attempt to read PyPI metadata through the external fetch tool was cancelled.

**Consequence: I am not reporting version-compatibility claims for PySCF, Qiskit, Qiskit Nature or Qiskit Aer.** I can recall general impressions about PySCF's Windows situation and Qiskit's 3.12 support, but you asked for verified facts, and presenting recollection as verification is exactly the failure mode worth avoiding in a dependency report. These questions remain open:

- Does PySCF publish `win_amd64` wheels for cp312, or is the only Windows artifact an sdist requiring a C/Fortran toolchain?
- Which Qiskit / Qiskit Nature / Qiskit Aer versions declare `requires_python >= 3.12` **and** permit `numpy >= 2`?
- Do any of them pin `numpy`/`scipy` below what is installed (`numpy 2.5.5`, `scipy 1.18.1`)?

Settle them on a networked machine with:

```
.venv\Scripts\python.exe -m pip install --dry-run --no-deps pyscf
.venv\Scripts\python.exe -m pip install --dry-run qiskit qiskit-nature qiskit-aer
.venv\Scripts\python.exe -m pip index versions pyscf
```

`pip install --dry-run` resolves and reports without installing, and with the full dependency set it will name any conflict against the current `numpy`/`scipy`/`torch` explicitly. Until that runs, treat §2.3's non-PennyLane options as costed-but-unconfirmed.

### 2.3 The finding that settles the question

**The PennyLane-only path needs no new dependencies at all, and it already works.** Verified end to end on this machine, in this venv, with zero installs:

| Check | Result |
|---|---|
| H2 Hamiltonian, STO-3G, 0.735 Å, `method="dhf"` | Built in 0.17 s, **4 qubits**, 15 Pauli terms |
| Exact diagonalisation of that Hamiltonian | **E₀ = -1.1373060360 Ha** |
| Hartree-Fock from the same pipeline | **E_HF = -1.1169989969 Ha** |
| Correlation energy | **-0.0203070391 Ha** |
| Jordan-Wigner / parity / Bravyi-Kitaev | All three available; **all give E₀ = -1.1373060360 Ha** |
| Z2 symmetry tapering | **reduces 4 qubits → 1 qubit**, 3 terms, E₀ = -1.1373060360 Ha |
| UCCSD-style VQE, `lightning.qubit` | 40 steps in **0.08 s**, converged to **-1.1373060360 Ha** |
| Same VQE, `default.qubit` | 40 steps in 0.81 s, same energy |
| LiH full, STO-3G | **12 qubits**, 631 terms, 9.48 s build |
| LiH active space (2 e⁻, 3 orbitals) | **6 qubits**, 62 terms, 3.95 s build |

The -1.1373060360 Ha result matches the literature H2/STO-3G FCI value of ≈ -1.137 Ha. `method="dhf"` is PennyLane's own differentiable Hartree-Fock solver and needs no external backend; `method="pyscf"` and `method="openfermion"` both raise `ImportError` as expected.

One correction to the brief: **tapering yields 1 qubit for H2, not 2.** PennyLane finds 3 symmetry generators and the tapered Hamiltonian has a single wire, verified to reproduce the full energy exactly. The "2 qubits" figure corresponds to a different (parity + 2-qubit-reduction) convention. Either is defensible; the plan below treats the tapered qubit count as something to *measure*, not assert.

### 2.4 Options compared

| Option | Cost | Verdict |
|---|---|---|
| **(a) Separate `quantum-engine-0/.venv-quantum`** | New venv + full PySCF/Qiskit install; needs network, disk, and possibly a build toolchain. Isolates any numpy pin conflict from the working ESOL venv — a real benefit, since `torch 2.15.0` and the GNN work must not break. | **Defer.** This is the right shape *if* PySCF or Qiskit becomes necessary. It is unnecessary for H2 and LiH. |
| **(b) WSL2** | Linux wheels for PySCF are reliably available, so the dependency problem largely disappears. But WSL2 runs a second kernel with its own memory allocation on a machine that already has **0.61 GB free of 7.71 GB**. | **Reject for now.** The memory budget cannot absorb a second OS. Reconsider only if PySCF becomes mandatory *and* RAM pressure is resolved. |
| **(c) Google Colab** | Free, PySCF installs in one line, 12+ GB RAM, no local footprint. Costs reproducibility: ephemeral environment, no version pinning by default, results outside the repo. | **Keep as a fallback** for one specific purpose: generating an independent PySCF/FCI cross-check of the H2 and LiH reference energies, exported as a CSV into the repo. Not the primary environment. |
| **(d) PennyLane-only, existing venv** | **Zero installs. Zero conflict risk. Verified working**, including HF, FCI-by-exact-diagonalisation, three mappings, tapering, and a converging VQE. Limitation: no independent PySCF/FCI implementation, so the reference value is self-consistent rather than cross-validated. `qml.qchem` with `method="pyscf"`/`"openfermion"` is unavailable, confirmed by `ImportError`. | **Recommended.** |

### 2.5 Memory risk at 8 GB

The headline risk is not qubit count — it is **current memory pressure**. At probe time: **total 7.71 GB, available 0.61 GB, 92.1 % used.** The quantum workload itself is small; the machine is not.

Verified statevector and dense-matrix scaling (complex128):

| Qubits | Dim | Statevector | Dense matrix | Feasible here? |
|---:|---:|---:|---:|---|
| 4 (H2) | 16 | 0.000 MB | 0.000 GB | Trivially |
| 6 (LiH active) | 64 | 0.000 MB | 0.000 GB | Trivially |
| 10 | 1,024 | 0.016 MB | 0.016 GB | Yes |
| 12 (LiH full) | 4,096 | 0.062 MB | **0.250 GB** | Statevector yes; dense diagonalisation tight at 0.61 GB free |
| 14 (BeH2) | 16,384 | 0.250 MB | **4.000 GB** | **Dense diagonalisation infeasible** |
| 16 | 65,536 | 1.000 MB | **64.000 GB** | No |

The asymmetry is the key planning fact: **statevectors stay trivial to 16 qubits, but the dense matrices used for exact-diagonalisation ground truth explode.** Exact diagonalisation is therefore viable as a check up to ~12 qubits and must switch to sparse (`scipy.sparse.linalg.eigsh` on a sparse Hamiltonian) beyond that. BeH2 at 14 qubits has no dense ground-truth option on this machine.

---

## 3. H2 methodology

### 3.1 System definition

| Parameter | Value |
|---|---|
| Geometry | H at (0, 0, 0), H at (0, 0, 0.735) Å, along z |
| Basis | STO-3G |
| Charge | 0 |
| Multiplicity | 1 (singlet) |
| Spatial orbitals | 2 (one 1s per H) |
| Spin-orbitals | 4 |
| Qubits (JW, untapered) | **4 — verified** |
| Electrons | 2 |

**Unit trap, quantified.** PennyLane's `molecular_hamiltonian` takes coordinates in **Bohr**. Passing 0.735 as if it were Bohr gives **E₀ = -0.89062904 Ha** instead of **-1.13730604 Ha** — an error of 0.247 Ha, about **154× chemical accuracy**, with no warning raised. Every geometry must pass through an explicit Å→Bohr conversion (×1.8897261254578281) and QEXP-0001 must assert on it. This single silent failure mode would invalidate every downstream result.

### 3.2 Reference calculations

**Hartree-Fock.** Single-determinant mean field; the orbital-optimised best single configuration. Purpose: establishes the zero of correlation energy and provides the VQE reference state. Limitation: by construction it misses all electron correlation, so it is a floor to beat, never a target. Verified here: **-1.1169989969 Ha**.

**FCI / exact diagonalisation.** In a minimal basis with 2 electrons in 4 spin-orbitals, the full CI space is small enough that *exact diagonalisation of the qubit Hamiltonian is FCI* — they are the same number, not two approximations. Purpose: the ground truth every VQE result is judged against. Limitation: it is exact only *within STO-3G*; the basis-set error against experiment is large and must never be described as agreement with reality. Verified: **-1.1373060360 Ha**, correlation energy **-0.0203070391 Ha**.

Both numbers above come from PennyLane's own `dhf` pipeline, so they are internally consistent but not independently cross-validated. An external PySCF check is a genuine gap — see QEXP-0001's optional cross-check.

### 3.3 Fermion-to-qubit mappings

**Jordan-Wigner.** Maps spin-orbital occupation directly to qubit state; one qubit per spin-orbital. Purpose: the simplest and most interpretable mapping — the HF state is literally the bit string `[1 1 0 0]` (verified). Limitation: Pauli strings grow linearly in length with orbital index, so operator weight scales poorly for large systems. Irrelevant at 4 qubits.

**Bravyi-Kitaev (optional).** Stores occupation and parity information in a tree structure, giving O(log n) Pauli weight instead of O(n). Purpose: demonstrates mapping-independence of the physics and matters for larger systems. Limitation: far less interpretable; the HF state is no longer an obvious bit string.

**Parity.** Also available, and the natural route to qubit reduction.

**Verified: all three produce E₀ = -1.1373060360 Ha at 4 qubits with 15 terms.** That invariance is a strong correctness check and becomes QEXP-0002's pass criterion. **Z2 tapering** further reduces to **1 qubit / 3 terms** with the energy preserved exactly.

### 3.4 Ansätze

**HF reference state.** `qml.qchem.hf_state(2, 4)` → `[1 1 0 0]` (verified), prepared with `BasisState`. Purpose: a physically sensible, correlation-free starting point from which excitations build correlation. Limitation: with all parameters at zero the circuit returns exactly E_HF, so the optimiser must do all the work; it also biases the search toward the HF basin, which is desirable near equilibrium and a liability at dissociation.

**UCCSD-inspired.** For H2: singles `[[0,2],[1,3]]` and one double `[[0,1,2,3]]` (verified) — **3 parameters**. Implemented with `SingleExcitation`/`DoubleExcitation` gates. Purpose: physically motivated, particle-number and spin conserving, and for H2 the double excitation alone spans the exact ground state, so convergence to FCI is expected rather than hoped for. Limitation: parameter count scales as O(N⁴) in orbitals; it is a chemistry-inspired approximation to true UCCSD, not a Trotterised implementation of it.

**Hardware-efficient.** Layers of parameterised rotations plus a fixed entangler, chosen for shallow depth. Purpose: a control against which to measure what chemical structure actually buys. Limitation: does not conserve particle number or spin, so it can converge to an unphysical state *below* the correct energy in the wrong sector — an error that looks like success. It is also the ansatz class where barren plateaus bite. Any hardware-efficient result must be checked for electron number before its energy is believed.

**VQE.** Variational minimisation of ⟨ψ(θ)|H|ψ(θ)⟩, giving a rigorous upper bound on E₀ by the variational principle. Purpose: the actual algorithm under study. Limitation: gradient-based optimisation can stall in local minima; with finite shots the objective is stochastic; and on a 4-qubit simulator it demonstrates *correctness*, never *quantum advantage*. Verified: converges to **-1.1373060360 Ha**, matching exact diagonalisation to 10 decimal places, in **0.08 s / 40 steps** on `lightning.qubit` (10× faster than `default.qubit`).

### 3.5 Shot noise, measured

Verified at the HF reference state (where the exact expectation is E_HF = -1.1170 Ha):

| Shots | Mean over 5 evaluations | Std dev |
|---:|---:|---:|
| 1,000 | -1.117089 Ha | **0.004549 Ha** |
| 10,000 | -1.117895 Ha | **0.000757 Ha** |

Chemical accuracy is 1.6 mHa. So **1,000 shots per expectation value is ~3× too noisy**, while 10,000 shots sits comfortably inside it. By 1/√N scaling, ≈8,000 shots is the break-even point for a single evaluation — before accounting for the fact that an optimiser needs hundreds of evaluations and that each gradient component costs more. This is the number that makes QEXP-0004 a real experiment rather than a formality.

---

## 4. Proposed experiment sequence

Each QEXP follows the existing EXP-00NN convention: `scripts/`, `results/`, and a report quoting numbers from its own artifacts. Reference energies below are what this assessment already measured; the experiments must reproduce them from committed code, not inherit them from this document.

### QEXP-0001 — H2 HF/FCI reference validation
**Objective.** Establish and freeze the reference energies for H2/STO-3G at 0.735 Å: HF, exact-diagonalisation ground state, correlation energy, qubit count and term count. Assert the Å→Bohr conversion explicitly.
**Hypothesis.** HF ≈ -1.1170 Ha, E₀ ≈ -1.1373 Ha, correlation ≈ -0.0203 Ha, 4 qubits, 15 terms.
**Pass criteria.** E₀ within 1e-6 Ha of -1.1373060360; HF within 1e-6 Ha of -1.1169989969; `qubits == 4`; a deliberate wrong-unit run reproduces ≈ -0.8906 Ha and is caught by an assertion; all values written to `results/reference_energies.json`.
**Optional cross-check.** An independent PySCF HF+FCI run (Colab, per §2.4c) agreeing to < 1e-5 Ha, exported as CSV. If PySCF is unavailable, the report must state that the reference is single-implementation.

### QEXP-0002 — Hamiltonian and mapping validation
**Objective.** Verify that the qubit Hamiltonian is physically correct and mapping-independent; quantify tapering.
**Hypothesis.** Jordan-Wigner, parity and Bravyi-Kitaev give identical spectra; Z2 tapering preserves the ground-state energy while reducing qubit count.
**Pass criteria.** All three mappings agree on E₀ to < 1e-10 Ha; the **full low-lying spectrum** (not just E₀) agrees to < 1e-10; the Hamiltonian is Hermitian to < 1e-12; tapered E₀ matches untapered to < 1e-10 with the achieved qubit count recorded as measured (expected 1, not assumed 2); HF bit string recorded as `[1 1 0 0]`.

### QEXP-0003 — Statevector VQE
**Objective.** Converge VQE to the QEXP-0001 reference with no sampling noise, comparing UCCSD-inspired against hardware-efficient.
**Hypothesis.** The UCCSD-inspired ansatz reaches FCI to within chemical accuracy; the hardware-efficient ansatz needs more parameters and may land in the wrong particle-number sector.
**Pass criteria.** UCCSD-inspired final energy within **1.6 mHa** of the QEXP-0001 reference and **never below it** by more than numerical tolerance (variational-principle check); convergence curve saved; **electron-number expectation verified ≈ 2.0** for every ansatz — any result violating this is reported as a failure regardless of its energy; both devices (`default.qubit`, `lightning.qubit`) agree to < 1e-8 Ha.

### QEXP-0004 — Shot-noise VQE
**Objective.** Quantify the shot budget needed for chemical accuracy and characterise optimiser behaviour under stochastic objectives.
**Hypothesis.** Energy error scales as ~1/√N_shots; ≈10⁴ shots per evaluation reaches chemical accuracy; converged energy is biased slightly high with variance exceeding the ansatz comparison in QEXP-0003.
**Pass criteria.** Shot sweep over {10², 10³, 10⁴, 10⁵} with ≥5 seeds each; mean and standard deviation reported per setting; measured 1/√N scaling confirmed by fit; the shot count at which the standard deviation first drops below 1.6 mHa reported explicitly; total circuit evaluations logged as the cost metric.

### QEXP-0005 — H2 dissociation curve
**Objective.** Compute E(R) for R ∈ [0.3, 3.0] Å and compare VQE against exact diagonalisation across the curve.
**Hypothesis.** VQE tracks FCI within chemical accuracy near equilibrium but degrades at stretched geometries, where the HF reference is a poor starting point and static correlation grows.
**Pass criteria.** ≥20 geometries; max |E_VQE − E_exact| reported, with equilibrium and dissociation regions reported **separately**; equilibrium bond length recovered by minimisation of the computed curve and compared to 0.735 Å; the dissociation-region error must be reported as a limitation, not smoothed over; curve saved as CSV.

### QEXP-0006 — LiH feasibility and active-space study
**Objective.** Establish whether LiH is tractable here, and quantify what active-space truncation costs.
**Hypothesis.** Full LiH is 12 qubits / 631 terms (measured in this assessment); a (2 e⁻, 3 orbital) active space is 6 qubits / 62 terms; the truncation introduces an error of chemically meaningful size that must be measured rather than assumed negligible.
**Pass criteria.** Qubit and term counts reproduced from committed code; **peak RSS recorded for every run**; exact diagonalisation at 12 qubits either completed via sparse eigensolver or formally declared infeasible with the measured memory figure; active-space vs full-space energy difference reported in Ha and in multiples of chemical accuracy. **Gate: this experiment does not start until QEXP-0001 through QEXP-0005 have all passed.**

### QEXP-0007 — Consolidated benchmark report
**Objective.** Collect every verified number into one comparison with explicit scope limits.
**Pass criteria.** Every quoted figure traces to a QEXP artifact path; a limitations section states plainly that these are noiseless or sampled *simulations* of 1-12 qubit systems in a minimal basis, demonstrating implementation correctness and nothing about quantum advantage or hardware performance.

**BeH2 is deliberately absent.** At 14 qubits its dense ground-truth matrix is 4.00 GB against 7.71 GB total and 0.61 GB currently free. It should not be scheduled until the memory situation changes and a sparse-only protocol is validated at 12 qubits.

---

## 5. Risks

### Dependency conflicts
The recommended path installs nothing, so this risk is **near zero while it holds**. It returns the moment PySCF or Qiskit is wanted: both pull numpy/scipy constraints into a venv that also carries `torch 2.15.0+cpu` and the working ESOL pipeline. A broken `numpy` here would break EXP-0008 through EXP-0014, not just the quantum work. **Mitigation: never install quantum chemistry packages into `.venv`.** If they become necessary, use a separate `.venv-quantum` and keep the ESOL environment untouched. Unverified at present (§2.2) — resolve with `pip install --dry-run` before committing to any install.

### Windows build issues
Unverified from this machine. The specific hazard is a package whose only Windows artifact is an sdist, which would require a C/Fortran toolchain that is not known to be present. **Mitigation: check `pip install --dry-run` output for `.tar.gz` versus `win_amd64` wheels before attempting anything**, and treat Colab (§2.4c) as the escape hatch rather than fighting a local build. The recommended path avoids this entirely.

### 8 GB RAM
**The most immediate practical risk, and worse than the qubit arithmetic suggests.** Measured: 7.71 GB total, **0.61 GB available, 92.1 % used**. The quantum workload is tiny (H2 Hamiltonian peaked at 0.4 MB of Python allocation; LiH full at 5.0 MB), but dense exact-diagonalisation matrices are not: 0.25 GB at 12 qubits, **4.00 GB at 14**, 64 GB at 16. **Mitigations:** close other applications before runs and record available memory in each experiment's config; use `lightning.qubit` (verified 10× faster than `default.qubit`); prefer sparse eigensolvers over `qml.matrix` beyond 10 qubits; log peak RSS per experiment; reject WSL2, which would add a second kernel's footprint to an already-saturated machine.

### Barren plateaus
Real but **not yet reachable at this scale** — with 3 parameters on 4 qubits, gradients are well-conditioned and VQE converged in 40 steps. The risk is one of **false generalisation**: concluding from H2 that VQE optimises easily, then meeting vanishing gradients at LiH with a deep hardware-efficient ansatz. **Mitigation:** record gradient-norm statistics from QEXP-0003 onward so the trend is visible before it becomes a wall; prefer structured (UCCSD-inspired) ansätze, whose physically motivated initialisation near HF partly avoids the problem; treat any hardware-efficient scaling claim as unsupported without gradient-variance data.

### Shot-noise cost
Quantified in §3.5: 1,000 shots gives 4.5 mHa standard deviation, ~3× outside chemical accuracy; 10,000 gives 0.76 mHa. Since 1/√N buys precision slowly, and an optimiser needs hundreds of evaluations per run with multiple seeds for a credible mean, the honest cost metric is **total circuit evaluations**, not wall-clock. **Mitigation:** fix shot budgets up front, report them, and never compare a noiseless result with a sampled one as if they were the same experiment.

### Scientific overclaiming
**The largest risk to the project's credibility, and the one with no technical mitigation.** The specific traps:

1. **"Agrees with experiment."** -1.1373 Ha is exact *within STO-3G*. The basis-set error against reality is large. Say "matches the STO-3G FCI value", never "matches experiment".
2. **"Quantum advantage."** Everything here is a classical simulation of ≤12 qubits, exactly solvable by classical means in milliseconds. These experiments demonstrate *implementation correctness*. They say nothing about advantage, and the 1-qubit tapered H2 result makes the point vividly.
3. **Self-consistency mistaken for validation.** HF and FCI both come from PennyLane's `dhf` pipeline. They agree with each other because they share an implementation. Until an independent PySCF cross-check exists, the report must say so.
4. **Best-of-N selection.** The same bias that made EXP-0014's best epoch look better than it was applies to VQE restarts. Report the distribution over seeds, not the best run.
5. **Variational-principle violations passing as wins.** A hardware-efficient ansatz can return an energy below E₀ by drifting out of the correct particle-number sector. This looks like a triumph and is a bug. Electron-number verification is a pass criterion in QEXP-0003 for exactly this reason.
6. **Hardware claims.** Nothing here involves a quantum device. No statement about real hardware is supportable from simulator results.

---

## 6. Recommended environment decision

**Option (d): PennyLane-only, in the existing `.venv`, with no new installations.**

The reasoning is empirical, not preferential. The entire Phase A technical question — can this machine build, map, reduce and variationally solve a molecular Hamiltonian — was **answered affirmatively during this assessment, with zero installs**: 4-qubit H2 Hamiltonian in 0.17 s, E₀ = -1.1373060360 Ha matching the literature FCI value, three fermion-to-qubit mappings agreeing exactly, Z2 tapering to 1 qubit preserving the energy, and a UCCSD-style VQE converging to the exact answer in 0.08 s. LiH is already reachable at 12 qubits / 631 terms. Installing PySCF or Qiskit would add dependency risk, an unverified Windows build question, and memory pressure to buy capability that QEXP-0001 through QEXP-0006 do not need.

Three conditions on that recommendation:

1. **Do not install anything into `.venv`.** It carries the working ESOL pipeline. If PySCF or Qiskit becomes necessary, create `quantum-engine-0/.venv-quantum` (option a) and resolve §2.2 with `pip install --dry-run` first.
2. **Treat the missing independent cross-check as a known gap**, recorded in QEXP-0001's report. A one-off Colab PySCF run (option c) exporting HF and FCI energies as CSV would close it cheaply without touching the local environment.
3. **Address memory before LiH.** 0.61 GB free of 7.71 GB is the binding constraint on this engine, not qubit count.

WSL2 (option b) is rejected on memory grounds. Colab (option c) is retained as a narrow cross-validation tool, not an environment.

**Phase B, if approved, should begin with QEXP-0001 only** — reference validation with the unit assertion — since every later experiment depends on those frozen numbers being correct and independently reproducible from committed code.
