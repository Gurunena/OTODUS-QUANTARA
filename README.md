# OTODUS QUANTARA
### Exploring Quantum-Hybrid Small Language Models for Molecular Intelligence

**Research Initiative | Classical Artificial Intelligence | Quantum Computing | Molecular Intelligence | Drug Discovery**

---

## 1. Overview

**OTODUS QUANTARA** is an independent research initiative exploring the development of a modular molecular intelligence framework that integrates classical artificial intelligence, quantum computing and biological intelligence.

The long-term research ambition is to investigate a **Quantum-Hybrid Small Language Model (SLM) for Molecular Intelligence**, exploring how classical molecular learning and quantum-computing techniques could contribute to molecular representation, understanding and prediction.

The proposed framework consists of four interconnected research engines:

1. Classical AI Engine
2. Quantum Engine
3. Biological Engine
4. Drug Discovery Engine

The project is currently in its foundational experimental stage, focusing primarily on developing and evaluating the Classical AI and Quantum Engines.

> **Research status:** The four-engine architecture represents the long-term research vision. The Classical AI and Quantum Engines have undergone initial experiments. The Biological and Drug Discovery Engines remain planned research components. The integrated Quantum-Hybrid SLM has not yet been implemented or validated.

---

## 2. Main Research Vision

The central research question behind OTODUS QUANTARA is:

**How can classical artificial intelligence and quantum-computing techniques be integrated into a scientifically validated molecular intelligence framework to improve molecular representation, modelling and prediction?**

The research aims to investigate the potential of quantum-hybrid learning architectures, particularly Small Language Models, for molecular intelligence.

The long-term vision is to develop a framework capable of connecting molecular information, quantum computational representations and biological context.

The research will progress through controlled experimentation, independent validation, benchmarking and comparison with classical alternatives.

---

## 3. Four-Engine Architecture

OTODUS QUANTARA is designed around four major research engines.

### Engine 1 — Classical AI Engine

<text-placeholder></text-placeholder>

The Classical AI Engine focuses on classical machine learning and deep learning approaches for molecular intelligence.

**Research areas:**
- Molecular representation learning.
- Molecular descriptors and fingerprints.
- Molecular graph neural networks.
- Molecular language models and SLMs.
- Molecular property prediction.
- Molecular embedding and representation.
- Classical model benchmarking and evaluation.

**Current progress:**
- Molecular dataset auditing and preprocessing.
- Duplicate and stereochemistry analysis.
- Scaffold-based dataset splitting.
- Molecular graph construction.
- GNN architecture development.
- Classical machine-learning baselines.
- Grouped cross-validation.
- Molecular property prediction experiments using ESOL.

**Status:** Active foundational research.

### Engine 2 — Quantum Engine

The Quantum Engine investigates quantum-computing approaches for molecular modelling and quantum chemistry.

**Research areas:**
- Molecular Hamiltonian construction.
- Fermionic representations.
- Fermion-to-qubit mappings.
- Jordan–Wigner transformation.
- Parity mapping.
- Bravyi–Kitaev transformation.
- Symmetry reduction and tapering.
- Variational Quantum Eigensolver (VQE).
- Quantum circuit optimisation.
- Finite-shot measurements.
- Quantum noise and mitigation.

**Current progress:**
- H₂ molecular reference energy calculations.
- Mapping equivalence and spectrum validation.
- Symmetry tapering experiments.
- Statevector VQE experiments.
- Finite-shot VQE analysis.
- Depolarising and readout noise experiments.
- Readout inversion and zero-noise extrapolation evaluation.

**Status:** Active foundational research.

### Engine 3 — Biological Engine

The Biological Engine is intended to investigate the biological context of molecular systems and their interactions with biological targets.

**Planned research areas:**
- Protein structure analysis.
- Protein sequence and representation learning.
- Biological target identification.
- Molecular interaction analysis.
- Protein–ligand interaction modelling.
- Biological pathways and networks.
- Genomic and biological information integration.
- Molecular and biological relationship modelling.

**Status:** Planned future research.

### Engine 4 — Drug Discovery Engine

The Drug Discovery Engine is intended to integrate validated capabilities from the other engines into a broader computational drug-discovery research workflow.

**Planned research areas:**
- Molecular candidate generation.
- Molecular property evaluation.
- Candidate prioritisation.
- Molecular optimisation.
- Protein–ligand interaction evaluation.
- Biological target integration.
- Computational candidate screening.
- Integrated molecular intelligence workflows.

**Status:** Planned future research.

---

## 4. Proposed Quantum-Hybrid SLM

A central research ambition of OTODUS QUANTARA is to investigate a **Quantum-Hybrid Small Language Model (SLM) for Molecular Intelligence**.

The research will explore how classical molecular language modelling and quantum-computing components could be integrated into a hybrid architecture.

Potential research directions include:

- Molecular tokenisation and representation.
- Molecular language-model architectures.
- Quantum-enhanced molecular representations.
- Hybrid classical–quantum learning mechanisms.
- Quantum circuit integration with classical model components.
- Molecular property and representation evaluation.
- Comparison against classical-only SLM baselines.

The exact integration strategy, model architecture and potential benefits remain research questions.

**Important:** The Quantum-Hybrid SLM is a proposed research direction, not an already completed or experimentally validated model. Any claimed benefit must be demonstrated through controlled comparisons.

---

## 5. Conceptual System Architecture

```text
                  OTODUS QUANTARA
                         |
             MOLECULAR INTELLIGENCE
                         |
       +-----------------+-----------------+
       |                 |                 |
       |                 |                 |
  CLASSICAL AI       QUANTUM          BIOLOGICAL
    ENGINE            ENGINE             ENGINE
       |                 |                 |
  Molecular ML      Quantum Chemistry  Protein Analysis
  Molecular SLM     Hamiltonians       Biological Targets
  Graph Learning    Quantum Circuits   Pathways
  Property Models   VQE and Simulation Interactions
       |                 |                 |
       +-----------------+-----------------+
                         |
               INTEGRATION LAYER
                         |
              DRUG DISCOVERY ENGINE
                         |
            Candidate Evaluation
            Molecular Optimisation
            Computational Screening
                         |
              FUTURE RESEARCH
```

The diagram represents the intended modular architecture. Individual engines and integration mechanisms will be developed and validated progressively.

---

## 6. Current Experimental Results

### 6.1 Classical AI — ESOL Benchmark

The Delaney ESOL dataset is being used as an initial molecular property prediction benchmark.

The dataset contains 1,128 molecular records before the project's preprocessing and split procedures.

The initial research investigates whether learned molecular graph representations can compete with engineered molecular features under scaffold-aware evaluation.

**EXP-0015 — Grouped Cross-Validation Results**

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Mean baseline | 1.6230 | 2.0276 | -0.0043 |
| Descriptor Ridge | 0.7939 | 1.0468 | 0.7280 |
| Combined Ridge | 0.6403 | 0.8663 | 0.8135 |
| Molecular GNN | 0.7049 | 0.9423 | 0.7728 |

*Values represent mean results across five grouped folds.*

**Initial observation:** Combined Ridge outperformed the implemented GNN on average in this experiment. The findings are specific to the dataset and evaluation protocol and do not establish general superiority of engineered features over graph learning.

The ESOL dataset is an initial benchmark, not the complete molecular research scope.

### 6.2 Quantum Engine — Experimental Progress

The Quantum Engine has completed five foundational experimental stages.

| Experiment | Research focus | Status |
|---|---|---|
| QEXP-0001 | H₂ molecular reference calculation | Completed |
| QEXP-0002 | Fermion-to-qubit mapping and symmetry tapering | Completed |
| QEXP-0003 | Statevector VQE evaluation | Completed |
| QEXP-0004 | Finite-shot VQE analysis | Completed |
| QEXP-0005 | Quantum noise and mitigation study | Completed |

**QEXP-0001 — Molecular Reference Calculation**

- Molecular system: H₂.
- Bond length: 0.735 Å.
- Basis set: STO-3G.
- Hartree–Fock energy: -1.1169989969 Ha.
- Ground-state energy: -1.1373060360 Ha.
- Four qubits.
- Fifteen Pauli terms.

**QEXP-0002 — Mapping and Symmetry Analysis**

- Compared Jordan–Wigner, Parity and Bravyi–Kitaev mappings.
- Verified spectral equivalence.
- Investigated symmetry tapering.
- Evaluated incorrect symmetry-sector selection.

**QEXP-0003 — Statevector VQE**

- Compared UCCSD-style and hardware-efficient ansätze.
- Evaluated Adam and L-BFGS-B optimisers.
- Investigated particle-number and spin-sector preservation.
- Recorded symmetry-sector failures and optimisation behaviour.

**QEXP-0004 — Finite-Shot VQE**

- Investigated measurement-shot scaling.
- Evaluated energy estimation uncertainty.
- Analysed optimisation under finite-shot noise.
- Investigated SPSA optimisation and measurement budgets.

**QEXP-0005 — Noise and Mitigation**

- Investigated depolarising noise.
- Analysed readout noise.
- Evaluated readout inversion.
- Investigated zero-noise extrapolation.
- Examined noise-induced energy bias and optimisation behaviour.

**Scientific qualification:** These experiments were conducted using classical quantum simulators, not a physical quantum computer. They do not establish quantum advantage. Their results are limited to the molecular systems, circuits, simulators, noise models and experimental configurations tested.

---

## 7. Research Methodology

OTODUS QUANTARA follows an experimental and evidence-driven research methodology.

The general workflow includes:

1. Research question and hypothesis formulation.
2. Literature review and identification of research gaps.
3. Dataset and computational environment preparation.
4. Experimental implementation.
5. Controlled benchmarking.
6. Independent validation where applicable.
7. Statistical and numerical analysis.
8. Documentation of results and limitations.
9. Reproducibility and future research planning.

Each experiment should maintain a clear record of its configuration, random seeds, data sources, metrics, validation checks and outputs.

---

## 8. Planned Research Roadmap

| Phase | Research direction | Status |
|---|---|---|
| Phase 1 | Classical AI foundations | In progress |
| Phase 2 | Quantum Engine foundations | In progress |
| Phase 3 | Independent quantum chemistry validation | Planned |
| Phase 4 | Expanded molecular datasets and benchmarks | Planned |
| Phase 5 | Molecular SLM development | Planned |
| Phase 6 | Quantum-hybrid integration research | Proposed |
| Phase 7 | Biological Engine development | Proposed |
| Phase 8 | Drug Discovery Engine development | Proposed |
| Phase 9 | Integrated framework evaluation | Future |
| Phase 10 | Research publications and further validation | Future |

The roadmap is provisional and will be refined based on experimental evidence, literature findings and academic feedback.

---

## 9. Technology Stack

| Research area | Technologies |
|---|---|
| Programming | Python |
| Deep learning | PyTorch |
| Molecular chemistry | RDKit |
| Numerical computing | NumPy, SciPy |
| Data processing | Pandas |
| Quantum simulation | PennyLane |
| Independent quantum chemistry validation | PySCF (planned) |
| Version control | Git and GitHub |
| Cloud computing | Google Colab |

Technology selection may evolve as the research develops.

---

## 10. Repository Structure

The repository is organised around the four-engine architecture and supporting research resources.

```text
OTODUS-QUANTARA/
│
├── classical-ai-engine-0/
│   ├── gnn/
│   └── ...
│
├── quantum-engine-0/
│   ├── chemistry/
│   ├── hamiltonian/
│   ├── circuits/
│   ├── vqe/
│   ├── simulators/
│   └── benchmarks/
│
├── biological-engine-0/
│   └── ...
│
├── drug-discovery-engine-0/
│   └── ...
│
├── experiments/
│   ├── EXP-0001/
│   ├── EXP-0002/
│   └── ...
│
├── tests/
│
├── research-proposal/
│
├── datasets/
│
└── README.md
```

*Illustrative architecture: directory names and contents should be reconciled with the actual repository before publication. Planned engine directories may not yet exist.*

---

## 11. Reproducibility and Research Integrity

Research reproducibility is a core principle of OTODUS QUANTARA.

The project aims to maintain:

- Version-controlled source code.
- Documented experimental configurations.
- Frozen dataset split manifests.
- Recorded experiment outputs.
- Automated tests and validation checks.
- Reproducible evaluation procedures.
- Transparent reporting of unsuccessful experiments.
- Clear separation between completed and proposed research.

Large datasets, model checkpoints and experiment outputs may be stored separately in Google Drive, with appropriate documentation and access instructions.

The repository should contain sufficient information for another researcher to understand and reproduce the published experiments, subject to data and computational requirements.

---

## 12. Current Limitations

The project remains in an early research stage.

Current limitations include:

- Initial classical molecular experiments focus on a relatively small benchmark.
- The implemented GNN has not demonstrated consistent superiority over the combined engineered-feature baseline.
- Quantum experiments use simulated systems and limited configurations.
- Independent quantum chemistry cross-validation requires further work unless documented in a completed experiment.
- The integrated Quantum-Hybrid SLM has not yet been implemented.
- The Biological Engine and Drug Discovery Engine remain planned components.
- No physical quantum hardware advantage has been demonstrated.
- No clinical or practical drug-discovery effectiveness has been established.

These limitations are treated as research opportunities rather than completed achievements.

---

## 13. Getting Started

Clone the repository:

```bash
git clone https://github.com/Gurunena/OTODUS-QUANTARA.git
cd OTODUS-QUANTARA
```

Create a Python virtual environment:

```bash
python -m venv .venv
```

Activate it using Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install the dependencies using the relevant dependency file, if available:

```bash
pip install -r requirements.txt
```

Individual research engines may require different dependencies and configurations. Follow the relevant experiment documentation before execution.

---

## 14. Researcher

**Kaveesa Gayashan Dayananda**

Second-Year Computer Science Student  
SCU, Sri Lanka

GitHub: https://github.com/Gurunena

Research Initiative: OTODUS QUANTARA

---

## 15. Research and Collaboration

OTODUS QUANTARA is an ongoing independent research initiative.

The project welcomes academic feedback, research discussions and potential collaboration in:

- Classical molecular machine learning.
- Quantum computing and quantum chemistry.
- Molecular language models.
- Quantum-hybrid learning architectures.
- Computational chemistry.
- Biological intelligence.
- Computational drug discovery.

Researchers interested in discussing the research direction or reviewing experimental work are welcome to connect.

---

## 16. Final Research Statement

OTODUS QUANTARA aims to explore the intersection of classical artificial intelligence, quantum computing and molecular intelligence through a modular four-engine research framework.

The immediate priority is to establish reliable scientific foundations through controlled experiments, independent validation and reproducible benchmarking.

The long-term ambition is to investigate a Quantum-Hybrid Small Language Model and its potential role within an integrated molecular intelligence framework.

**The goal is not simply to combine technologies, but to investigate whether their integration can produce scientifically meaningful and measurable improvements.**

---

*OTODUS QUANTARA — Exploring the future of Quantum-Hybrid Molecular Intelligence.*
