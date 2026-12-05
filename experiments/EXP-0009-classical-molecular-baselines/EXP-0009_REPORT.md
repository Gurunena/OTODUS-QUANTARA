# EXP-0009 — Classical Molecular Baselines: Solubility Prediction

**Project:** OTODUS QUANTARA  
**Status:** Validation training completed  
**Dataset:** ESOL / Delaney  
**Dataset size:** 1,128 molecules  
**Target:** Measured log solubility (mol/L)  
**Data split:** Scaffold-based, seed 42

## Objective

Evaluate classical machine-learning baselines for molecular solubility prediction using molecular descriptors, Morgan fingerprints, and their combined representation.

## Methodology

- Training: 902 molecules
- Validation: 113 molecules
- Test: 113 molecules (untouched)
- Models: Mean baseline and Ridge Regression
- Descriptor features: 32 RDKit descriptors
- Fingerprint features: 2,048 Morgan fingerprint bits
- Combined features: 2,080
- Alpha candidates: 0.01, 0.1, 1, 10, 100
- Model selection metric: Validation MAE

Descriptor features were standardised using training-set statistics. Binary fingerprints were not standardised. The precomputed ESOL prediction was excluded from model inputs.

## Results

| Model | Best alpha | MAE | RMSE | R² |
|---|---:|---:|---:|---:|
| Mean baseline | — | 2.5865 | 3.1041 | -0.1983 |
| Descriptor Ridge | 1 | 0.7974 | 0.9886 | 0.8785 |
| Fingerprint Ridge | 10 | 1.6435 | 2.0456 | 0.4796 |
| Combined Ridge | 10 | 0.7635 | 0.9534 | 0.8870 |

## Findings

Combined molecular features achieved the best validation performance. Molecular descriptors substantially outperformed fingerprints alone. Adding fingerprints to descriptors provided a modest improvement over descriptor-only Ridge Regression.

## Limitations

- Evaluation used one fixed scaffold split.
- Dataset size is relatively small.
- Duplicate molecular structures with conflicting measured labels exist.
- External validation has not been performed.
- Test-set evaluation has not been performed.

## Conclusion

The combined descriptor and fingerprint representation was the strongest Ridge Regression configuration on the validation partition. It will serve as a candidate baseline for subsequent comparisons.

## Next Experiment

EXP-0010 — Random Forest Molecular Baselines.

The test partition remains reserved for final evaluation after the model-selection protocol is established.