# EXP-0010 — Random Forest Molecular Baselines

**Project:** OTODUS QUANTARA  
**Status:** Completed — validation training  
**Dataset:** ESOL / Delaney  
**Records:** 1,128  
**Split:** Scaffold-based, seed 42

## Objective

Evaluate Random Forest regression using molecular descriptors, Morgan fingerprints and combined molecular features.

## Methodology

- Training: 902 molecules
- Validation: 113 molecules
- Test: 113 molecules (untouched)
- Estimators: 200 trees
- Random seed: 42
- Hyperparameters evaluated:
  - max_features: sqrt, 0.5
  - min_samples_leaf: 1, 2
- Selection metric: Validation MAE

## Results

| Representation | Best max_features | Best leaf size | MAE | RMSE | R² |
|---|---:|---:|---:|---:|---:|
| Descriptors | 0.5 | 2 | 0.8218 | 1.0941 | 0.8511 |
| Morgan fingerprints | 0.5 | 1 | 1.7409 | 2.2200 | 0.3871 |
| Combined | 0.5 | 1 | 0.8092 | 1.0766 | 0.8558 |

## Comparison with EXP-0009

The best Ridge Regression model achieved validation MAE 0.7635 using combined features.

Random Forest did not outperform Ridge Regression in the evaluated configurations.

## Findings

1. Molecular descriptors provided stronger performance than Morgan fingerprints alone.
2. Combined features produced the best Random Forest result.
3. Ridge Regression outperformed Random Forest across all three representations.
4. The tested nonlinear ensemble configurations did not improve upon the leading linear baseline.

## Limitations

- Only one fixed scaffold split was evaluated.
- The Random Forest hyperparameter search was limited.
- Dataset size is relatively small.
- Duplicate structures with conflicting measurements remain a data limitation.
- External validation has not been performed.
- The test partition remains untouched.

## research decision:

1.Keep Combined Ridge as the current leading classical model.
2.Keep Random Forest as an important nonlinear baseline.
3.Do not discard fingerprint features; they may be more useful with learned molecular representations.

## Conclusion

Combined Ridge Regression remains the leading classical baseline. Random Forest provides a useful nonlinear comparison but did not demonstrate superior validation performance.

## Next Experiment

EXP-0011 — Molecular Graph Neural Network Baseline.

The test partition remains reserved for final evaluation.